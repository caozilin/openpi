"""High-throughput continuous-batching AsyncLLMEngine server for full-episode SPAR-9B-CoSFT TaskTol v2.

Key upgrades over synchronous lockstep `serve.py`:
  1. True token-level continuous batching via `AsyncLLMEngine` + `FastAPI`/`uvicorn`
     (eliminates the ~1.9s lockstep queue-wait bubble completely).
  2. Stable `multi_modal_uuids` per historical `(episode_id, turn_idx, cam)` frame so vLLM's
     processor cache skips re-hashing & re-preprocessing all historical 512x384 frames on CPU.
  3. Optional zero-extra-model speculative decoding (`--spec-method suffix|ngram`, `--spec-tokens K`)
     exploiting ~85 verbatim JSON boilerplate tokens repeated every turn.
  4. Tunable `kv_cache_dtype` (`auto` / `fp8`), `gpu_memory_utilization`, and `max_num_seqs` (up to 32)
     for saturating 8-GPU 40x50 (2,000-episode) large-scale evaluation.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import OrderedDict
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image
from transformers import AutoProcessor
import uvicorn

CODE_PARENT = Path(__file__).resolve().parent.parent
if str(CODE_PARENT) not in sys.path:
    sys.path.insert(0, str(CODE_PARENT))

from episode_format import (
    GEN_PROMPT_THINK,
    PROMPT_SCHEMA_VERSION,
    _build_first_turn_messages,
    _render_subsequent_user_turn,
    build_tasktol_system_prompt,
    format_think_assistant_segment,
    verify_template_parity,
)

PREFIX = "<think>\n"


class AsyncEpisodeSessionStore:
    """Append-only full-episode prompt, PIL image, and stable UUID store."""

    def __init__(
        self,
        processor: Any,
        *,
        use_mm_uuids: bool = True,
        max_sessions: int = 256,
        omit_state: bool = False,
    ):
        self.processor = processor
        self.use_mm_uuids = bool(use_mm_uuids)
        self.max_sessions = int(max_sessions)
        self.omit_state = bool(omit_state)
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def build_prompt_dict(self, payload: dict[str, Any]) -> dict[str, Any]:
        ep_uid = str(payload["episode_id"])
        turn_index = int(payload["turn_index"])
        if self.omit_state: raise ValueError("State is required")
        state = payload["state"]
        new_frames = [
            Image.fromarray(np.frombuffer(base64.b64decode(data), np.uint8).reshape(384, 512, 3))
            for data in payload["images"]
        ]
        if len(new_frames) != 2:
            raise ValueError(f"Expected 2 newly captured 512x384 frames per turn, got {len(new_frames)}")
        new_uuids = [f"{ep_uid}_t{turn_index:03d}_c0", f"{ep_uid}_t{turn_index:03d}_c1"]

        if turn_index == 0:
            sys_prompt = build_tasktol_system_prompt(
                str(payload["task"]),
                mirror_instruction=bool(payload.get("mirror_instruction", False)),
            )
            first_msgs = _build_first_turn_messages(sys_prompt, state)
            prompt = self.processor.apply_chat_template(
                first_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            if not prompt.endswith(GEN_PROMPT_THINK):
                raise ValueError(f"Unexpected generation prompt suffix: {prompt[-60:]!r}")
            sess = {
                "prompt": prompt,
                "images": list(new_frames),
                "uuids": list(new_uuids),
                "turn_index": 0,
            }
            self._sessions[ep_uid] = sess
            self._sessions.move_to_end(ep_uid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        else:
            sess = self._sessions.get(ep_uid)
            if sess is None:
                raise KeyError(f"Unknown episode session {ep_uid!r} at turn {turn_index}")
            if turn_index != sess["turn_index"] + 1:
                raise ValueError(f"Out-of-order turn {turn_index} for {ep_uid!r} (last={sess['turn_index']})")
            asst_seg = format_think_assistant_segment(str(payload["prev_assistant_text"]))
            next_user_seg = _render_subsequent_user_turn(state)
            sess["prompt"] = sess["prompt"] + asst_seg + next_user_seg
            sess["images"].extend(new_frames)
            sess["uuids"].extend(new_uuids)
            sess["turn_index"] = turn_index
            self._sessions.move_to_end(ep_uid)

        out: dict[str, Any] = {
            "prompt": sess["prompt"],
            "multi_modal_data": {"image": list(sess["images"])},
        }
        if self.use_mm_uuids:
            out["multi_modal_uuids"] = {"image": list(sess["uuids"])}
        return out

    def close(self, episode_id: str) -> None:
        self._sessions.pop(str(episode_id), None)


def create_app(args: argparse.Namespace) -> FastAPI:
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    receipt_path = Path(args.model) / "merge_receipt.json"
    if json.loads(receipt_path.read_text()).get("prompt_schema") != "panda16_spar_nominal_delta_v6_cubic_tol": raise ValueError("Wrong model protocol")
    ckpt_step = args.checkpoint_step
    if ckpt_step is None and receipt_path.is_file():
        ckpt_step = json.loads(receipt_path.read_text()).get("step")

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.do_resize = False
    verify_template_parity(processor)

    spec_cfg = None
    if args.spec_method == "suffix":
        spec_cfg = {"method": "suffix", "num_speculative_tokens": int(args.spec_tokens)}
    elif args.spec_method == "ngram":
        spec_cfg = {
            "method": "ngram",
            "num_speculative_tokens": int(args.spec_tokens),
            "prompt_lookup_max": int(args.prompt_lookup_max),
            "prompt_lookup_min": 2,
        }

    cap_candidates = (1, 2, 4, 5, 8, 10, 12, 16, 20, 24, 32)
    cap_sizes = [n for n in cap_candidates if n <= args.max_num_seqs]
    if args.max_num_seqs not in cap_sizes:
        cap_sizes.append(args.max_num_seqs)

    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_util),
        max_num_seqs=int(args.max_num_seqs),
        max_num_batched_tokens=int(args.max_num_batched_tokens),
        limit_mm_per_prompt={"image": 140, "video": 0},
        mm_processor_kwargs={"do_resize": False},
        mm_processor_cache_gb=float(args.mm_cache_gb),
        skip_mm_profiling=True,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        kv_cache_dtype=args.kv_dtype,
        speculative_config=spec_cfg,
        generation_config="vllm",
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY",
            mode=0,
            cudagraph_capture_sizes=cap_sizes,
            cudagraph_mm_encoder=True,
        ),
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=int(args.max_new_tokens))
    sessions = AsyncEpisodeSessionStore(
        processor,
        use_mm_uuids=bool(args.mm_uuids),
        omit_state=bool(args.omit_state),
    )

    app = FastAPI()
    state_counters = {"in_flight": 0}

    @app.get("/")
    @app.get("/health")
    @app.get("/v1/models")
    async def health() -> dict[str, Any]:
        return {
            "ready": True,
            "engine": "async_continuous",
            "checkpoint_step": ckpt_step,
            "prompt_schema": PROMPT_SCHEMA_VERSION,
            "max_batch": args.max_num_seqs,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_util,
            "mm_uuids": bool(args.mm_uuids),
            "spec_method": args.spec_method,
            "spec_tokens": args.spec_tokens if args.spec_method != "none" else 0,
            "kv_dtype": args.kv_dtype,
            "thinking": True,
        }

    @app.post("/close")
    async def close_session(payload: dict[str, Any]) -> dict[str, Any]:
        sessions.close(payload["episode_id"])
        return {"closed": True}

    @app.post("/action")
    async def action(payload: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            prompt_dict = sessions.build_prompt_dict(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=repr(exc)) from exc

        req_id = f"{payload['episode_id']}_t{payload['turn_index']}_{uuid.uuid4().hex[:8]}"
        state_counters["in_flight"] += 1
        peak_batch = min(args.max_num_seqs, max(1, state_counters["in_flight"]))
        t_eng = time.monotonic()
        final_output = None
        try:
            async for out in engine.generate(prompt_dict, sampling_params, request_id=req_id):
                final_output = out
        finally:
            state_counters["in_flight"] -= 1

        eng_dt = time.monotonic() - t_eng
        total_dt = time.monotonic() - started
        assert final_output is not None
        completion = final_output.outputs[0]
        full_text = PREFIX + completion.text.strip()
        cached_toks = getattr(final_output, "num_cached_tokens", None)
        return {
            "text": full_text,
            "prompt_tokens": len(final_output.prompt_token_ids),
            "cached_tokens": cached_toks,
            "checkpoint_step": ckpt_step,
            "prompt_schema": PROMPT_SCHEMA_VERSION,
            "budget": int(args.max_new_tokens),
            "batch_seconds": eng_dt,
            "seconds": total_dt,
            "output_tokens": len(completion.token_ids),
            "batch_size": peak_batch,
            "finish_reason": completion.finish_reason,
        }

    print(
        f"ready port={args.port} engine=async max_batch={args.max_num_seqs} gpu_util={args.gpu_util} "
        f"mm_uuids={int(args.mm_uuids)} spec={args.spec_method}:{args.spec_tokens} kv={args.kv_dtype} "
        f"schema={PROMPT_SCHEMA_VERSION} step={ckpt_step}",
        flush=True,
    )
    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--gpu-util", type=float, default=0.80)
    p.add_argument("--max-model-len", type=int, default=65536)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--mm-cache-gb", type=float, default=8.0)
    p.add_argument("--mm-uuids", action="store_true", default=False)
    p.add_argument("--spec-method", choices=("none", "suffix", "ngram"), default="none")
    p.add_argument("--spec-tokens", type=int, default=8)
    p.add_argument("--prompt-lookup-max", type=int, default=6)
    p.add_argument("--kv-dtype", choices=("auto", "fp8"), default="auto")
    p.add_argument("--checkpoint-step", type=int, default=None)
    p.add_argument("--omit-state", action="store_true", default=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
