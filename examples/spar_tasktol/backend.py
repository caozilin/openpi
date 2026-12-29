"""Start the pinned V6 vLLM worker with a verified real checkpoint identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy

from examples.franka.release_hashes import spar_files


def profile(model):
    receipt = json.loads((model / "merge_receipt.json").read_text())
    if receipt.get("domain") != "franka_real":
        return {"release": "offline"}
    files = spar_files(model)
    if not receipt.get("dataset_id") or not isinstance(receipt.get("step"), int) or files != receipt.get("real_sha256"):
        raise ValueError("Unverified real V6 model or weights")
    return {
        "release": "franka_real",
        "model_digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "dataset_id": receipt["dataset_id"],
    }


def identify_worker(app, identity):
    @app.middleware("http")
    async def identify(request, call_next):
        response = await call_next(request)
        if request.url.path in ("/health", "/action") and response.status_code == 200:
            response.headers["X-Franka-Model"] = json.dumps(identity, ensure_ascii=True)
        return response


def main():
    import uvicorn

    path = (
        Path(__file__).resolve().parents[2]
        / "analysis/2026-12-24_spar_panda16_v6_tol800"
        / "runner/code/inference/serve_async.py"
    )
    worker = runpy.run_path(str(path))
    args = worker["parse_args"]()
    if args.omit_state or args.checkpoint_step is not None:
        raise ValueError("V6 needs the robot state and checkpoint step from merge_receipt.json")
    identity = profile(Path(args.model))
    app = worker["create_app"](args)

    identify_worker(app, identity)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
