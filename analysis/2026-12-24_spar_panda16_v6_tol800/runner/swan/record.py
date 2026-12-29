"""Independent metrics-only logger. Ignore intermediate exits and accumulate across restarts."""

from pathlib import Path
import hashlib, json, math, sys, time
import swanlab

ROOT = Path(__file__).resolve().parent
T = ROOT.parent
PROJECT = "caozilin/libero-nominal"
NAME = "SPAR-Panda16-V6-FullFT-State-TolEMA-6733-800"
FIELDS = "loss grad_norm lr_language lr_vision global_episodes nominal_episodes tolerance_episodes global_true_tokens global_supervised_tokens offload_mbs peak_alloc_MiB peak_reserved_MiB step_seconds episodes_per_sec supervised_tok_per_sec elapsed_seconds".split()


def check():
    project = swanlab.Api().project(PROJECT)
    assert project.visibility == "PRIVATE" and project.path == PROJECT
    assert (
        hashlib.sha256((T / "training_request.json").read_bytes()).hexdigest()
        == "e80bca2574aff8b505b593d925ad126a2f1686e882e6ececc21dabe92c195b07"
    )


def atomic(name, value):
    tmp = ROOT / (name + ".tmp")
    tmp.write_text(str(value) + "\n")
    tmp.replace(ROOT / name)


def read_rows():
    if not (T / 'metrics.jsonl').exists(): return []
    rows = []
    elapsed = 0.0
    for line in (T / "metrics.jsonl").read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        r = json.loads(line)
        assert 1 <= r["step"] == len(rows) + 1 <= 800 and r["global_episodes"] == 16
        assert r["nominal_episodes"] + r["tolerance_episodes"] == 16 and r["tolerance_episodes"] in (5,6)
        values = {k: r[k] for k in FIELDS}
        assert all(type(x) in (float, int) and math.isfinite(x) for x in values.values())
        elapsed += values["step_seconds"]
        values["elapsed_seconds"] = round(elapsed, 3)
        rows.append(values)
    return rows


def main():
    check()
    config = dict(
        model="SPAR-9B-CoSFT",
        benchmark="Panda16 MuJoCo",
        action_origin="previous_decoded_nominal",
        measured_state_input=True, nominal_reference_input=True,
        predict_tolerance=True, ema_alpha=.25,
        eval_tolerance='policy-predicted',
        views=2,
        image_size=[512,384],
        source_weights={"nominal": .67, "tolerance": .33},
        steps=800,
        save_steps=100,
        global_batch=16,
        gpus=8,
        fsdp2=True,
        full_finetune=True,
        trainable_params=9409813744,
        lr=2e-6,
        vision_lr=5e-7,
        grad_accum_steps=2,
        warmup_steps=67,
        seed=2026,
        sampler_seed=42,
    )
    settings = swanlab.Settings(
        interactive=False,
        probe={k: False for k in ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")},
        terminal={"proxy_type": "none"},
    )
    rid = ROOT / "run.id"
    known = rid.read_text().strip() if rid.is_file() else None
    last = int((ROOT / "logged.step").read_text()) if (ROOT / "logged.step").exists() else 0
    assert known or not last
    rows = read_rows()
    assert len(rows) >= last
    run = swanlab.init(
        workspace="caozilin",
        project="libero-nominal",
        public=False,
        name=NAME,
        mode="online",
        on_online_error="raise",
        config=config,
        settings=settings,
        log_dir=str(ROOT / "local"),
        id=known,
        resume="must" if known else "never",
    )
    assert run.id and (not known or known == run.id)
    atomic("run.id", run.id)
    atomic("uploaded_config.json", json.dumps(config, indent=2))
    print("RUN", run.id, flush=True)
    while True:
        rows = read_rows()
        for step, payload in enumerate(rows[last:], last + 1):
            swanlab.log(payload, step=step)
            last = step
            atomic("logged.step", step)
        if last == 800 and (T / "final_checkpoint.json").exists() and (T / "train.exit").exists() and (T / "train.exit").read_text().strip() == "0":
            swanlab.finish()
            atomic("finished.step", last)
            return
        time.sleep(4)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--check"]:
            check()
            print("PRIVATE; local rows", len(read_rows()))
        elif sys.argv[1:] == ["--verify"]:
            check()
            r = swanlab.Api().run(PROJECT + "/" + (ROOT / "run.id").read_text().strip())
            print("CLOUD", r.run_id, r.state)
            for item in r.metrics(["loss", "elapsed_seconds"])["list"]:
                v = item["metrics"]
                print("metric", item.get("key"), len(v), str(v[:1])[:170], str(v[-1:])[:170])
        elif not sys.argv[1:]:
            main()
        else:
            raise ValueError
    except Exception as exc:
        print(
            "Logger error",
            type(exc).__name__,
            [(t.name, t.lineno) for t in __import__("traceback").extract_tb(exc.__traceback__)[-5:]],
        )
        sys.exit(1)
