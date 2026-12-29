import json
import time
from pathlib import Path
import swanlab

run = swanlab.init(project="openpi-tasktol", experiment_name="Panda1221-LaWAM-Full-Action7-6733-b84-25k-staged",
                   mode="cloud", public=False, config=json.loads(Path("config.json").read_text()),
                   logdir="./swanlab")
Path("swan.id").write_text(run.id)
last = 0
with open("metrics.jsonl") as stream:
    while True:
        offset = stream.tell()
        line = stream.readline()
        if line.endswith("\n"):
            data = json.loads(line)
            step = data.pop("step")
            assert step == last + 1
            swanlab.log({(k if "/" in k else "train/"+k): v for k, v in data.items()}, step=step)
            last = step
            if step <= 5 or step % 100 == 0:
                print("submitted", step, flush=True)
        elif Path("exit.status").exists() and not line:
            break
        else:
            stream.seek(offset)
            time.sleep(1)
if last == 25000 and int(Path("exit.status").read_text()) == 0:
    swanlab.finish()
else:
    from swanlab.data.run.helper import SwanLabRunState
    swanlab.finish(state=SwanLabRunState.CRASHED, error="Training stopped before completion")
