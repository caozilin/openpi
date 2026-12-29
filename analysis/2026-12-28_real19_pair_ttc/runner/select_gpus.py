"""Wait for two consecutive idle observations on the shared m2503 GPUs."""
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def snapshot(prefix):
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    Path(f"{prefix}-gpus.csv").write_text(gpus)
    Path(f"{prefix}-apps.csv").write_text(apps)
    used = {row[0].strip() for row in csv.reader(apps.splitlines()) if len(row) == 3}
    return {
        int(index): uuid.strip()
        for index, uuid, memory, utilization in csv.reader(gpus.splitlines())
        if uuid.strip() not in used and int(memory) <= 128 and int(utilization) == 0
    }


if __name__ == "__main__":
    count, stem = int(sys.argv[1]), sys.argv[2]
    while True:
        one = snapshot(stem + "-1")
        with Path(stem + "-wait.log").open("a") as log:
            print(datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "idle", sorted(one), file=log)
        if len(one) >= count:
            time.sleep(3)
            two = snapshot(stem + "-2")
            ready = sorted(index for index, uuid in one.items() if two.get(index) == uuid)
            if len(ready) >= count:
                print(",".join(str(index) for index in ready[:count]))
                break
        time.sleep(30)
