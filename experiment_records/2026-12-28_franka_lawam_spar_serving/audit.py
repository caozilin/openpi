"""Check archived loopback evidence, with no simulator, network, or robot."""

from collections import Counter
import hashlib
import json
from pathlib import Path

RECORD = Path(__file__).resolve().parent
ROOT = RECORD.parents[1]
RAW = ROOT / "analysis" / RECORD.name / "raw-mixed" / "wire_full_2"
EXPECTED = {
    "test_lawam_physical_chunk0": ("paused", 1, 1, 0),
    "test_dual_ttc_across_websocket0": ("paused", 2, 8, 0),
    "test_live_sparse_client_waits_0": ("error", 2, 6, 1),
    "test_sparse_ipopt_closed_loop0": ("paused", 2, 3, 0),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    result = {}
    for key, (status, rounds, steps, rejected) in EXPECTED.items():
        folder = RAW / key / "teleop/epo_1"
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["status"] == status
        assert not summary["archive_error"]
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        counts = Counter(row["kind"] for row in events)
        assert counts["observation"] == counts["response"] == rounds
        assert counts["submitted"] == steps
        assert counts["skipped_infeasible"] == rejected
        if "sparse" in key:
            ticks = [row["tick"] for row in events if row["kind"] == "waypoint_tick"]
            assert ticks == list(range(1, steps + 1))
            arrival = [i for i, row in enumerate(events) if row["kind"] == "arrival_check"]
            assert [events[i]["stable"] for i in arrival][-3:] == [1, 2, 3]
            assert arrival[-1] < next(
                i for i, row in enumerate(events) if row["kind"] == "observation" and row["round"] == 2
            )
        for i in range(1, rounds + 1):
            for filename in ("observation.json", "observation.npz", "response.json"):
                assert (folder / f"rounds/{i:06d}" / filename).stat().st_size
        result[key] = {
            "path": str(folder),
            "status": status,
            "counts": counts,
            "sha256": {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()},
        }
    for log, text in (("client", "286 passed"), ("lawam", "36 passed"), ("loopback", "16 passed")):
        assert text in (RECORD / f"{log}.txt").read_text()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
