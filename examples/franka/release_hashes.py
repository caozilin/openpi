"""Compute content fingerprints. Training provenance is supplied separately by the training run."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lawam_files(base, stats, action7=None, dual=None):
    if not (action7 or dual):
        raise ValueError("Expected --action7 or --dual")
    if action7 and dual and (dual / "action7.pt").exists():
        raise ValueError("Specify only --dual for a joint checkpoint")
    paths = {
        "base": base,
        "base_config": base.absolute().parents[1] / "config.yaml",
        "action7": action7 or dual / "action7.pt",
        "stats": stats,
    }
    if dual:
        paths["tolerance"] = dual / "tolerance.pt"
    return {k: digest(p) for k, p in paths.items()}


def spar_files(model):
    files = {
        p.name: digest(p)
        for p in sorted(model.iterdir())
        if p.is_file()
        and p.suffix in (".json", ".safetensors", ".jinja", ".txt", ".model")
        and p.name != "merge_receipt.json"
    }
    if "config.json" not in files or not any(k.endswith(".safetensors") for k in files):
        raise ValueError("Incomplete V6 checkpoint")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="policy", required=True)
    sub.add_parser("spar").add_argument("--model", type=Path, required=True)
    lawam = sub.add_parser("lawam")
    for name in ("base", "stats", "action7", "dual"):
        lawam.add_argument("--" + name, type=Path, required=name in ("base", "stats"))
    args = parser.parse_args()
    if args.policy == "spar":
        result = {"real_sha256": spar_files(args.model)}
    else:
        result = {"sha256": lawam_files(args.base, args.stats, args.action7, args.dual)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
