#!/usr/bin/env python3
"""
Do two runs give the same numbers? Compares results/<a>/runs.json with results/<b>/runs.json
(step 21) and results/<a>_genes/genes.json with results/<b>_genes/genes.json (step 22), value by
value. Dates, times, run names, file paths and the config file name are left out: they differ
between two runs by design. Numbers and texts that differ are listed apart; fields that only one
file has (step 21 records more fields than it did on 4 Dec) are named but are not differences.

    python scripts/compare_results.py per_position_smoke cfg_per_position_smoke
    python scripts/compare_results.py e3_lora6000_smoke cfg_e3_lora6000_smoke

Used to show that a run from a config file (configs/*.yaml) gives exactly the numbers of the
same run with the settings given one by one. On the cluster the results are in
~/dna-splicing/results (DNA_RESULTS_DIR).
"""

import json
import sys

from phase1_common import RESULTS_DIR

SKIP = {"generated_utc", "run", "config", "train_seconds", "seconds", "head_file", "loss_curve",
        "figure", "text"}


def diff(a, b, where=""):
    """Every place where two JSON values differ: list of (kind, 'path: a != b'), kind = number,
    text or only (a field one file has and the other has not)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                out.append(("only", f"{where}/{k}: only in {'the second' if k in b else 'the first'}"))
            else:
                out += diff(a[k], b[k], f"{where}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [("number", f"{where}: {len(a)} items != {len(b)}")]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{where}[{i}]")]
    if a == b:
        return []
    kind = "text" if isinstance(a, str) and isinstance(b, str) else "number"
    return [(kind, f"{where}: {a!r} != {b!r}")]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = sys.argv[1:]
    a_genes = a.replace("_smoke", "_genes_smoke") if a.endswith("_smoke") else f"{a}_genes"
    b_genes = b.replace("_smoke", "_genes_smoke") if b.endswith("_smoke") else f"{b}_genes"
    total = 0
    for fa, fb, name in ((a, b, "runs.json"), (a_genes, b_genes, "genes.json")):
        pa, pb = RESULTS_DIR / fa / name, RESULTS_DIR / fb / name
        if not pa.exists() or not pb.exists():
            print(f"{name}: missing {pa if not pa.exists() else pb}")
            total += 1
            continue
        d = diff(json.loads(pa.read_text()), json.loads(pb.read_text()))
        nums = [t for k, t in d if k == "number"]
        texts = [t for k, t in d if k == "text"]
        only = [t for k, t in d if k == "only"]
        total += len(nums)
        print(f"{fa}/{name} vs {fb}/{name}: "
              + ("the same numbers" if not nums else f"{len(nums)} numbers differ")
              + f"; {len(texts)} texts differ; {len(only)} fields in one file only")
        for kind, lines in (("number", nums), ("text", texts), ("one file only", only)):
            for line in lines[:30]:
                print(f"   {kind:<14} {line}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
