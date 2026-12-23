#!/usr/bin/env python3
"""
Did a stage-1 run collapse? The rule of 11 Dec 2026 (docs/EXPERIMENTS.md, "Rule added on 11 Dec
2026"): a stage 1 collapses when, after epoch 2, validation top-k falls below 0.5 for donors or
acceptors, or the training loss jumps to more than 10 times the previous epoch's.

    python scripts/check_collapse.py lc25_500m_unet6000 lc50_500m_unet6000

Reads results/<run>/runs.json (step 21). Exit code 0: every run is there, is not a smoke run and
did not collapse. Exit code 1 otherwise. On the cluster it is the gate between the two stages
(hpc/stage1_gate.sbatch, with sbatch --dependency): stage 2 starts only from healthy heads.
Nothing is trained (a second, no GPU).
"""

import json
import sys

from phase1_common import RESULTS_DIR

LOW_TOP_K, LOSS_JUMP = 0.5, 10.0


def collapse_reasons(history):
    """Why this run counts as collapsed (an empty list: it did not)."""
    why = []
    for prev, e in zip(history[:-1], history[1:]):
        if e["epoch"] <= 2:
            continue
        low = min(e["val_top_k_donor"], e["val_top_k_acceptor"])
        if low < LOW_TOP_K:
            why.append(f"epoch {e['epoch']}: validation top-k {e['val_top_k_donor']} / "
                       f"{e['val_top_k_acceptor']}, below {LOW_TOP_K}")
        if prev["train_loss"] > 0 and e["train_loss"] > LOSS_JUMP * prev["train_loss"]:
            why.append(f"epoch {e['epoch']}: training loss {prev['train_loss']} -> {e['train_loss']}, "
                       f"more than {LOSS_JUMP:g} times")
    return why


def main():
    runs = sys.argv[1:]
    if not runs:
        raise SystemExit("usage: check_collapse.py <run> [<run> ...]")
    bad = 0
    for run in runs:
        path = RESULTS_DIR / run / "runs.json"
        if not path.exists():
            print(f"{run}: no results/{run}/runs.json: NOT OK")
            bad += 1
            continue
        r = json.loads(path.read_text())
        h = r.get("history") or []
        if r.get("smoke") or not h:
            print(f"{run}: a smoke run or a run without epochs: NOT OK")
            bad += 1
            continue
        why = collapse_reasons(h)
        jump = max((e["train_loss"] / p["train_loss"] for p, e in zip(h[:-1], h[1:])
                    if e["epoch"] > 2 and p["train_loss"] > 0), default=0)
        low = min((min(e["val_top_k_donor"], e["val_top_k_acceptor"]) for e in h if e["epoch"] > 2),
                  default=None)
        print(f"{run}: {len(h)} epochs, kept {r['best_epoch']}; after epoch 2 the largest "
              f"training-loss jump is x{jump:.1f} and the lowest validation top-k is {low}: "
              + ("did not collapse" if not why else "COLLAPSED (" + "; ".join(why) + ")"))
        bad += bool(why)
    print("gate: " + ("open, no run collapsed" if not bad else f"closed, {bad} run(s) not OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
