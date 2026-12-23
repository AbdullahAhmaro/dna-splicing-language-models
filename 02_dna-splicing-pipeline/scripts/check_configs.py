#!/usr/bin/env python3
"""
Check that every config file in configs/ gives step 21 exactly the settings its run used.

    python scripts/check_configs.py

For each configs/<run>.yaml it reads the settings the way step 21 does (21_per_position.parse_args
with --config) and compares them with what the run itself wrote in results/<run>/runs.json (in
git): DNA model and revision, data, window, head, fine-tuning, learning rate, LoRA, precision,
class weights, epochs, patience, min delta, letters per epoch and per batch, validation letters,
micro-batch, seed. Runs on the laptop in a second: no GPU, no data, no training.
"""

import importlib
import json
import re
import sys
from pathlib import Path

from phase1_common import ROOT

pp = importlib.import_module("21_per_position")


def settings_of(path):
    """What step 21 would use with --config path, in runs.json's names."""
    a = pp.parse_args(["--config", str(path)])
    W = a.window                                         # every config names its window
    bsz = max(1, round(a.batch_bases / W))
    ft = a.finetune != "none"
    lr = a.lr_backbone or {"none": 0.0, "lora": 2e-4, "full": 2e-5}[a.finetune]
    out = {"run": a.run, "model": pp.MODEL, "revision": pp.REVISION, "data": a.data,
           "test_data": a.test_data, "window": W, "head_kind": a.head, "finetune": a.finetune,
           "amp": a.amp, "init_head": a.init_head, "lr_backbone": lr if ft else None,
           "class_weight": [float(v) for v in a.class_weight.split(",")],
           "max_epochs": a.max_epochs, "patience": a.patience, "min_delta": a.min_delta,
           "letters_per_batch": bsz * W, "val_bases_wanted": a.val_bases,
           "micro_batch_windows": min(a.micro_batch or bsz, bsz), "seed": a.seed,
           "lr_schedule": a.lr_schedule, "warmup_steps": a.warmup_steps,
           "clip_frozen": a.clip_frozen, "focal_gamma": a.focal_gamma,
           "train_gene_fraction": a.train_gene_fraction}
    if a.epoch_bases is not None:
        out["letters_per_epoch"] = max(1, round(a.epoch_bases / W)) * W
    if ft:
        out["backbone_text"] = (f"weight decay {a.wd_backbone}, gradient norm clipped to {a.clip}"
                                + (f"|LoRA rank {a.lora_rank}, alpha {a.lora_alpha}"
                                   if a.finetune == "lora" else ""))
    return out


# what runs before a setting was recorded did (the first run's runs.json has fewer fields)
OLD_DEFAULTS = {"test_data": "per_position_80_20", "window": 600, "head_kind": "mlp",
                "finetune": "none", "amp": "fp32", "init_head": None, "lr_backbone": None,
                "max_epochs": 100, "patience": 20, "min_delta": 0.0001, "letters_per_batch": 76800,
                "val_bases_wanted": None, "micro_batch_windows": None,   # set per run below
                "lr_schedule": "constant", "warmup_steps": 0, "clip_frozen": False, "focal_gamma": 0.0,
                "train_gene_fraction": 1.0,
                "revision": pp.MODELS["50m"][1]}


def main():
    bad = 0
    files = sorted((ROOT / "configs").glob("*.yaml"))
    for path in files:
        mine = settings_of(path)
        done = ROOT / "results" / mine["run"] / "runs.json"
        if not done.exists():
            print(f"{path.name:<24} not run yet (no results/{mine['run']}/runs.json)")
            continue
        rec = json.loads(done.read_text())
        diffs = []
        for key, v in mine.items():
            if key == "backbone_text":                  # wd, clip, LoRA: in runs.json's text
                text = rec.get("backbone", "")
                diffs += [f"backbone text lacks {part!r}" for part in v.split("|")
                          if part not in text]
                continue
            if key not in rec and key not in OLD_DEFAULTS:
                continue                                 # not recorded by the run, not checkable
            r = rec.get(key, OLD_DEFAULTS.get(key))
            if key == "micro_batch_windows" and key not in rec:
                r = rec.get("batch_windows", 128)        # before --micro-batch: the whole batch
            if r != v:
                diffs.append(f"{key}: config {v!r}, run {r!r}")
        if diffs:
            bad += 1
        print(f"{path.name:<24} " + ("same settings as its run" if not diffs else "DIFFERENT: " + "; ".join(diffs)))
    print(f"{bad} config files differ from their run's settings (of {len(files)}; runs not made "
          f"yet are not checked)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
