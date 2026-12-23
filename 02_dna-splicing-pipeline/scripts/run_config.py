"""
Read one experiment's settings from its YAML file in configs/ (one file per run of
docs/EXPERIMENTS.md). Steps 21 and 22 take `--config configs/<run>.yaml`; a new DNA model or a new
run is a new YAML file, no code change.

A config file has these parts, and every key must be there (null = step 21's default):

    run: e3_lora6000                     # results/<run>/ and results/<run>_genes/
    model:                               # the DNA model (any NT-style model on Hugging Face)
      hub: InstaDeepAI/nucleotide-transformer-v2-50m-multi-species
      revision: 81b29e5786726d891dbf929404ef20adca5b36f1    # a fixed Hub commit
      max_tokens: 2048                   # most tokens it reads, <cls> included
      name: NT-v2-50M                    # short name for reports
    data:
      train: per_position_tiled6000_80_20   # data/genome/<train>/: train.parquet, val.parquet
      test: per_position_80_20              # data/genome/<test>/test.parquet: 600-letter test windows
      window: 6000                          # letters per window the model reads
      # optional: train_gene_fraction, the share of the train genes a run trains on, with all
      # their windows (learning-curve test; left out = 1, all genes)
    head: unet                           # mlp, mlp_big or unet
    finetune:
      mode: lora                         # none (frozen DNA model), lora or full
      lora_rank: 8
      lora_alpha: 16
      lr_backbone: 0.0002                # null: 0.0002 for lora, 0.00002 for full
      wd_backbone: 0.01
      clip: 1.0
      init_head: per_position_tiled6000_80_20/e2_unet6000   # start from this run's head, or null
    training:
      amp: bf16                          # fp32 or bf16 (the DNA model's arithmetic)
      class_weight: [1, 1, 1]            # none, acceptor, donor
      max_epochs: 20
      patience: 5
      min_delta: 0
      epoch_bases: 178279200             # training letters per epoch (null: one pass)
      batch_bases: 76800                 # letters per batch (6,000-letter windows: 13)
      val_bases: 19197600                # validation letters (null: all of chr2)
      micro_batch: null                  # windows per pass (null: the whole batch at once)
      seed: 0
      # optional (improvements round): lr_schedule constant|cosine, warmup_steps, clip_frozen,
      # focal_gamma; left out = constant, 0, false, 0 (cross-entropy)
      # optional: train_sample_bases, letters of the fixed train sample scored after every epoch
      # (left out = as many as the validation letters; 0 = off)

Arguments given on the command line after --config override the file (e.g. --smoke, --run).
"""

from pathlib import Path

# YAML section -> {key in the file: step 21's argument (its argparse name)}
SECTIONS = {
    "data": {"train": "data", "test": "test_data", "window": "window"},
    "finetune": {"mode": "finetune", "lora_rank": "lora_rank", "lora_alpha": "lora_alpha",
                 "lr_backbone": "lr_backbone", "wd_backbone": "wd_backbone", "clip": "clip",
                 "init_head": "init_head"},
    "training": {"amp": "amp", "class_weight": "class_weight", "max_epochs": "max_epochs",
                 "patience": "patience", "min_delta": "min_delta", "epoch_bases": "epoch_bases",
                 "batch_bases": "batch_bases", "val_bases": "val_bases",
                 "micro_batch": "micro_batch", "seed": "seed"},
}
MODEL_KEYS = ["hub", "revision", "max_tokens", "name"]
# optional keys (improvements round, Dec 2026); left out = the earlier behaviour
OPTIONAL = {"data": {"train_gene_fraction": "train_gene_fraction"},
            "training": {"lr_schedule": "lr_schedule", "warmup_steps": "warmup_steps",
                         "clip_frozen": "clip_frozen", "focal_gamma": "focal_gamma",
                         "train_sample_bases": "train_sample_bases"}}
# the types step 21's command line gives these arguments (so a config run records the same values)
FLOATS = {"min_delta", "lr_backbone", "wd_backbone", "clip", "focal_gamma",
          "train_gene_fraction"}
INTS = {"window", "lora_rank", "max_epochs", "patience", "epoch_bases", "batch_bases",
        "val_bases", "micro_batch", "seed", "warmup_steps", "train_sample_bases"}


def load(path):
    """The config file at path -> (model, args). model: {hub, revision, max_tokens, name}.
    args: {step 21's argument name: value}, ready for argparse's set_defaults."""
    import yaml

    p = Path(path)
    cfg = yaml.safe_load(p.read_text())
    want = ["run", "model", "head", *SECTIONS]
    if not isinstance(cfg, dict) or sorted(cfg) != sorted(want):
        raise SystemExit(f"{p}: wanted the parts {want}, found {sorted(cfg or {})}")
    model = cfg["model"]
    if sorted(model) != sorted(MODEL_KEYS):
        raise SystemExit(f"{p}: model needs {MODEL_KEYS}, found {sorted(model)}")
    model = {**model, "max_tokens": int(model["max_tokens"])}
    args = {"run": cfg["run"], "head": cfg["head"]}
    for sec, keys in SECTIONS.items():
        got = cfg[sec]
        opt = OPTIONAL.get(sec, {})
        if not isinstance(got, dict) or sorted(k for k in got if k not in opt) != sorted(keys) \
                or any(k not in keys and k not in opt for k in got):
            raise SystemExit(f"{p}: {sec} needs {sorted(keys)} (may add {sorted(opt)}), found "
                             f"{sorted(got or {})}")
        keys = {**keys, **{k: v for k, v in opt.items() if k in got}}
        for key, dest in keys.items():
            v = got[key]
            if v is not None and dest in FLOATS:
                v = float(v)
            elif v is not None and dest in INTS:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise SystemExit(f"{p}: {sec}.{key} must be a whole number, found {v!r}")
            args[dest] = v
    args["class_weight"] = ",".join(str(v) for v in args["class_weight"])   # step 21 reads "1,1,1"
    return model, args
