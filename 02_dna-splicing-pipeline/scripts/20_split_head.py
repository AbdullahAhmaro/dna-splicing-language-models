#!/usr/bin/env python3
"""
Step 20: the frozen NT-v2-50M + MLP head on a chromosome split made by
16_genome_dataset.py --name (default: splice_sites_genome_80_20).

    python scripts/20_split_head.py            # embed (GPU if there is one; resumable), train, report
    python scripts/20_split_head.py --smoke    # 1,500 windows per split, 3 epochs: does it run?
    python scripts/20_split_head.py --split <folder in data/genome/>
On the cluster: hpc/submit.sh hpc/split_head.sbatch [--smoke]

Data: data/genome/<split>/{train,val,test}.parquet, every window of each split, split by
chromosome (results/genome_dataset_<split>.md has the chromosomes and counts).

Embedding: the frozen NT-v2-50M at a pinned Hub revision, last-layer vectors of the token
covering base 300 and of the token before it (10_scan_gene.window_features: resumable, float16),
in data/emb/<model>/<split>/{train,val,test}.features.npy. Head input:
pair_features(C, P, "center_plus_prev_concat"), as in every earlier run of this variant. When
the embedding runs on a GPU, the first 32 test windows are embedded on the CPU too and the
largest difference is reported.

Head: 03_train_head.train_mlp, 03's recipe unchanged (1024 -> 256 -> 3, Adam 1e-3, batch 128,
early stopping on validation loss with patience 20, best weights kept), with one difference:
the validation rows are the whole val split, i.e. their own chromosomes, instead of a random
10% of train, so no validation window overlaps a training window. StandardScaler fit on train.
Seeds 0, 1, 2 (initial weights and batch order; the data are the same for every seed).

Test: every test window, scored with 03's evaluate() (accuracy, macro-F1, per class, confusion
matrix); also per test chromosome, and the share of each kind of negative called none.

Outputs: results/<run>/ (run = split_<what follows splice_sites_genome_>, + _smoke):
  summary.md, runs.json, figures/loss_curve.png (seed 0), figures/loss_curve_s<seed>.png
  (the other seeds), figures/confusion.png (test, mean over seeds); the heads, in 03's format,
  in data/emb/<model>/<split>/heads/head_s<seed>.pt.
"""

import argparse
import hashlib
import importlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from phase1_common import (EMB_DIR, GENOME_DIR, RESULTS_DIR, ROOT, label_names, load_label_info,
                           model_slug, pair_features, write_json_atomic)

th = importlib.import_module("03_train_head")      # train_mlp, evaluate
sg = importlib.import_module("10_scan_gene")       # window_features, window_pairs
ms = importlib.import_module("15_mlp_sizes")       # confusion_figure

MODEL = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
REVISION = "81b29e5786726d891dbf929404ef20adca5b36f1"   # the snapshot every earlier run used
VARIANT = "center_plus_prev_concat"
SPLITS = ("train", "val", "test")
CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
SEEDS = (0, 1, 2)
SMOKE_ROWS, SMOKE_EPOCHS = 1500, 3
CHUNK = 4096                 # embedding checkpoint
ROWS_CHUNK = 50_000          # building / standardising inputs
GROUPS = {"GT decoy": ("decoy", "donor-like (GT after)"),
          "AG decoy": ("decoy", "acceptor-like (AG before)"),
          "exon interior": ("exon_interior", ""), "intron interior": ("intron_interior", "")}


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    # "results/..." also on the cluster, where RESULTS_DIR sits outside ROOT (DNA_RESULTS_DIR)
    base = ROOT if p.is_relative_to(ROOT) else RESULTS_DIR.parent
    return p.relative_to(base).as_posix()


def load_split(folder, split, n=None):
    import pyarrow.parquet as pq

    t = pq.read_table(folder / f"{split}.parquet", columns=["sequence", "label", "name", "chrom"])
    m = pq.read_table(folder / f"{split}_meta.parquet", columns=["name", "group", "subtype"])
    if n is not None:
        t, m = t.slice(0, n), m.slice(0, n)
    d, md = t.to_pydict(), m.to_pydict()
    if d["name"] != md["name"]:
        raise SystemExit(f"{split}: the meta file is not row-aligned with the windows")
    d["group"] = [(g, s) for g, s in zip(md["group"], md["subtype"])]
    return d


def embed(key, seqs, emb_dir, source_sha, loaded):
    """[C, P] float16 vectors of the windows, via sg.window_features (resumable). The windows
    are laid end to end, so the window centred on base 600*i + 300 is exactly window i."""
    stem = emb_dir / key
    mpath = emb_dir / f"{key}.meta.json"
    if mpath.exists():
        meta = json.loads(mpath.read_text())
        if meta["source_sha1"] != source_sha or meta["n"] != len(seqs):
            raise SystemExit(f"{stem}.* was embedded from other windows; move it away and rerun")
    else:
        emb_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(mpath, {"source_sha1": source_sha, "n": len(seqs), "model": MODEL,
                                  "revision": REVISION,
                                  "content": "features[i] = [C, P] of window i, float16"})
    positions = np.arange(len(seqs), dtype=np.int64) * sg.WINDOW + sg.CENTER
    fpath = stem.with_name(stem.name + ".features.npy")
    prog = stem.with_name(stem.name + ".progress.json")
    if fpath.exists() and not prog.exists():
        print(f"{key}: {len(seqs):,} windows already embedded")
        return np.load(fpath, mmap_mode="r"), None
    if "model" not in loaded:
        import torch
        from transformers import AutoTokenizer

        from try_dna_models import load_model
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded["tok"] = AutoTokenizer.from_pretrained(MODEL, revision=REVISION,
                                                      trust_remote_code=True)
        loaded["model"], _ = load_model(MODEL, revision=REVISION)
        loaded["model"].to(dev).eval()
        loaded["torch"], loaded["device"] = torch, dev
        print(f"NT-v2-50M on {dev}" + (f" ({torch.cuda.get_device_name(0)})"
                                      if dev.type == "cuda" else ""), flush=True)
    batch = 128 if loaded["device"].type == "cuda" else 32
    print(f"{key}: embedding {len(seqs):,} windows (batch {batch}, checkpoint every {CHUNK:,})",
          flush=True)
    t0 = time.time()
    feats, _ = sg.window_features("".join(seqs), positions, loaded["tok"], loaded["model"],
                                  loaded["torch"], stem, batch=batch, chunk=CHUNK)
    return feats, round(time.time() - t0, 1)


def cpu_check(seqs, feats, loaded):
    """Embed a few windows on the CPU as well; the largest difference to the GPU vectors."""
    from try_dna_models import load_model

    torch = loaded["torch"]
    cpu_model, _ = load_model(MODEL, revision=REVISION)
    cpu_model.eval()
    C, P = sg.window_pairs(seqs, loaded["tok"], cpu_model, torch, batch=16)
    gpu = np.asarray(feats[:len(seqs)], np.float32)
    d = np.abs(np.stack([C, P], 1).astype(np.float16).astype(np.float32) - gpu)
    return {"windows": len(seqs), "max_abs_diff": round(float(d.max()), 5),
            "mean_abs_diff": float(d.mean()), "mean_abs_value": float(np.abs(gpu).mean())}


def inputs(F):
    """Head inputs (float32, n x 1024) from [C, P] features, in chunks."""
    out = np.empty((len(F), 2 * F.shape[2]), np.float32)
    for a in range(0, len(F), ROWS_CHUNK):
        f = np.asarray(F[a:a + ROWS_CHUNK], np.float32)
        out[a:a + len(f)] = pair_features(f[:, 0], f[:, 1], VARIANT)
    return out


def scale(scaler, X):
    for a in range(0, len(X), ROWS_CHUNK):
        X[a:a + ROWS_CHUNK] = scaler.transform(X[a:a + ROWS_CHUNK], copy=False)


def main():
    ap = argparse.ArgumentParser(description="Frozen NT-v2-50M head on a chromosome split.")
    ap.add_argument("--split", default="splice_sites_genome_80_20",
                    help="folder in data/genome/ written by 16_genome_dataset.py --name")
    ap.add_argument("--smoke", action="store_true",
                    help=f"{SMOKE_ROWS:,} windows per split, {SMOKE_EPOCHS} epochs: a quick test")
    args = ap.parse_args()

    folder = GENOME_DIR / args.split
    if not (folder / "val.parquet").exists():
        raise SystemExit(f"{folder}/ has no val.parquet; build it with 16_genome_dataset.py --name")
    run = "split_" + args.split.removeprefix("splice_sites_genome_") + ("_smoke" if args.smoke else "")
    out = RESULTS_DIR / run
    emb_dir = EMB_DIR / model_slug(MODEL) / (args.split + ("_smoke" if args.smoke else ""))
    n = SMOKE_ROWS if args.smoke else None
    names = label_names(load_label_info())
    classes = sorted(names)
    none = [c for c in classes if names[c] == "none"][0]
    print(f"run {run}: split {rel(folder)}" + ("  [SMOKE: not a result]" if args.smoke else ""))

    data, feats, secs, loaded = {}, {}, {}, {}
    for sp in SPLITS:
        data[sp] = load_split(folder, sp, n)
        tag = sha1(folder / f"{sp}.parquet") + (f":first{n}" if n else "")
        feats[sp], secs[sp] = embed(sp, data[sp]["sequence"], emb_dir, tag, loaded)
    check = None
    if loaded and loaded["device"].type == "cuda":
        check = cpu_check(data["test"]["sequence"][:32], feats["test"], loaded)
        print(f"GPU vs CPU on 32 test windows: max |diff| {check['max_abs_diff']}, mean "
              f"{check['mean_abs_diff']:.2e} (mean |value| {check['mean_abs_value']:.3f})")
    loaded.clear()

    import torch
    from sklearn.preprocessing import StandardScaler

    to_idx = {c: i for i, c in enumerate(classes)}
    y = {sp: np.array(data[sp]["label"]) for sp in SPLITS}
    yi = {sp: np.array([to_idx[v] for v in y[sp]]) for sp in SPLITS}
    X = {sp: inputs(feats[sp]) for sp in SPLITS}
    scaler = StandardScaler()
    for a in range(0, len(X["train"]), 120_000):
        scaler.partial_fit(X["train"][a:a + 120_000])
    for sp in SPLITS:
        scale(scaler, X[sp])
    counts = {sp: {"n": int(len(y[sp])), **{names[c]: int((y[sp] == c).sum()) for c in classes},
                   "chromosomes": sorted(set(data[sp]["chrom"]), key=CHROMS.index)}
              for sp in SPLITS}
    for sp in SPLITS:
        print(f"{sp:<6} {counts[sp]['n']:>8,} windows on {', '.join(counts[sp]['chromosomes'])}")
    chroms = np.array(data["test"]["chrom"])
    groups = data["test"]["group"]
    group_mask = {k: np.array([g == v for g in groups]) for k, v in GROUPS.items()}

    heads_dir = emb_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in SEEDS:
        a = argparse.Namespace(lr=1e-3, weight_decay=0.0, batch_size=128,
                               max_epochs=SMOKE_EPOCHS if args.smoke else 300, patience=20,
                               seed=seed)
        fig = out / "figures" / ("loss_curve.png" if seed == 0 else f"loss_curve_s{seed}.png")
        curve = (fig, f"NT-v2-50M frozen + MLP head, {args.split}, seed {seed}"
                      + (" (SMOKE)" if args.smoke else ""),
                 f"train {len(y['train']):,} windows · validation = the val split, "
                 f"{len(y['val']):,} windows on {', '.join(counts['val']['chromosomes'])}")
        print(f"\nseed {seed}: fit on {len(y['train']):,}, early stopping on {len(y['val']):,}",
              flush=True)
        t0 = time.time()
        mlp, best, hist = th.train_mlp(X["train"], yi["train"], X["val"], yi["val"],
                                       len(classes), a, curve)
        train_secs = time.time() - t0
        with torch.no_grad():
            lg = torch.cat([mlp(torch.from_numpy(X["test"][i:i + ROWS_CHUNK]))
                            for i in range(0, len(X["test"]), ROWS_CHUNK)])
        pred = np.array(classes)[lg.argmax(1).numpy()]
        met = th.evaluate(y["test"], pred, classes, names)
        per_chrom = {}
        for c in counts["test"]["chromosomes"]:
            m = chroms == c
            e = th.evaluate(y["test"][m], pred[m], classes, names)
            per_chrom[c] = {"n": int(m.sum()), "accuracy": e["accuracy"], "macro_f1": e["macro_f1"]}
        m = np.isin(chroms, ["chr20", "chr21"])
        if m.any():
            e = th.evaluate(y["test"][m], pred[m], classes, names)
            per_chrom["chr20+chr21"] = {"n": int(m.sum()), "accuracy": e["accuracy"],
                                        "macro_f1": e["macro_f1"]}
        neg = {k: {"n": int(mk.sum()), "called_none": round(float((pred[mk] == none).mean()), 4)}
               for k, mk in group_mask.items() if mk.any()}
        torch.save({"state_dict": mlp.state_dict(), "in_dim": int(X["test"].shape[1]),
                    "hidden": 256, "dropout": 0.2, "classes": [int(c) for c in classes],
                    "class_names": [names[c] for c in classes],
                    "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
                    "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
                    "model": MODEL, "revision": REVISION, "variant": VARIANT,
                    "train": f"{args.split} train split", "n_train": int(len(y["train"])),
                    "seed": seed}, heads_dir / f"head_s{seed}.pt")
        bh = hist[best["epoch"] - 1]
        runs.append({"seed": seed, "best_epoch": best["epoch"], "epochs_run": len(hist),
                     "best_val_loss": bh["val_loss"], "best_val_acc": bh["val_acc"],
                     "best_val_macro_f1": bh["val_macro_f1"],
                     "test_accuracy": met["accuracy"], "test_macro_f1": met["macro_f1"],
                     "per_class": met["per_class"], "confusion_matrix": met["confusion_matrix"],
                     "per_test_chromosome": per_chrom, "negatives_called_none": neg,
                     "train_seconds": round(train_secs, 1), "loss_curve": rel(fig),
                     "history": hist})
        print(f"seed {seed}: kept epoch {best['epoch']} (ran {len(hist)}), test accuracy "
              f"{met['accuracy']:.4f}, macro-F1 {met['macro_f1']:.4f}, {train_secs:.0f}s",
              flush=True)
        th.print_report(f"seed {seed}, test (n={len(pred):,})", met)

    f1s = np.array([r["test_macro_f1"] for r in runs])
    accs = np.array([r["test_accuracy"] for r in runs])
    mats = [r["confusion_matrix"]["matrix"] for r in runs]
    cnames = runs[0]["confusion_matrix"]["names"]
    short = args.split.removeprefix("splice_sites_genome_").replace("_", "/")
    ms.confusion_figure(out / "figures" / "confusion.png",
                        f"Test confusion matrix, {short} split" + (" (SMOKE)" if args.smoke else ""),
                        mats, cnames)
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "smoke": args.smoke, "split": args.split, "folder": rel(folder), "run": run,
           "model": MODEL, "revision": REVISION, "variant": VARIANT, "counts": counts,
           "embedding_seconds": secs, "gpu_vs_cpu_check": check,
           "recipe": "03_train_head.train_mlp: Linear(1024,256) -> ReLU -> Dropout(0.2) -> "
                     "Linear(256,3), Adam(lr=1e-3), batch 128, max 300 epochs, early stopping on "
                     "validation loss (patience 20), best weights kept; validation = the val "
                     "split; StandardScaler fit on train",
           "seeds": list(SEEDS),
           "test_macro_f1": {"mean": round(float(f1s.mean()), 4),
                             "sd": round(float(f1s.std(ddof=1)), 4) if len(f1s) > 1 else 0.0,
                             "per_seed": f1s.tolist()},
           "test_accuracy": {"mean": round(float(accs.mean()), 4),
                             "sd": round(float(accs.std(ddof=1)), 4) if len(accs) > 1 else 0.0,
                             "per_seed": accs.tolist()},
           "runs": runs}
    write_json_atomic(out / "runs.json", res)
    write_summary(out, res, names)
    print(f"\ntest macro-F1 {res['test_macro_f1']['mean']:.4f} ± {res['test_macro_f1']['sd']:.4f}"
          f" over seeds {list(SEEDS)}; wrote {rel(out)}/")
    return 0


def write_summary(out, res, names):
    r0, c = res["runs"][0], res["counts"]
    f1, acc = res["test_macro_f1"], res["test_accuracy"]
    md = [f"# Frozen NT-v2-50M + MLP head on `{res['split']}`" +
          (" (SMOKE run: not a result)" if res["smoke"] else ""), "",
          f"_Generated by `scripts/20_split_head.py{' --smoke' if res['smoke'] else ''}` on "
          f"{res['generated_utc'][:16]} UTC; every number is in `runs.json`._", "",
          "Split by chromosome (built by `16_genome_dataset.py --name`; counts in "
          f"`results/genome_dataset_{res['split']}.md`):", "",
          "| split | chromosomes | windows | none | acceptor | donor |",
          "|---|---|---:|---:|---:|---:|"]
    for sp in SPLITS:
        md.append(f"| {sp} | {', '.join(c[sp]['chromosomes'])} | {c[sp]['n']:,} | "
                  f"{c[sp]['none']:,} | {c[sp]['acceptor']:,} | {c[sp]['donor']:,} |")
    md += ["", f"Model `{res['model']}` (revision `{res['revision'][:10]}`), frozen; head input "
           f"`{res['variant']}` (1,024 numbers). Recipe: {res['recipe']}. Seeds "
           f"{', '.join(map(str, res['seeds']))}.", "",
           "## Test result", "",
           f"**Macro-F1 {f1['mean']:.4f} ± {f1['sd']:.4f}** (mean ± SD over "
           f"{len(res['runs'])} seeds; per seed " + ", ".join(f"{v:.4f}" for v in f1['per_seed'])
           + f"). Accuracy {acc['mean']:.4f} ± {acc['sd']:.4f}. Test = {c['test']['n']:,} windows.",
           "", "| seed | kept epoch (of) | val loss | val macro-F1 | test accuracy | test macro-F1 |",
           "|---:|---:|---:|---:|---:|---:|"]
    for r in res["runs"]:
        md.append(f"| {r['seed']} | {r['best_epoch']} ({r['epochs_run']}) | {r['best_val_loss']:.4f} "
                  f"| {r['best_val_macro_f1']:.4f} | {r['test_accuracy']:.4f} | "
                  f"{r['test_macro_f1']:.4f} |")
    cm = r0["confusion_matrix"]
    md += ["", "Confusion matrix, seed 0 (rows = true class, columns = predicted):", "",
           "| true \\ predicted | " + " | ".join(cm["names"]) + " | recall |",
           "|---|" + "---:|" * (len(cm["names"]) + 1)]
    for nm, row in zip(cm["names"], cm["matrix"]):
        md.append(f"| **{nm}** | " + " | ".join(f"{v:,}" for v in row) +
                  f" | {r0['per_class'][nm]['recall']:.4f} |")
    md += ["", "Per class, seed 0: " + "; ".join(
        f"{k} precision {v['precision']:.4f}, recall {v['recall']:.4f}, F1 {v['f1']:.4f}"
        for k, v in r0["per_class"].items()) + ".", "",
        "Per test chromosome, macro-F1 (seed 0): " + ", ".join(
            f"{k} {v['macro_f1']:.4f} (n={v['n']:,})" for k, v in r0["per_test_chromosome"].items())
        + ".", "",
        "Test negatives called none (seed 0): " + ", ".join(
            f"{k} {v['called_none']:.4f} (n={v['n']:,})" for k, v in r0["negatives_called_none"].items())
        + ".", "",
        "## Figures", "",
        "![Loss curve, seed 0](figures/loss_curve.png)", "",
        "![Test confusion matrix, mean over seeds](figures/confusion.png)", "",
        "Other seeds: " + ", ".join(f"`figures/loss_curve_s{r['seed']}.png`"
                                    for r in res["runs"][1:]) + "."]
    ck = res["gpu_vs_cpu_check"]
    if ck:
        md += ["", f"Embedding: GPU vectors against a CPU embedding of the first {ck['windows']} "
               f"test windows: largest difference {ck['max_abs_diff']} (mean "
               f"{ck['mean_abs_diff']:.1e}; mean size of a value {ck['mean_abs_value']:.3f})."]
    md.append("")
    (out / "summary.md").write_text("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
