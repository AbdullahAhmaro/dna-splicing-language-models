#!/usr/bin/env python3
"""
Print what a model sees at every step, with the shape of each step.

The window classifier (docs/INPUT_OUTPUT.md section 1), first training and test windows:

    python scripts/inspect_shapes.py                   # first train + first test window
    python scripts/inspect_shapes.py --n 3             # first 3 of each
    python scripts/inspect_shapes.py --per-class       # first none, acceptor and donor of each
    python scripts/inspect_shapes.py --data data/genome/split_80_20   # another split folder
    python scripts/inspect_shapes.py --head <head.pt>  # a particular trained head

It uses the pipeline's own functions (10_scan_gene.window_pairs, phase1_common.pair_features,
the head format of 03_train_head.py), so what it prints is what the real runs do. It writes
no files. On the laptop CPU it takes under a minute (it loads NT-v2-50M once).

A trained per-position model (section 4b; default: the best one, E4 = NT-v2-500M fine-tuned,
6,000 letters, U-Net head), on one real test window:

    python scripts/inspect_shapes.py --per-position                    # e4_500m_full6000
    python scripts/inspect_shapes.py --per-position e2_unet6000        # another step-21 run
    hpc/submit.sh hpc/inspect_shapes.sbatch --per-position             # on the cluster (1 GPU)

The window is the one step 21 shows as its example (the first test window with one donor, one
acceptor and no ignored letter), read inside the run's window of genome as step 21 reads it. It
uses step 21's own functions (context_windows, token_ids, Backbone, build_head, predict) and the
kept head.pt, and checks the probabilities against the run's saved test_probs.npy. It needs the
cluster's data: data/genome/per_position_80_20/, the genome, and the run's head.pt.

To stop at a step in VS Code, put a breakpoint on a line marked "# STEP" (see
docs/INPUT_OUTPUT.md, "How to debug it").
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from phase1_common import (EMB_DIR, GENOME_DEFAULT_DIR, ROOT, genome_emb_dir, label_names,
                           load_label_info, model_slug, pair_features)

sg = importlib.import_module("10_scan_gene")       # window_pairs, CENTER, WINDOW

MODEL = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
VARIANT = "center_plus_prev_concat"
BEST_RUN = "e4_500m_full6000"       # the best per-position model so far (docs/EXPERIMENTS.md)
PART = {"inp": "Linear + GELU + Dropout, per token",       # the head's parts, in plain words
        "enc1": "2 convolutions (kernel 5) + GELU",
        "down1": "convolution, stride 2: half the tokens",
        "enc2": "2 convolutions",
        "down2": "convolution, stride 2: half again",
        "mid": "2 convolutions",
        "up2": "transposed convolution: twice the tokens",
        "dec2": "2 convolutions on [up2, enc2] joined",
        "up1": "transposed convolution: twice again",
        "dec1": "2 convolutions on [up1, enc1] joined",
        "out": "Dropout + Linear, per token: 6 letters x 3",
        "mlp": "Linear, ReLU, Dropout, Linear, per token"}


def show_sequence(seq, centre):
    """The window in rows of 60 bases, with the centre base in [brackets]."""
    for a in range(0, len(seq), 60):
        row = seq[a:a + 60]
        if a <= centre < a + 60:
            k = centre - a
            row = f"{row[:k]}[{row[k]}]{row[k + 1:]}"
        print(f"      {a:>3}  {row}")


def find_head(path):
    """A trained head in 03's format, newest first; None means an untrained head is used."""
    if path:
        return Path(path)
    heads = genome_emb_dir(MODEL) / "heads"
    for name in ("head_n529152_s0.pt", "head_n120000_s0.pt"):
        if (heads / name).exists():
            return heads / name
    found = sorted(heads.glob("*.pt"), key=lambda p: p.stat().st_mtime) if heads.exists() else []
    if found:
        return found[-1]
    old = EMB_DIR / model_slug(MODEL) / VARIANT / "head_mlp.pt"
    return old if old.exists() else None


def first_row(path):
    """Row 0 of a per-position parquet, without reading the whole file: (columns, labels)."""
    import pyarrow.parquet as pq

    row = next(pq.ParquetFile(path).iter_batches(batch_size=1)).to_pydict()
    y = np.asarray(row.pop("labels")[0], np.int8)
    return {k: v[0] for k, v in row.items()}, y


def label_counts(y):
    return (f"0 none {int((y == 0).sum()):,}, 1 acceptor {int((y == 1).sum()):,}, "
            f"2 donor {int((y == 2).sum()):,}, -100 ignore {int((y == -100).sum()):,}")


def per_position(run):
    """Every step of a trained per-position model (step 21's run) on one real test window."""
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    from phase1_common import GENOME_DIR, RESULTS_DIR

    pp = importlib.import_module("21_per_position")     # the per-position pipeline itself
    found = sorted(EMB_DIR.glob(f"*/*/{run}/head.pt"))
    if len(found) != 1:
        raise SystemExit(f"run {run}: wanted one data/emb/<model>/<data>/{run}/head.pt, found "
                         f"{len(found)}")
    head_path = found[0]
    data_name = head_path.parent.parent.name
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(head_path, map_location="cpu")
    pp.use_model(pp.model_key(ck["model"]))
    if ck.get("revision", pp.REVISION) != pp.REVISION:
        raise SystemExit(f"{pp.rel(head_path)} was trained on another revision of {pp.MODEL}")
    W, kind, ft = ck.get("window", pp.WINDOW), ck.get("head", "mlp"), ck.get("finetune", "none")
    bf16, lora = ck.get("amp", "fp32") == "bf16", ck.get("lora") or {}
    T, pad, N = W // pp.K, (W - pp.WINDOW) // 2, pp.WINDOW
    info_path = RESULTS_DIR / run / "runs.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    test_data = info.get("test_data", "per_position_80_20")
    fmt = lambda v: "[" + ", ".join(f"{float(x):.4f}" for x in v) + "]"  # noqa: E731
    print(f"Run     {run}: {pp.MODEL_NAME}, backbone {ft} ({ck.get('amp', 'fp32')}), head {kind}, "
          f"{W:,}-letter windows, kept epoch {ck['epoch']}")
    print(f"Head    {pp.rel(head_path)}")
    print(f"Device  {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    # STEP 0: one training window (what the model learns from): X = D letters, Y = D labels
    row, ytr = first_row(GENOME_DIR / data_name / "train.parquet")
    D = len(row["sequence"])
    print(f"\nTraining window (row 0 of data/genome/{data_name}/train.parquet): {row['name']} "
          f"({row['gene']})")
    print(f"   X str, len {D:,}" + (f" (cut into {D // W} pieces of {W:,})" if D != W else "")
          + f";  Y {ytr.shape} {ytr.dtype}: {label_counts(ytr)}")
    print("Below: one test window, step by step.")

    # STEP 1: X, one real test window: 600 letters, read inside W letters of genome (as step 21)
    td, ty = pp.gdata.read_pp(GENOME_DIR / test_data / "test.parquet")
    i = pp.pick_example(ty)                             # step 21's example window
    if pad:
        seqs, kept = pp.context_windows({k: v[:i + 1] for k, v in td.items()}, pad)
        if not len(kept) or kept[-1] != i:
            raise SystemExit(f"test window {i} cannot be read inside {W:,} letters of genome")
        x, row_p = seqs[-1], len(kept) - 1
    else:
        x, row_p = td["sequence"][i], i
    if x[pad:pad + N] != td["sequence"][i]:
        raise SystemExit(f"test window {i}: its context does not hold it")
    y = ty[i]
    print(f"\n1. X       test window {i} of data/genome/{test_data}/test.parquet: {td['name'][i]} "
          f"({td['gene'][i]}), gene direction")
    print(f"           read inside {W:,} letters of genome ({pad:,} more on each side): "
          f"str, len {len(x):,}")
    print(f"           letters {pad:,}..{pad + N - 1:,} = the {N} letters of the test window "
          f"(checked); X starts {x[:24]}...")

    # STEP 2: Y, one label per letter of the test window (the context letters are not scored)
    sites = [(int(b), pp.CLASS_NAMES[y[b]]) for b in np.flatnonzero((y == 1) | (y == 2))]
    print(f"2. Y       {y.shape} {y.dtype}: {label_counts(y)}")
    for b, c in sites:
        a = pad + b
        cut = (f"{x[a - 10:a]}|{x[a:a + 10]} (intron|exon)" if c == "acceptor"
               else f"{x[a - 9:a + 1]}|{x[a + 1:a + 11]} (exon|intron)")
        print(f"           true {c:<8} letter {b} of the window = letter {a:,} of X: {cut}")

    # STEP 3: token ids: <cls> + W/6 six-letter tokens (step 21's token_ids, which checks itself
    # against the tokenizer)
    tok = AutoTokenizer.from_pretrained(pp.MODEL, revision=pp.REVISION, trust_remote_code=True)
    ids = torch.from_numpy(pp.token_ids([x], tok, W))
    pieces = tok.convert_ids_to_tokens(ids[0].tolist())
    print(f"3. tokens  input_ids {tuple(ids.shape)} (batch, tokens) {ids.dtype}: {pieces[0]!r} + "
          f"{T:,} tokens of 6 letters")
    print(f"           first ids {ids[0, :4].tolist()} = {pieces[:4]}")
    for b, c in sites:
        a = pad + b
        print(f"           letter {a:,} ({c}) is letter {a % pp.K} of token {a // pp.K} = input "
              f"position {a // pp.K + 1}: {pieces[a // pp.K + 1]!r}")

    # STEP 4: the DNA model's last layer, one vector per token (fine-tuned runs: weights from head.pt)
    bb = pp.Backbone(torch, dev, ft, lora.get("rank", 8), lora.get("alpha", 16), bf16)
    bb.load_state(ck.get("backbone"))
    n_bb = sum(p.numel() for p in bb.model.parameters())
    with torch.no_grad():
        h = bb(ids)
    how = {"none": "frozen", "full": "fine-tuned, all its weights loaded from head.pt",
           "lora": "frozen + its LoRA weights from head.pt"}[ft]
    print(f"4. {pp.MODEL_NAME}  {n_bb:,} weights, {how}" + (", bfloat16 autocast" if bf16 else ""))
    print(f"           last layer {tuple(h.shape)} (batch, tokens, hidden) {h.dtype}")

    # STEP 5: the head, part by part (hooks on the real head record each part's input and output)
    head = pp.build_head(torch, nn, kind, bb.dim).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    seen = []
    hooks = [m.register_forward_hook(
        lambda m, a, o, nm=nm: seen.append((nm, tuple(a[0].shape), tuple(o.shape))))
        for nm, m in head.named_children()]
    with torch.no_grad():
        z = head(h)
        s = (h[:, 1:, :] - head.mean) / head.std
    for hk in hooks:
        hk.remove()
    print(f"5. head    {pp.HEAD_NAMES[kind]}, {sum(p.numel() for p in head.parameters()):,} weights")
    print(f"           {'drop <cls>, standardise':<44} -> {tuple(s.shape)}")
    for nm, a, o in seen:
        print(f"           {nm:<6}{PART.get(nm, ''):<38} {a} -> {o}")
    print(f"           {'reshape: token t -> letters 6t..6t+5':<44} -> {tuple(z.shape)} "
          f"(batch, letters, 3 scores)")

    # STEP 6: probabilities: softmax over the 3 classes at each letter; keep the test window's 600
    with torch.no_grad():
        prob = torch.softmax(z, -1)
    P = pp.predict(head, bb, ids, torch, keep=(pad, pad + N))[0].astype(np.float32)
    mine = prob[0, pad:pad + N].float().cpu().numpy()
    print(f"6. softmax {tuple(prob.shape)}: each row = [P(none), P(acceptor), P(donor)], sums to 1 "
          f"(largest error {float((prob.sum(-1) - 1).abs().max()):.1e})")
    print(f"           letters {pad:,}..{pad + N - 1:,} kept: {P.shape}, by 21_per_position.predict "
          f"as in the runs (float16; largest difference from above {np.abs(P - mine).max():.1e})")
    for b, c in sites:
        print(f"           letter {b:>3} (true {c}): {fmt(P[b])}")
    for c in ("acceptor", "donor"):
        top = np.argsort(-P[:, pp.COL[c]], kind="stable")[:3]
        print(f"           highest P({c}): "
              + ", ".join(f"letter {b} = {P[b, pp.COL[c]]:.4f}" for b in top))
    saved = head_path.parent / "test_probs.npy"
    if saved.exists():
        Ps = np.load(saved, mmap_mode="r")
        diff = np.abs(np.asarray(Ps[row_p], np.float32) - P).max()
        print(f"           check: row {row_p:,} of the run's test_probs.npy {Ps.shape}, largest "
              f"difference {diff:.1e}")
    ex = info.get("example")
    if ex:
        print(f"           the run's example window is {ex['name']}: "
              + ("the same window" if ex["name"] == td["name"][i] else "ANOTHER window"))

    # STEP 7: the loss: cross-entropy at every labelled letter (-100 left out), one number
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(ck.get("class_weight", [1.0, 1.0, 1.0]),
                                                      dtype=torch.float32, device=dev),
                                  ignore_index=pp.IGNORE)
    lg, yy = z[:, pad:pad + N].reshape(-1, 3), torch.from_numpy(y).long().to(dev).reshape(-1)
    with torch.no_grad():
        loss = float(loss_fn(lg, yy))
    print(f"7. loss    scores {tuple(lg.shape)}, labels {tuple(yy.shape)} -> cross-entropy {loss:.4f} "
          f"(training: all {W:,} letters of each training window)")

    # STEP 8: top-k, the score of every run: k = the true sites of a class; the k highest letters
    # (2-letter tolerance). Here on this one window, with the same function as for whole genes.
    for c in ("acceptor", "donor"):
        true = [b for b, cc in sites if cc == c]
        if true:
            s_u, lo, hi = pp.rep.unit_table(P[:, pp.COL[c]], np.arange(N), 0, N)
            hits, picks, _ = pp.rep.top_k(s_u, lo, hi, true, len(true))
            print(f"8. top-k   {c:<8} k = {len(true)}: picked letter {[p[0] for p in picks]}, true "
                  f"{true} -> {hits}/{len(true)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Shapes at every step of the window classifier.")
    ap.add_argument("--n", type=int, default=1, help="windows per split (default 1)")
    ap.add_argument("--data", default=str(GENOME_DEFAULT_DIR),
                    help="folder with train.parquet and test.parquet (default: the genome dataset)")
    ap.add_argument("--head", default=None, help="trained head .pt (default: newest found)")
    ap.add_argument("--per-class", action="store_true",
                    help="instead of the first N rows: the first N rows of each class")
    ap.add_argument("--per-position", nargs="?", const=BEST_RUN, metavar="RUN",
                    help="instead: a trained per-position model (step 21's run name) on one real "
                         f"test window (no RUN: {BEST_RUN}, the best so far)")
    args = ap.parse_args()
    if args.per_position:
        return per_position(args.per_position)

    import pyarrow.parquet as pq
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    from try_dna_models import get_hidden, load_model

    names = label_names(load_label_info())          # {0: 'none', 1: 'acceptor', 2: 'donor'}
    data = Path(args.data)
    rows = {}
    for split in ("train", "test"):
        t = pq.read_table(data / f"{split}.parquet")
        cols = [c for c in ("sequence", "label", "name", "chrom") if c in t.column_names]
        if args.per_class:
            lab = np.asarray(t.column("label"))
            take = np.sort(np.concatenate([np.flatnonzero(lab == c)[:args.n] for c in names]))
        else:
            take = np.arange(min(args.n, t.num_rows))
        rows[split] = t.select(cols).take(take).to_pydict()
        rows[split]["row"] = take.tolist()

    print(f"Model {MODEL} (frozen), head input = {VARIANT}")
    print(f"Data  {data.relative_to(ROOT) if data.is_relative_to(ROOT) else data}")
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model, _ = load_model(MODEL)
    model.eval()

    head_path = find_head(args.head)
    if head_path:
        h = torch.load(head_path)
        print(f"Head  {head_path.relative_to(ROOT) if head_path.is_relative_to(ROOT) else head_path}"
              f" (trained, {h.get('n_train', '?')} windows)")
    else:
        h = None
        print("Head  none found: using an UNTRAINED head (random weights). The shapes are the "
              "same; the prediction means nothing.")
    in_dim = 2 * model.config.hidden_size
    mlp = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 3))
    if h:
        mlp.load_state_dict(h["state_dict"])
    mlp.eval()

    for split in ("train", "test"):
        for i in range(len(rows[split]["sequence"])):
            seq = rows[split]["sequence"][i]
            y = int(rows[split]["label"][i])
            print("\n" + "=" * 78)
            print(f"{split} row {rows[split]['row'][i]}: {rows[split].get('name', ['?'])[i]}")
            print("=" * 78)

            # STEP 1: the raw input, a 600-letter string; Y is the class of base 300
            print(f"1. raw input   str, len {len(seq)}; centre base = seq[{sg.CENTER}] = "
                  f"{seq[sg.CENTER]!r}")
            show_sequence(seq, sg.CENTER)
            print(f"   Y = {y} ({names[y]})   bases 298-299 {seq[298:300]!r}, 301-302 "
                  f"{seq[301:303]!r}")

            # STEP 2: tokenizer: <cls> + 100 six-letter tokens
            enc = tok([seq], return_tensors="pt")
            ids = enc["input_ids"]
            pieces = tok.convert_ids_to_tokens(ids[0].tolist())
            print(f"2. tokens      input_ids {tuple(ids.shape)} (batch, tokens): "
                  f"{pieces[0]!r} + {ids.shape[1] - 1} tokens of 6 bases")
            c_idx = 1 + sg.CENTER // 6                   # <cls> is index 0
            print(f"   token {c_idx - 1} = {pieces[c_idx - 1]!r} (bases {sg.CENTER - 6}-"
                  f"{sg.CENTER - 1}) = previous token P")
            print(f"   token {c_idx} = {pieces[c_idx]!r} (bases {sg.CENTER}-{sg.CENTER + 5}) "
                  "= centre token C")

            # STEP 3: the frozen model: one 512-number vector per token
            with torch.no_grad():
                hid = get_hidden(model, enc, torch)
            print(f"3. NT-v2-50M   last hidden layer {tuple(hid.shape)} (batch, tokens, hidden)")

            # STEP 4: keep two of the 101 vectors (the pipeline's own function)
            C, P = sg.window_pairs([seq], tok, model, torch)
            assert np.allclose(C[0], hid[0, c_idx].float().numpy(), atol=1e-4)
            assert np.allclose(P[0], hid[0, c_idx - 1].float().numpy(), atol=1e-4)
            print(f"4. two tokens  C {C.shape}, P {P.shape} (= hidden[0, {c_idx}] and "
                  f"hidden[0, {c_idx - 1}], checked)")

            # STEP 5: the feature vector X = [C, P]
            X = pair_features(C, P, VARIANT)
            print(f"5. feature X   {X.shape} = concat(C, P), rounded to float16 and back")

            # STEP 6: standardise with the scaler saved in the head file
            xt = torch.as_tensor(X, dtype=torch.float32)
            if h:
                xt = (xt - h["scaler_mean"]) / h["scaler_scale"]
            print(f"6. scaled X    {tuple(xt.shape)} (x - mean) / std, per column")

            # STEP 7: the MLP head, layer by layer
            with torch.no_grad():
                z = xt
                for layer in mlp:
                    z = layer(z)
                    print(f"7. {type(layer).__name__:<12}{tuple(z.shape)}")
                prob = torch.softmax(z, dim=-1)[0]
            pred = int(prob.argmax())
            fmt = lambda v: "[" + ", ".join(f"{float(x):.3f}" for x in v) + "]"  # noqa: E731
            print(f"   logits {fmt(z[0])}   softmax {fmt(prob)}   (order: "
                  f"{', '.join(names[c] for c in sorted(names))})")

            # STEP 8: prediction vs Y
            print(f"8. predicted   {pred} ({names[pred]})   true Y = {y} ({names[y]})   "
                  f"{'correct' if pred == y else 'WRONG'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
