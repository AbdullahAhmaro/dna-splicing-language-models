#!/usr/bin/env python3
"""
Print what the window classifier sees at every step, with the shape of each step,
for the first few training and test windows.

    python scripts/inspect_shapes.py                   # first train + first test window
    python scripts/inspect_shapes.py --n 3             # first 3 of each
    python scripts/inspect_shapes.py --per-class       # first none, acceptor and donor of each
    python scripts/inspect_shapes.py --data data/genome/split_80_20   # another split folder
    python scripts/inspect_shapes.py --head <head.pt>  # a particular trained head

It uses the pipeline's own functions (10_scan_gene.window_pairs, phase1_common.pair_features,
the head format of 03_train_head.py), so what it prints is what the real runs do. It writes
no files. On the laptop CPU it takes under a minute (it loads NT-v2-50M once).

To stop at a step in VS Code, put a breakpoint on a line marked "# STEP" (see
docs/INPUT_OUTPUT.md, "How to debug it").
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np

from phase1_common import (EMB_DIR, GENOME_DEFAULT_DIR, ROOT, genome_emb_dir, label_names,
                           load_label_info, model_slug, pair_features)

sg = importlib.import_module("10_scan_gene")       # window_pairs, CENTER, WINDOW

MODEL = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
VARIANT = "center_plus_prev_concat"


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


def main():
    ap = argparse.ArgumentParser(description="Shapes at every step of the window classifier.")
    ap.add_argument("--n", type=int, default=1, help="windows per split (default 1)")
    ap.add_argument("--data", default=str(GENOME_DEFAULT_DIR),
                    help="folder with train.parquet and test.parquet (default: the genome dataset)")
    ap.add_argument("--head", default=None, help="trained head .pt (default: newest found)")
    ap.add_argument("--per-class", action="store_true",
                    help="instead of the first N rows: the first N rows of each class")
    args = ap.parse_args()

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
