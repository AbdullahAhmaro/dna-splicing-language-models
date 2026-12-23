#!/usr/bin/env python3
"""
Step 21: the per-position ("where") model, version 1 of docs/PER_POSITION_PLAN.md.

    python scripts/21_per_position.py --config configs/e3_lora6000.yaml          # one run of the ladder
    python scripts/21_per_position.py --config configs/e3_lora6000.yaml --smoke  # its smoke run
(configs/: one YAML per run, with the DNA model, data, window, head, fine-tuning and training
settings; scripts/run_config.py reads it. A new DNA model or run = a new YAML file.)
The same settings can also be given one by one, as for the runs before the config files:

    python scripts/21_per_position.py --smoke                 # a few windows, 2 epochs, 2 genes
    python scripts/21_per_position.py                         # the real run
    python scripts/21_per_position.py --class-weight 1,10,10 --run per_position_w10
    python scripts/21_per_position.py --score-only            # score again from the saved head
    python scripts/21_per_position.py --data per_position_tiled6000_80_20 --run e1_ctx6000 \
        --epoch-bases 178279200 --val-bases 19197600 --min-delta 0     # experiment E1 (see below)
On the cluster: hpc/submit.sh -p l40s hpc/per_position.sbatch [arguments], or for an experiment
(this script, then step 22 on all test genes): hpc/submit.sh hpc/pp_experiment.sbatch <run> <data> [arguments]

Longer windows (experiment E1, docs/EXPERIMENTS.md). Everything below is written for 600 letters,
but the window is W = the data's window (--data from 16_genome_dataset.py --per-position --tile W),
or --window W to cut each data window into back-to-back pieces of W (same bases, less context):
W letters -> W/6 tokens + <cls> -> (W, 3). --epoch-bases, --batch-bases and --val-bases keep the
bases per epoch, per batch and in validation the same for every W (defaults: the 600-base run's).
Test windows: always the 600-base test windows of --test-data (per_position_80_20), each read
inside W bases of genome ((W-600)/2 more on each side) and scored on its middle 600 letters, so the
window table compares straight with the 600-base run. Whole genes: W-base windows every W/2
bases, every base taken from the window where it is most central (the middle half).

X: a 600-letter window (data/genome/per_position_80_20/, built by 16_genome_dataset.py
--per-position), read in the gene's direction. NT-v2 cuts it into 100 tokens of 6 letters plus
<cls> in front: input_ids (101,).
Backbone: NT-v2-50M at the pinned revision of every earlier run, FROZEN: it runs under no_grad
in every step and its weights never change. Last-layer vectors: (101, 512); <cls> dropped:
(100, 512).
Head (version 1): the same small MLP on every token, Linear 512->256, ReLU, Dropout 0.2,
Linear 256->18, then reshape (100, 18) -> (100, 6, 3) -> (600, 3): row b = the [none, acceptor,
donor] scores of base b (token t covers bases 6t .. 6t+5, counting tokens from 0 after <cls>).
Before the MLP every vector is standardised with a mean and SD per dimension, measured on 1,024
training windows (03's StandardScaler, in the head).
Loss: cross-entropy at every base, averaged over the bases of the batch; bases labelled -100
are left out. --class-weight gives none/acceptor/donor weights (default 1,1,1).
Training: 03_train_head's recipe: Adam lr 1e-3, batch 128 windows, early stopping on validation
loss (patience 20, at most --max-epochs epochs), best weights kept; validation = the val split
(chr2). A loss curve is drawn.
Per epoch the run keeps one row ("history" in runs.json and in head.pt; curves: step 30): the
train loss during the epoch, the validation loss and top-k after it, and, since 22 Dec 2026,
the loss and top-k on a fixed sample of training windows after it (--train-sample-bases;
default: as many letters as the validation windows). The sample is only scored (no gradient,
dropout off, its own random numbers), so it does not change the training.
--train-gene-fraction F (learning-curve test, docs/EXPERIMENTS.md): train on a seeded share F
of the train GENES only, with all their windows (gene_share below). Genes that share a window
or letters are drawn together, so a gene that is left out is not seen at all. The shares are
nested: with one seed, the genes of 0.25 are inside 0.5. Letters per epoch, per batch and in
validation stay as they are, so only the data changes.

Scoring (test chromosomes chr1, chr3, chr20, chr21):
  windows  top-k per class: k = true bases of that class in all test windows; the k bases with
           the highest probability (ignored bases left out); top-k = share of them that are true.
           PR-AUC (average precision) per class. One-site windows: is the highest-scoring base
           (of the site's class) the site, exactly / within 2 bases?
  genes    the 15 genes of results/position_scan_summary.md (chr20/21), built from the genome and
           GENCODE, scanned with 600-base windows that overlap by 300; each base is taken from
           the window where it is most central (the middle 300). Scored with
           11_scan_report.unit_table + top_k (k = true sites per gene, 2-base tolerance), next
           to today's sliding classifier from results/position_scan.json.
  example  one test window, as a plot (figures/example_window.png) and as text.

Outputs: results/<run>/ (run = per_position[_smoke] or --run): runs.json, report.md,
figures/loss_curve.png, figures/example_window.png, example_window.txt. The head and the test
probabilities: data/emb/<model>/<data>[_smoke]/<run>/{head.pt,test_probs.npy}.
"""

import argparse
import importlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product

import numpy as np

import run_config                                       # configs/<run>.yaml (--config)
from phase1_common import (EMB_DIR, GENOME_DIR, RESULTS_DIR, ROOT, model_slug, save_loss_curve,
                           write_json_atomic)

gdata = importlib.import_module("16_genome_dataset")    # read_pp, load_chrom, src, CHROMS
sg = importlib.import_module("10_scan_gene")            # gene_frame
rep = importlib.import_module("11_scan_report")         # unit_table, top_k

# --model: Hub repo, pinned revision, most tokens per window (<cls> included), short name.
# NT-v2 (rotary): max_position_embeddings 2050 -> 2,048 tokens. NT 2.5B (learned positions, the
# first one at padding_idx + 1 = 2): 1,002 -> 1,000 tokens, so at most 999 x 6 = 5,994 letters.
MODELS = {
    "50m": ("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
            "81b29e5786726d891dbf929404ef20adca5b36f1", 2048, "NT-v2-50M"),   # every run before E4
    "500m": ("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
             "06615c1660c892fc199840c18123f8385b3542a8", 2048, "NT-v2-500M"),
    "2.5b": ("InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
             "b746b125aacd1b0970c05a32fd71ba726754542e", 1000, "NT-2.5B"),
}
MODEL_KEY = "50m"
MODEL, REVISION, MAX_TOKENS, MODEL_NAME = MODELS[MODEL_KEY]
WINDOW, K, TOKENS = 600, 6, 100                         # the first run's window (and the test windows')


def use_model(key):
    """Switch the module to another DNA model (E4). Paths, checks and the backbone read these."""
    global MODEL_KEY, MODEL, REVISION, MAX_TOKENS, MODEL_NAME
    if key not in MODELS:
        raise SystemExit(f"model {key!r}: one of {', '.join(MODELS)}")
    MODEL_KEY = key
    MODEL, REVISION, MAX_TOKENS, MODEL_NAME = MODELS[key]


def model_key(repo):
    """The --model key of a Hub repo name (as saved in head.pt)."""
    for k, v in MODELS.items():
        if v[0] == repo:
            return k
    raise SystemExit(f"unknown DNA model {repo}")


def use_model_spec(hub, revision, max_tokens, name):
    """Switch to the DNA model a config file names (configs/*.yaml): any NT-style model on the
    Hub, no entry in MODELS needed. A model that is in MODELS keeps its key, so it runs exactly
    as with --model."""
    global MODEL_KEY, MODEL, REVISION, MAX_TOKENS, MODEL_NAME
    MODEL, REVISION, MAX_TOKENS, MODEL_NAME = hub, revision, int(max_tokens), name
    MODEL_KEY = next((k for k, v in MODELS.items() if v[:2] == (hub, revision)), name)


def use_checkpoint_model(ck):
    """Switch to the DNA model a head.pt was trained with (it saves the model's details since
    the config files; older ones only its Hub name, looked up in MODELS; the first run's none:
    NT-v2-50M)."""
    if "max_tokens" in ck:
        use_model_spec(ck["model"], ck["revision"], ck["max_tokens"], ck["model_name"])
    else:
        use_model(model_key(ck.get("model", MODELS["50m"][0])))
IGNORE = -100
CLASS_NAMES = ["none", "acceptor", "donor"]
COL = {"acceptor": 1, "donor": 2}
SPLITS = ("train", "val", "test")
SMOKE_ROWS = {"train": 1024, "val": 256, "test": 512}
SMOKE_EPOCHS, SMOKE_GENES = 2, 2
NORM_WINDOWS = 1024
SCAN_TRACK = "NT-v2-50M · centre ++ previous token · 600-nt windows"   # today's sliding classifier
FLANK = 1000                                            # 10_scan_gene's flank around each gene
DONOR_C, ACC_C, INK, INK2, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"


def rel(p):
    base = ROOT if p.is_relative_to(ROOT) else RESULTS_DIR.parent
    return p.relative_to(base).as_posix()


# ----------------------------------------------------------------------------- tokens
_LUT = {}


def token_ids(seqs, tok, w=WINDOW):
    """input_ids (n, w/6 + 1): <cls> + the w/6 six-letter tokens, by vocabulary lookup (a table
    of all 4,096 six-letter words), checked against the tokenizer itself on the first 256 windows
    (same ids, tokens spell the window). The model's length limit is checked on the windows it
    reads (main), not here: data windows may be longer and are cut into pieces first."""
    if w % K:
        raise SystemExit(f"a window of {w} letters is not a multiple of {K}")
    if id(tok) not in _LUT:
        vocab = tok.get_vocab()
        _LUT[id(tok)] = np.array([vocab["".join(p)] for p in product("ACGT", repeat=K)], np.int64)
    lut, cls = _LUT[id(tok)], tok.cls_token_id
    code = np.full(256, 255, np.uint8)
    code[np.frombuffer(b"ACGT", np.uint8)] = np.arange(4, dtype=np.uint8)
    pw = 4 ** np.arange(K - 1, -1, -1, dtype=np.int64)
    ids = np.empty((len(seqs), w // K + 1), np.int64)
    ids[:, 0] = cls
    for a in range(0, len(seqs), 4096):
        chunk = seqs[a:a + 4096]
        bad = [a + i for i, s in enumerate(chunk) if len(s) != w]
        if bad:
            raise SystemExit(f"window {bad[0]} has {len(seqs[bad[0]])} letters, not {w}")
        x = code[np.frombuffer("".join(chunk).encode("ascii"), np.uint8)]
        if (x == 255).any():
            raise SystemExit(f"windows {a}..{a + len(chunk) - 1} have letters other than A/C/G/T")
        ids[a:a + len(chunk), 1:] = lut[(x.reshape(len(chunk), w // K, K).astype(np.int64) * pw).sum(-1)]
    n = min(256, len(seqs))
    ref = tok(list(seqs[:n]))["input_ids"]
    for i in range(n):
        if list(ref[i]) != ids[i].tolist() or \
                "".join(tok.convert_ids_to_tokens(ids[i, 1:].tolist())) != seqs[i]:
            raise SystemExit(f"window {i}: the tokens do not spell the window 6 letters at a time")
    return ids


def cut_windows(ids, y, w):
    """Cut every data window (ids (n, D/6+1), labels (n, D)) into D // w back-to-back pieces of w
    letters: the pieces' tokens are slices of the window's tokens (w is a multiple of 6), with
    <cls> in front. Letters after the last whole piece are dropped (none when w divides D)."""
    D = y.shape[1]
    if w == D:
        return ids, y
    p, t = D // w, w // K
    out = np.empty((len(ids) * p, t + 1), np.int64)
    out[:, 0] = ids[0, 0]
    out[:, 1:] = ids[:, 1:1 + p * t].reshape(-1, t)
    return out, np.ascontiguousarray(y[:, :p * w]).reshape(-1, w)


def context_windows(d, pad):
    """The 600-letter test windows read inside 600 + 2*pad letters of genome (pad more on each
    side, in the gene's direction; the middle 600 are the original window). Windows that would
    run past a chromosome end or take in a letter other than A/C/G/T are left out.
    Returns (sequences, indices of the windows kept)."""
    by_c, got = defaultdict(list), {}
    for i, c in enumerate(d["chrom"]):
        by_c[c].append(i)
    w = WINDOW + 2 * pad
    for c in sorted(by_c, key=gdata.CHROMS.index):
        seq = gdata.load_chrom(c)
        for i in by_c[c]:
            g0 = d["start"][i] - pad
            if g0 < 1 or g0 + w - 1 > len(seq):
                continue
            s = gdata.pp_window(seq, g0, 1 if d["strand"][i] == "+" else -1, w)
            if set(s) <= set("ACGT"):
                if s[pad:pad + WINDOW] != d["sequence"][i]:
                    raise SystemExit(f"test window {i}: its genome context does not hold it")
                got[i] = s
        del seq
    kept = np.array(sorted(got), np.int64)
    return [got[i] for i in kept], kept


def data_window(path):
    import pyarrow.parquet as pq
    return pq.read_schema(path).field("labels").type.list_size


# ----------------------------------------------------------------------------- model
MLP_HIDDEN = {"mlp": 256, "mlp_big": 2575}   # mlp_big: the E2 size control, as many weights as
#                                              the U-Net (1,367,343 vs 1,367,058), one token at a time
HEADS = {"mlp": "per token: Linear(512,256) -> ReLU -> Dropout(0.2) -> Linear(256,18)",
         "mlp_big": "per token: Linear(512,2575) -> ReLU -> Dropout(0.2) -> Linear(2575,18)",
         "unet": "per token Linear(512,64) -> GELU -> Dropout(0.2); 1-D U-Net over the tokens "
                 "(64/128/256 channels, two halvings, kernel 5, skip connections); per token "
                 "Dropout(0.2) -> Linear(64,18)"}
HEAD_NAMES = {"mlp": "per-token MLP", "mlp_big": "wide per-token MLP", "unet": "1-D U-Net head"}
UNET_CHANNELS = 64


def head_text(kind, dim):
    """HEADS[kind] for a DNA model whose vectors have dim numbers (NT-v2-50M: 512)."""
    return HEADS[kind].replace("512", str(dim))


def build_head(torch, nn, kind="mlp", dim=512, tok=None):
    class PerPositionHead(nn.Module):
        """(batch, T+1, 512) last-layer vectors -> (batch, 6T, 3) scores (T = 100 for 600 letters).
        The same weights for any T: the MLP works on one token at a time."""

        def __init__(self, dim=512, hidden=256):
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("std", torch.ones(dim))
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(hidden, K * 3))

        def forward(self, h):
            h = (h[:, 1:, :] - self.mean) / self.std           # drop <cls>: (B, T, 512)
            out = self.mlp(h)                                   # (B, T, 18)
            b, t = h.shape[:2]
            return out.view(b, t, K, 3).reshape(b, t * K, 3)

    class UNetHead(nn.Module):
        """Experiment E2, SegmentNT-style: (batch, T+1, 512) -> (batch, 6T, 3). Each token is
        projected to C channels, a small 1-D U-Net runs over the tokens (two halvings, skip
        connections, kernel 5), and each token then gives 6 letters x 3 classes, as the MLP did.
        So every letter's score also sees the tokens around it (+-42 tokens, about +-250
        letters; checked by changing one token). 1.37 million weights (the MLP: 136,000)."""

        def __init__(self, dim=512, c=UNET_CHANNELS, k=5, p=0.2):
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("std", torch.ones(dim))

            def block(i, o):
                return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GELU(),
                                     nn.Conv1d(o, o, k, padding=k // 2), nn.GELU())
            self.inp = nn.Sequential(nn.Linear(dim, c), nn.GELU(), nn.Dropout(p))
            self.enc1, self.enc2, self.mid = block(c, c), block(2 * c, 2 * c), block(4 * c, 4 * c)
            self.down1 = nn.Conv1d(c, 2 * c, 2, stride=2)
            self.down2 = nn.Conv1d(2 * c, 4 * c, 2, stride=2)
            self.up2 = nn.ConvTranspose1d(4 * c, 2 * c, 2, stride=2)
            self.up1 = nn.ConvTranspose1d(2 * c, c, 2, stride=2)
            self.dec2, self.dec1 = block(4 * c, 2 * c), block(2 * c, c)
            self.out = nn.Sequential(nn.Dropout(p), nn.Linear(c, K * 3))

        def forward(self, h):
            h = (h[:, 1:, :] - self.mean) / self.std           # drop <cls>: (B, T, 512)
            b, t = h.shape[:2]
            x = self.inp(h).transpose(1, 2)                     # (B, C, T)
            x = torch.nn.functional.pad(x, (0, -(-t // 4) * 4 - t))   # T up to a multiple of 4
            e1 = self.enc1(x)
            e2 = self.enc2(self.down1(e1))
            m = self.mid(self.down2(e2))
            d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
            out = self.out(d1[:, :, :t].transpose(1, 2))        # (B, T, 18)
            return out.reshape(b, t, K, 3).reshape(b, t * K, 3)

    class UNetLettersHead(UNetHead):
        """Improvement I5: the U-Net head, plus a part that works letter by letter. The U-Net's
        output for each token (C channels) is copied to its 6 letters and joined with the letter
        itself (one-hot A/C/G/T) and its place in the token (one-hot 0-5); a small convolution
        over the letters (kernel 9) turns that into 3 scores that are added to the U-Net's
        scores. Its last layer starts at 0, so before training the head equals the U-Net head.
        Needs the token ids (the letters): forward(h, ids)."""
        letters = True

        def __init__(self, dim, lut, c=UNET_CHANNELS, hidden=32, k=9):
            super().__init__(dim)
            self.register_buffer("lut", lut, persistent=False)            # (vocab, 6, 4)
            self.register_buffer("pos", torch.eye(K), persistent=False)    # place in the token
            self.letter = nn.Sequential(nn.Conv1d(c + 4 + K, hidden, k, padding=k // 2), nn.GELU(),
                                        nn.Conv1d(hidden, 3, 1))
            nn.init.zeros_(self.letter[2].weight)
            nn.init.zeros_(self.letter[2].bias)

        def forward(self, h, ids):
            h = (h[:, 1:, :] - self.mean) / self.std           # drop <cls>: (B, T, dim)
            b, t = h.shape[:2]
            x = self.inp(h).transpose(1, 2)                     # (B, C, T)
            x = torch.nn.functional.pad(x, (0, -(-t // 4) * 4 - t))
            e1 = self.enc1(x)
            e2 = self.enc2(self.down1(e1))
            m = self.mid(self.down2(e2))
            d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))[:, :, :t]      # (B, C, T)
            out = self.out(d1.transpose(1, 2)).reshape(b, t, K, 3).reshape(b, t * K, 3)
            feat = d1.repeat_interleave(K, dim=2)               # (B, C, 6T): each token's 6 letters
            let = self.lut[ids[:, 1:].to(h.device)].reshape(b, t * K, 4).transpose(1, 2)   # (B, 4, 6T)
            pos = self.pos.repeat(1, t).unsqueeze(0).expand(b, -1, -1)                       # (B, 6, 6T)
            return out + self.letter(torch.cat([feat, let, pos], 1)).transpose(1, 2)
    if kind not in HEADS:
        raise SystemExit(f"head {kind!r}: one of {', '.join(HEADS)}")
    if kind == "unet_letters":
        if tok is None:
            raise SystemExit("head unet_letters needs the tokenizer (the letters of every token)")
        return UNetLettersHead(dim, letter_table(torch, tok))
    return UNetHead(dim) if kind == "unet" else PerPositionHead(dim, MLP_HIDDEN[kind])


HEADS["unet_letters"] = HEADS["unet"] + "; plus, per letter: the U-Net's token output, the letter " \
    "(one-hot) and its place in the token -> Conv1d(kernel 9, 32) -> GELU -> Conv1d(3), added (I5)"
HEAD_NAMES["unet_letters"] = "U-Net head + letter part"


def letter_table(torch, tok):
    """(vocabulary, 6, 4): the one-hot letters of every 6-letter token (zeros for the others)."""
    vocab = tok.get_vocab()
    lut = torch.zeros(max(vocab.values()) + 1, K, 4)
    for word in product("ACGT", repeat=K):
        for j, ch in enumerate(word):
            lut[vocab["".join(word)], j, "ACGT".index(ch)] = 1.0
    return lut


def run_head(head, h, ids):
    """The head's scores; the letter head (I5) also gets the token ids."""
    return head(h, ids) if getattr(head, "letters", False) else head(h)


LORA_TARGETS = ("query", "key", "value", "dense")      # every Linear layer of the encoder


def add_lora(torch, model, rank, alpha):
    """LoRA (Hu et al. 2021) on every Linear layer of NT-v2's encoder: y = W x + (alpha/rank) B A x,
    W frozen, A (rank x in) random, B (out x rank) zeros, so the model starts exactly as before.
    Returns the number of layers changed."""
    nn = torch.nn

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.scale = base, alpha / rank
            self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (x @ self.lora_a.t()) @ self.lora_b.t() * self.scale
    n = 0
    for mod in list(getattr(model, "esm", model).encoder.modules()):
        for name, child in list(mod.named_children()):
            if name in LORA_TARGETS and isinstance(child, nn.Linear):
                setattr(mod, name, LoRALinear(child))
                n += 1
    return n


class Backbone:
    """The DNA model (MODEL): input_ids -> last-layer vectors (B, T+1, dim); NT-v2-50M: dim 512.
    finetune="none" (every run up to E2): frozen, under no_grad, weights never change. E3: "full"
    (every weight trains) or "lora" (only LoRA adapters train). bf16: the backbone runs under
    bfloat16 autocast."""

    def __init__(self, torch, device, finetune="none", lora_rank=8, lora_alpha=16, bf16=False):
        from try_dna_models import get_hidden, load_model
        self.torch, self.device, self.get_hidden = torch, device, get_hidden
        self.finetune, self.bf16 = finetune, bf16
        self.model, _ = load_model(MODEL, revision=REVISION)
        # NT-v2 loads as EsmForMaskedLM (encoder in .esm); NT 2.5B as a plain EsmModel
        self.enc = getattr(self.model, "esm", self.model)
        self.dim = int(self.model.config.hidden_size)
        self.first_call = MODEL_KEY == "50m" and finetune == "none"
        for p in self.model.parameters():
            p.requires_grad_(finetune == "full")
        self.lora_layers = add_lora(torch, self.model, lora_rank, lora_alpha) \
            if finetune == "lora" else 0
        self.model.to(device).eval()

    def params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def train(self, on):
        self.model.train(on)

    def __call__(self, ids, grad=False):
        t = self.torch
        x = ids.to(self.device, non_blocking=True)
        with t.autocast(device_type=x.device.type, dtype=t.bfloat16, enabled=self.bf16):
            if self.first_call:                            # exactly the first run's call
                h = self.get_hidden(self.model, {"input_ids": x, "attention_mask": t.ones_like(x)}, t)
            else:                                           # the encoder alone, gradients if asked
                with t.set_grad_enabled(grad and self.finetune != "none"):
                    h = self.enc(input_ids=x, attention_mask=t.ones_like(x)).last_hidden_state
        return h.float()

    def state(self):
        """What a checkpoint keeps of the backbone: nothing (frozen), the LoRA weights, or all."""
        if self.finetune == "none":
            return None
        sd = self.model.state_dict()
        return {k: v for k, v in sd.items() if "lora_" in k} if self.finetune == "lora" else sd

    def load_state(self, sd):
        if sd is not None:
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            if unexpected or (self.finetune == "full" and missing):
                raise SystemExit(f"backbone weights do not fit: {unexpected[:3]} {missing[:3]}")


def make_losses(torch, nn, w, dev, gamma=0.0):
    """(mean loss, summed loss) over the labelled letters, class weights w. gamma 0: exactly
    nn.CrossEntropyLoss (every run before I6); gamma > 0: focal loss (Lin et al. 2017),
    -w_y (1 - p_y)^gamma log p_y, the mean weighted as CrossEntropyLoss does (I6)."""
    wt = torch.tensor(w, device=dev)
    if not gamma:
        return (nn.CrossEntropyLoss(weight=wt, ignore_index=IGNORE),
                nn.CrossEntropyLoss(weight=wt, ignore_index=IGNORE, reduction="sum"))

    def focal(logits, y, mean):
        m = y != IGNORE
        yy = y[m]
        logp = torch.log_softmax(logits[m].float(), -1).gather(1, yy[:, None])[:, 0]
        wy = wt[yy]
        loss = -(wy * (1 - logp.exp()) ** gamma * logp)
        return loss.sum() / wy.sum() if mean else loss.sum()
    return (lambda lg, y: focal(lg, y, True)), (lambda lg, y: focal(lg, y, False))


def lr_scheduler(torch, opt, schedule, warmup, total):
    """None (constant learning rates, every run before I4), or a LambdaLR: a linear warm-up over
    warmup steps, then (cosine) a half cosine from the full rate to 0 at step total (I4)."""
    if schedule == "constant" and not warmup:
        return None

    def factor(step):
        f = min(1.0, (step + 1) / warmup) if warmup else 1.0
        if schedule == "cosine":
            f *= 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
        return f
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def predict(head, bb, ids, torch, batch=None, keep=None):
    """Softmax probabilities (n, W, 3), float16; keep=(a, b): only letters a..b-1 of each window.
    batch: windows per forward pass (default: 256 windows of 600 letters' worth)."""
    head.eval()
    w = (ids.shape[1] - 1) * K
    batch = batch or max(1, 256 * WINDOW // w)
    a0, a1 = keep or (0, w)
    out = np.empty((len(ids), a1 - a0, 3), np.float16)
    with torch.no_grad():
        for a in range(0, len(ids), batch):
            x = ids[a:a + batch]
            p = torch.softmax(run_head(head, bb(x), x)[:, a0:a1], -1)
            out[a:a + len(p)] = p.cpu().numpy().astype(np.float16)
    return out


def loss_sums(P, y, w, gamma=0.0):
    """Weighted cross-entropy as nn.CrossEntropyLoss(weight=w, ignore_index=-100) computes it:
    sum(w_y * -log p_y) / sum(w_y), from probabilities (for the validation loss). gamma > 0
    (focal loss, I6): sum(w_y * (1 - p_y)^gamma * -log p_y) / sum(w_y), the training loss."""
    m = y != IGNORE
    yy = y[m].astype(np.int64)
    p = P[m][np.arange(len(yy)), yy].astype(np.float64)
    ww = np.asarray(w, np.float64)[yy]
    if gamma:
        ww = ww * (1 - p) ** gamma
        return float((ww * -np.log(np.clip(p, 1e-12, None))).sum() / np.asarray(w, np.float64)[yy].sum())
    return float((ww * -np.log(np.clip(p, 1e-12, None))).sum() / ww.sum())


# ----------------------------------------------------------------------------- scoring
def topk_windows(P, y, cls):
    m = y != IGNORE
    s = P[..., COL[cls]][m].astype(np.float32)
    t = y[m] == COL[cls]
    k = int(t.sum())
    if k == 0:
        return {"k": 0, "hits": 0, "top_k": None}
    idx = np.argpartition(-s, k - 1)[:k]
    hits = int(t[idx].sum())
    return {"k": k, "hits": hits, "top_k": round(hits / k, 4)}


def pr_auc(P, y, cls):
    from sklearn.metrics import average_precision_score
    m = y != IGNORE
    t = y[m] == COL[cls]
    return round(float(average_precision_score(t, P[..., COL[cls]][m].astype(np.float32))), 4) \
        if t.any() else None


def one_site(P, y):
    """Windows with exactly one labelled site: is the top base (of that site's class) the site?"""
    sites = (y == 1) | (y == 2)
    w = np.flatnonzero(sites.sum(1) == 1)
    res = {c: {"windows": 0, "exact": 0, "within_2": 0} for c in COL}
    for i in w:
        b = int(np.flatnonzero(sites[i])[0])
        c = "donor" if y[i, b] == 2 else "acceptor"
        s = P[i, :, COL[c]].astype(np.float32)
        s[y[i] == IGNORE] = -np.inf
        top = int(np.argmax(s))
        r = res[c]
        r["windows"] += 1
        r["exact"] += top == b
        r["within_2"] += abs(top - b) <= 2
    tot = {k: sum(r[k] for r in res.values()) for k in ("windows", "exact", "within_2")}
    out = {"both": tot, **res}
    for r in out.values():
        r["exact_share"] = round(r["exact"] / r["windows"], 4) if r["windows"] else None
        r["within_2_share"] = round(r["within_2"] / r["windows"], 4) if r["windows"] else None
    return out


def argmax_check(P, y):
    """Confusion of the plain argmax over the non-ignored bases: does it ever say 'site'?"""
    m = y != IGNORE
    pred = P[m].argmax(-1)
    t = y[m].astype(np.int64)
    cm = np.bincount(t * 3 + pred, minlength=9).reshape(3, 3)
    rec = {CLASS_NAMES[c]: round(float(cm[c, c] / max(cm[c].sum(), 1)), 4) for c in (1, 2)}
    return {"matrix_rows_true_cols_pred": cm.tolist(), "names": CLASS_NAMES,
            "site_recall_at_argmax": rec, "bases_called_site": int(cm[:, 1:].sum()),
            "none_everywhere": bool(max(rec.values()) < 0.05)}


def score_windows(P, y):
    return {"top_k": {c: topk_windows(P, y, c) for c in COL},
            "pr_auc": {c: pr_auc(P, y, c) for c in COL},
            "one_site_windows": one_site(P, y), "argmax": argmax_check(P, y)}


# ----------------------------------------------------------------------------- whole genes
def gene_records(ps_genes):
    """The 15 scan genes as 10_scan_gene.get_gene records, built from the GRCh38 FASTA and the
    GENCODE GTF of 16_genome_dataset (no Ensembl calls). Canonical transcript = the one in
    results/position_scan.json."""
    import gzip
    import re

    want = {g["gene_id"]: sym for sym, g in ps_genes.items()}
    rx = {k: re.compile(k + r' "([^"]+)"') for k in ("gene_id", "transcript_id")}
    gene, tx = {}, {}
    with gzip.open(gdata.src("gencode"), "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if p[2] not in ("gene", "exon"):
                continue
            gid = rx["gene_id"].search(p[8]).group(1).split(".")[0]
            if gid not in want:
                continue
            if p[2] == "gene":
                gene[gid] = {"chrom": p[0], "start": int(p[3]), "end": int(p[4]),
                             "strand": 1 if p[6] == "+" else -1}
            else:
                t = rx["transcript_id"].search(p[8]).group(1).split(".")[0]
                tx.setdefault(gid, {}).setdefault(t, []).append([int(p[3]), int(p[4])])
    recs, seqs = {}, {}
    for gid, sym in want.items():
        g, canon = gene[gid], ps_genes[sym]["transcript_id"]
        if g["chrom"] not in seqs:
            seqs[g["chrom"]] = gdata.load_chrom(g["chrom"])
        ts = [{"id": t, "is_canonical": t == canon, "exons": sorted(ex)}
              for t, ex in sorted(tx[gid].items())]
        cex = [t for t in ts if t["is_canonical"]][0]["exons"]
        lo, hi = g["start"] - FLANK, g["end"] + FLANK
        recs[sym] = {"symbol": sym, "gene_id": gid, "chrom": g["chrom"], "start": g["start"],
                     "end": g["end"], "strand": g["strand"], "transcript_id": canon,
                     "exons": cex, "transcript_start": cex[0][0], "transcript_end": cex[-1][1],
                     "transcripts": ts, "region_start": lo, "region_end": hi,
                     "seq_plus": seqs[g["chrom"]][lo - 1:hi]}
    return recs


def scan_gene(seq, head, bb, tok, torch, w=WINDOW):
    """Scores (L, 3) along a gene: w-base windows starting every w/2 bases (the last one
    ending at the gene's end); every base takes the window where it is nearest the middle."""
    L = len(seq)
    if L < w:
        raise SystemExit(f"a sequence of {L:,} bases is shorter than the {w:,}-base window")
    starts = list(range(0, L - w + 1, w // 2))
    if starts[-1] != L - w:
        starts.append(L - w)
    wins = [seq[s:s + w] for s in starts]
    bad = [i for i, x in enumerate(wins) if not set(x) <= set("ACGT")]
    if bad:
        raise SystemExit(f"windows {bad} have letters other than A/C/G/T")
    P = predict(head, bb, torch.from_numpy(token_ids(wins, tok, w)), torch).astype(np.float32)
    centres = np.array(starts) + w // 2
    b = np.arange(L)
    j = np.clip(np.searchsorted(centres, b), 1, len(centres) - 1)
    j = np.where(np.abs(b - centres[j - 1]) <= np.abs(centres[j] - b), j - 1, j)
    return P[j, b - np.array(starts)[j]], len(starts)


def score_genes(head, bb, tok, torch, n_genes=None, w=WINDOW):
    ps = json.loads((ROOT / "results" / "position_scan.json").read_text())["genes"]
    syms = list(ps)[:n_genes] if n_genes else list(ps)
    recs = gene_records({s: ps[s] for s in syms})
    rows, totals = [], {c: {"k": 0, "new": 0, "sliding": 0} for c in COL}
    passes = {"new": 0, "sliding": 0}
    for sym in syms:
        fr = sg.gene_frame(recs[sym])
        b0, b1 = fr["transcript_span"]
        check = {"donors": len(fr["donors"]) == ps[sym]["donors"],
                 "acceptors": len(fr["acceptors"]) == ps[sym]["acceptors"],
                 "scored_span": b1 - b0 == ps[sym]["length"]}
        if not all(check.values()):
            raise SystemExit(f"{sym}: the gene built from GENCODE differs from the scan's {check}")
        sc, n_win = scan_gene(fr["seq"], head, bb, tok, torch, w)
        units = np.arange(len(sc))
        row = {"gene": sym, "chrom": f"chr{ps[sym]['chrom']}", "strand": ps[sym]["strand"],
               "scored_bases": b1 - b0, "windows": n_win}
        tr = ps[sym]["tracks"][SCAN_TRACK]
        passes["new"] += n_win
        passes["sliding"] += tr["scan"]["forward_passes"]
        for c in COL:
            sites = fr[f"{c}s"]
            s_u, lo, hi = rep.unit_table(sc[:, COL[c]], units, b0, b1)
            hits = rep.top_k(s_u, lo, hi, sites, len(sites))[0]
            old = tr["classes"][c]["top_k"]
            row[c] = {"k": len(sites), "new": int(hits), "sliding": old["hits"]}
            totals[c]["k"] += len(sites)
            totals[c]["new"] += int(hits)
            totals[c]["sliding"] += old["hits"]
        rows.append(row)
        print(f"  {sym:<8} donors {row['donor']['new']}/{row['donor']['k']} (sliding "
              f"{row['donor']['sliding']}), acceptors {row['acceptor']['new']}/"
              f"{row['acceptor']['k']} (sliding {row['acceptor']['sliding']}), {n_win} windows",
              flush=True)
    for c in COL:
        t = totals[c]
        t["new_top_k"] = round(t["new"] / t["k"], 4)
        t["sliding_top_k"] = round(t["sliding"] / t["k"], 4)
    return {"genes": rows, "totals": totals, "forward_passes": passes,
            "tolerance_bases": rep.TOL, "sliding_track": SCAN_TRACK}


# ----------------------------------------------------------------------------- example
def pick_example(y):
    """The first test window with one donor, one acceptor and no ignored base; else the first
    one-site window with no ignored base."""
    nd, na, ni = (y == 2).sum(1), (y == 1).sum(1), (y == IGNORE).sum(1)
    for cond in ((nd == 1) & (na == 1) & (ni == 0), ((nd + na) == 1) & (ni == 0)):
        w = np.flatnonzero(cond)
        if len(w):
            return int(w[0])
    return 0


def example_window(i, seq, name, y, P, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites = [(int(b), CLASS_NAMES[y[b]]) for b in np.flatnonzero((y == 1) | (y == 2))]
    x = np.arange(WINDOW)
    fig, ax = plt.subplots(figsize=(10.4, 3.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(x, P[:, 2], color=DONOR_C, lw=1.4, label="P(donor)")
    ax.plot(x, P[:, 1], color=ACC_C, lw=1.4, label="P(acceptor)")
    for b, c in sites:
        col = DONOR_C if c == "donor" else ACC_C
        ax.axvline(b, color=col, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.annotate(f"true {c}\nbase {b}", (b, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points", va="top", fontsize=8.5, color=col)
    ign = np.flatnonzero(y == IGNORE)
    if len(ign):
        ax.plot(ign, np.full(len(ign), -0.03), "|", color=INK2, ms=6, label="ignored base")
    ax.set_xlim(0, WINDOW - 1)
    ax.set_ylim(-0.06, 1.05)
    ax.set_xlabel("Base in the window (gene direction)")
    ax.set_ylabel("Probability")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=3, fontsize=9)
    ax.set_title(f"One test window ({name}): the model's 600 donor and acceptor probabilities",
                 loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=22)
    fig.tight_layout()
    png = out / "figures" / "example_window.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    lines = [f"Test window {i}: {name}, read in the gene's direction.",
             "X = these 600 letters. Y = 600 labels (0 none, 1 acceptor, 2 donor, -100 ignore).",
             "Marks under the letters: D = true donor, A = true acceptor, x = ignored.", ""]
    for a in range(0, WINDOW, 100):
        mark = "".join("D" if y[b] == 2 else "A" if y[b] == 1 else "x" if y[b] == IGNORE else " "
                       for b in range(a, a + 100))
        lines += [f"{a:>3}  {seq[a:a + 100]}", f"     {mark.rstrip()}"]
    lines += ["", "True sites: " + (", ".join(f"{c} at base {b}" for b, c in sites) or "none")]
    for c in COL:
        top = np.argsort(-P[:, COL[c]].astype(np.float32))[:3]
        lines.append(f"Highest P({c}): " + ", ".join(f"base {b} = {P[b, COL[c]]:.3f}" for b in top))
    (out / "example_window.txt").write_text("\n".join(lines) + "\n")
    return {"index": i, "name": name, "sites": [{"base": b, "class": c} for b, c in sites],
            "prob_at_sites": [{"base": b, "class": c, "p": round(float(P[b, COL[c]]), 4)}
                              for b, c in sites],
            "figure": rel(png), "text": rel(out / "example_window.txt")}


# ----------------------------------------------------------------------------- a share of the genes
def gene_groups(d, w):
    """Groups of data windows that are kept or left out together. Two windows are in one group
    if they hold the same gene (an id in the column transcript_id; a window can hold several)
    or share letters (same chromosome and strand, overlapping: the windows of two close genes
    can overlap, docs/DATASET.md). So a group is one gene with all its windows, plus every gene
    it shares a window or letters with. d: the windows' columns (16_genome_dataset.read_pp);
    w: their length. Returns (the group of every window, (n,) int; the genes of every group,
    a list of sets)."""
    n = len(d["chrom"])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}                                         # a gene's first window
    for i, ids in enumerate(d["transcript_id"]):
        for t in ids.split(","):
            if t:
                parent[find(first.setdefault(t, i))] = find(i)
    chrom, strand = np.array(d["chrom"]), np.array(d["strand"])
    start = np.array(d["start"], np.int64)
    order = np.lexsort((start, strand, chrom)).tolist()      # neighbours on one strand
    for a, b in zip(order[:-1], order[1:]):
        if chrom[a] == chrom[b] and strand[a] == strand[b] and start[b] < start[a] + w:
            parent[find(a)] = find(b)
    group = np.unique([find(i) for i in range(n)], return_inverse=True)[1]
    genes = [set() for _ in range(int(group.max()) + 1)]
    for g, ids in zip(group.tolist(), d["transcript_id"]):
        genes[g].update(t for t in ids.split(",") if t)
    return group, genes


def gene_share(d, w, fraction, seed):
    """The windows of a seeded share of the genes (--train-gene-fraction): whole genes with all
    their windows. The groups of gene_groups are put in one seeded order (it depends only on
    the seed and the genes); a share takes groups from its beginning until it has
    round(fraction x genes) genes. So a smaller share is inside a larger one, no gene is cut,
    and no letter of a kept window is in a window that is left out. Returns (the indices of
    the kept windows, sorted; the numbers of the share)."""
    group, genes = gene_groups(d, w)
    n_genes = len(set().union(*genes))
    target = max(1, round(fraction * n_genes))
    names = sorted(range(len(genes)), key=lambda g: (min(genes[g]) if genes[g] else "", g))
    chosen, got = [], 0
    for j in np.random.default_rng([seed, 11]).permutation(len(names)).tolist():
        chosen.append(names[j])
        got += len(genes[names[j]])
        if got >= target:
            break
    keep = np.flatnonzero(np.isin(group, chosen))
    return keep, {"unit": "genes", "fraction": fraction, "seed": seed, "genes_all": n_genes,
                  "genes": got, "groups_all": len(genes), "groups": len(chosen),
                  "largest_group_genes": max(len(g) for g in genes),
                  "data_windows_all": len(group), "data_windows": int(len(keep))}


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    """Step 21's settings: from the command line (argv; None = sys.argv), and from the config
    file if --config is given. Also switches the module to the run's DNA model."""
    ap = argparse.ArgumentParser(description="Per-position ('where') model, version 1.")
    ap.add_argument("--data", default="per_position_80_20",
                    help="folder in data/genome/ with train.parquet and val.parquet")
    ap.add_argument("--test-data", default="per_position_80_20",
                    help="folder in data/genome/ whose test.parquet (600-letter windows) is scored")
    ap.add_argument("--window", type=int, help="letters per window the model reads (default: the "
                    "data's); smaller: every data window is cut into back-to-back pieces")
    ap.add_argument("--run", help="results folder name (default per_position; _smoke added in smoke)")
    ap.add_argument("--smoke", action="store_true", help="a few windows, 2 epochs, 2 genes")
    ap.add_argument("--class-weight", default="1,1,1", help="none,acceptor,donor loss weights")
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min-delta", type=float, default=1e-4,
                    help="fall in validation loss that counts as better (first run: 1e-4)")
    ap.add_argument("--epoch-bases", type=int,
                    help="training letters per epoch (default: one pass over the train windows)")
    ap.add_argument("--batch-bases", type=int, default=128 * WINDOW,
                    help="letters per training batch (default 76,800 = 128 windows of 600)")
    ap.add_argument("--val-bases", type=int, help="validation letters (default: all val windows; "
                    "less: a seeded subset of whole data windows)")
    ap.add_argument("--train-gene-fraction", type=float, default=1.0,
                    help="train on this share of the train genes only, with all their windows "
                         "(0 < F <= 1; default 1 = all genes, as every run before 23 Dec 2026). "
                         "A seeded draw of whole genes; the draws are nested (0.25 is inside "
                         "0.5). Validation and scoring do not change")
    ap.add_argument("--train-sample-bases", type=int,
                    help="letters of a fixed, seeded sample of training windows that is scored "
                         "after every epoch, like the validation windows: train loss and train "
                         "top-k per epoch (default: as many letters as the validation windows; "
                         "0 = off, as every run before 22 Dec 2026)")
    ap.add_argument("--head", default="mlp", choices=sorted(HEADS),
                    help="mlp: per-token MLP (first run); unet: 1-D U-Net over the tokens (E2); "
                         "mlp_big: per-token MLP with the U-Net's number of weights (E2 control)")
    ap.add_argument("--finetune", default="none", choices=["none", "lora", "full"],
                    help="E3: none = frozen backbone (every run before E3); lora; full")
    ap.add_argument("--lr-backbone", type=float,
                    help="learning rate of the backbone's trained weights (default: full 2e-5, "
                         "as finetune_ntv2; lora 2e-4)")
    ap.add_argument("--wd-backbone", type=float, default=0.01, help="their weight decay (AdamW)")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16)
    ap.add_argument("--clip", type=float, default=1.0,
                    help="when fine-tuning: clip the gradient norm to this (0 = off)")
    ap.add_argument("--init-head", metavar="DATA/RUN",
                    help="start from the head (and its standardisation) of data/emb/<model>/DATA/RUN/"
                         "head.pt instead of a new one; with --max-epochs 0 it is only scored")
    ap.add_argument("--amp", default="fp32", choices=["fp32", "bf16"],
                    help="backbone precision: fp32 (every run before E3) or bfloat16 autocast")
    ap.add_argument("--model", default="50m", choices=list(MODELS),
                    help="DNA model (E4): 50m = NT-v2-50M (every run before E4), 500m, 2.5b")
    ap.add_argument("--micro-batch", type=int,
                    help="windows per forward/backward pass; the gradients of a batch's passes "
                         "add up to the whole batch's before each step (default: the whole batch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-only", action="store_true", help="score the saved head again")
    ap.add_argument("--no-test", action="store_true",
                    help="do not score the test windows and the 15 test genes (improvements round: "
                         "variants are chosen on the validation genes, step 22 --split val; the test "
                         "genes are scored only for the final pick, later with --score-only)")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"],
                    help="cosine: the learning rates fall along a half cosine to 0 over max-epochs (I4)")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="the learning rates rise linearly from 0 over these many steps (I4)")
    ap.add_argument("--clip-frozen", action="store_true",
                    help="clip the gradient norm (--clip) also when the DNA model is frozen (I4)")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="focal loss with this gamma instead of cross-entropy (I6; 0 = cross-entropy)")
    ap.add_argument("--deterministic", action="store_true",
                    help="the same numbers on every repeat of a run (slower): PyTorch's "
                         "deterministic algorithms, e.g. for the convolutions' gradients")
    ap.add_argument("--config", metavar="YAML",
                    help="configs/<run>.yaml: the run's model, data, window, head, fine-tuning and "
                         "training settings (scripts/run_config.py); arguments given here override "
                         "it, except --model")
    argv = sys.argv[1:] if argv is None else argv
    cfg_path = ap.parse_known_args(argv)[0].config
    if cfg_path:
        if any(a == "--model" or a.startswith("--model=") for a in argv):
            raise SystemExit("--config names the DNA model; leave out --model")
        cfg_model, cfg_args = run_config.load(cfg_path)
        ap.set_defaults(**cfg_args)
    args = ap.parse_args(argv)
    if cfg_path:
        use_model_spec(**cfg_model)
    else:
        use_model(args.model)
    return args


def main():
    args = parse_args()
    if args.deterministic:                       # read when CUDA's matrix library starts
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch
    from torch import nn
    from transformers import AutoTokenizer

    if args.deterministic:   # GPU training repeats bit for bit (default: gradients are summed
        torch.backends.cudnn.deterministic = True      # in a different order on each run)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    w = [float(v) for v in args.class_weight.split(",")]
    if not 0 < args.train_gene_fraction <= 1:
        raise SystemExit(f"--train-gene-fraction {args.train_gene_fraction}: needs a number above 0, "
                         "at most 1")
    run = (args.run or "per_position") + ("_smoke" if args.smoke else "")
    out = RESULTS_DIR / run
    folder = GENOME_DIR / args.data
    D = data_window(folder / "train.parquet")
    W = args.window or D
    if W % K or W < WINDOW or W > D or W // K + 1 > MAX_TOKENS:
        raise SystemExit(f"--window {W}: needs a multiple of {K}, from {WINDOW} to the data's {D} "
                         f"and at most {(MAX_TOKENS - 1) * K:,} for {MODEL_NAME}")
    T = W // K
    pad = (W - WINDOW) // 2                      # context added on each side of a test window
    store = EMB_DIR / model_slug(MODEL) / (args.data + ("_smoke" if args.smoke else "")) / run
    store.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"run {run}: DNA model {MODEL_NAME}, data {rel(folder)} ({D:,}-letter windows), model "
          f"window {W:,} letters ({T} tokens), class weights {w}, device {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
          + ("  [SMOKE: not a result]" if args.smoke else ""), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)

    data, ids, y = {}, {}, {}
    n_train_all, share = None, None
    for sp in ("train", "val"):
        n = max(8, SMOKE_ROWS[sp] * WINDOW // D) if args.smoke else None
        d, yy = gdata.read_pp(folder / f"{sp}.parquet", n)
        if yy.shape[1] != D:
            raise SystemExit(f"{sp}.parquet has {yy.shape[1]}-letter windows, train.parquet {D}")
        if sp == "train":
            n_train_all = len(yy)
            if args.train_gene_fraction < 1:      # learning-curve test: a share of the genes
                keep, share = gene_share(d, D, args.train_gene_fraction, args.seed)
                d = {k: [v[i] for i in keep] for k, v in d.items()}
                yy = yy[keep]
                print(f"train gene fraction {args.train_gene_fraction}: {share['genes']:,} of "
                      f"{share['genes_all']:,} genes, with all their windows: {len(keep):,} of "
                      f"{n_train_all:,} data windows (seed {args.seed})", flush=True)
        if sp == "val" and args.val_bases and len(yy) * D > args.val_bases:
            keep = np.sort(np.random.default_rng([args.seed, 7]).choice(
                len(yy), max(1, round(args.val_bases / D)), replace=False))
            d = {k: [v[i] for i in keep] for k, v in d.items()}
            yy = yy[keep]
        ii, y[sp] = cut_windows(token_ids(d.pop("sequence"), tok, D), yy, W)
        ids[sp], data[sp] = torch.from_numpy(ii), d
        del ii, yy
        print(f"{sp:<6} {len(d['chrom']):>8,} data windows -> {len(y[sp]):,} windows: X "
              f"{tuple(ids[sp].shape)} token ids, Y {y[sp].shape} labels", flush=True)
    td, ty = gdata.read_pp(GENOME_DIR / args.test_data / "test.parquet",
                           SMOKE_ROWS["test"] if args.smoke else None)
    if ty.shape[1] != WINDOW:
        raise SystemExit(f"--test-data must hold {WINDOW}-letter windows")
    n_test_all = len(ty)
    if pad:
        print(f"reading every test window inside {W:,} letters of genome ...", flush=True)
        tseq, kept = context_windows(td, pad)
    else:
        tseq, kept = td["sequence"], np.arange(len(ty))
    ids["test"] = torch.from_numpy(token_ids(tseq, tok, W))
    del tseq
    data["test"] = {k: [v[i] for i in kept] for k, v in td.items()}
    y["test"] = ty[kept]
    print(f"test   {len(kept):,} of {n_test_all:,} test windows of {rel(GENOME_DIR / args.test_data)}"
          f": X {tuple(ids['test'].shape)} token ids, scored on letters {pad}..{pad + WINDOW - 1}",
          flush=True)
    counts = {sp: {"windows": int(len(y[sp])),
                   "chromosomes": sorted(set(data[sp]["chrom"]), key=gdata.CHROMS.index),
                   **{nm: int((y[sp] == c).sum()) for c, nm in enumerate(CLASS_NAMES)},
                   "ignore": int((y[sp] == IGNORE).sum())} for sp in SPLITS}

    torch.manual_seed(args.seed)
    ft = args.finetune != "none"
    lr_bb = args.lr_backbone or {"none": 0.0, "lora": 2e-4, "full": 2e-5}[args.finetune]
    bb = Backbone(torch, dev, args.finetune, args.lora_rank, args.lora_alpha, args.amp == "bf16")
    head = build_head(torch, nn, args.head, bb.dim, tok).to(dev)
    n_params = sum(p.numel() for p in head.parameters())
    n_bb_train = sum(p.numel() for p in bb.params())
    if ft:
        print(f"fine-tuning: {args.finetune}, {n_bb_train:,} backbone weights train"
              + (f" (LoRA rank {args.lora_rank}, alpha {args.lora_alpha} on {bb.lora_layers} "
                 f"Linear layers)" if args.finetune == "lora" else "")
              + f", learning rate {lr_bb}, weight decay {args.wd_backbone}, clip {args.clip}, "
              f"backbone {args.amp}", flush=True)
        with torch.no_grad():                    # the fine-tuning path reads the same vectors
            x = ids["train"][:2]
            h0 = bb.get_hidden(bb.model, {"input_ids": x.to(dev),
                                          "attention_mask": torch.ones_like(x).to(dev)}, torch)
            print(f"  check: encoder output vs the frozen path, max difference "
                  f"{float((bb(x).float() - h0.float()).abs().max()):.2e}", flush=True)
    head_path = store / "head.pt"

    def save_ck(ep):
        torch.save({"state_dict": head.state_dict(), "model": MODEL, "revision": REVISION,
                    "data": args.data, "class_weight": w, "epoch": ep, "window": W,
                    "data_window": D, "head": args.head, "finetune": args.finetune,
                    "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha}, "amp": args.amp,
                    "backbone": bb.state(), "init_head": args.init_head,
                    "model_key": MODEL_KEY, "micro_batch": mb, "max_tokens": MAX_TOKENS,
                    "model_name": MODEL_NAME, "config": args.config}, head_path)
    hist, best, train_secs = [], None, None
    loss_fn, loss_sum = make_losses(torch, nn, w, dev, args.focal_gamma)
    n_train = len(y["train"])
    per_epoch = n_train if args.epoch_bases is None else max(1, round(args.epoch_bases / W))
    if args.smoke:
        per_epoch = min(per_epoch, n_train)
    bsz = max(1, round(args.batch_bases / W))
    mb = min(args.micro_batch or bsz, bsz)       # windows per forward/backward pass
    w_t = torch.tensor(w)
    n_norm = min(max(1, round(NORM_WINDOWS * TOKENS / T)), n_train)   # 102,400 tokens
    nb_fwd = max(1, 256 * WINDOW // W)
    # A fixed sample of training windows, scored after every epoch exactly as the validation
    # windows are (same letters by default), so train and validation top-k can be compared. It
    # takes no part in training: its own random numbers, no gradient, dropout off.
    ts_bases = y["val"].size if args.train_sample_bases is None else args.train_sample_bases
    n_ts = min(n_train, max(1, round(ts_bases / W))) if ts_bases > 0 else 0
    if n_ts:
        ts = np.sort(np.random.default_rng([args.seed, 9]).choice(n_train, n_ts, replace=False))
        ids_ts, y_ts = ids["train"][torch.from_numpy(ts)], y["train"][ts]
    print(f"training: {per_epoch:,} windows ({per_epoch * W:,} letters) per epoch, batches of "
          f"{bsz} windows ({bsz * W:,} letters)"
          + (f" in passes of {mb} (gradients added up)" if mb < bsz else "")
          + f", validation {len(y['val']):,} windows ({y['val'].size:,} letters), min delta "
          f"{args.min_delta}"
          + (f", train sample {n_ts:,} windows ({n_ts * W:,} letters) scored after every epoch"
             if n_ts else ", no train sample"), flush=True)
    if args.score_only:
        ck = torch.load(head_path, map_location=dev)
        if ck.get("window", WINDOW) != W or ck.get("head", "mlp") != args.head \
                or ck.get("finetune", "none") != args.finetune:
            raise SystemExit(f"{rel(head_path)} was trained with another window, head or fine-tuning")
        head.load_state_dict(ck["state_dict"])
        bb.load_state(ck.get("backbone"))
        hist, best = ck["history"], ck["best"]
        print(f"loaded {rel(head_path)} (epoch {best['epoch']})")
    else:
        if args.init_head:
            # start from a trained head: its weights and its standardisation (mean/SD)
            p0 = EMB_DIR / model_slug(MODEL) / args.init_head / "head.pt"
            ck0 = torch.load(p0, map_location=dev)
            if ck0.get("window", WINDOW) != W or ck0.get("head", "mlp") != args.head \
                    or ck0.get("finetune", "none") != "none":
                raise SystemExit(f"{rel(p0)}: another window or head, or not a frozen-backbone run")
            head.load_state_dict(ck0["state_dict"])
            print(f"head from {rel(p0)} (epoch {ck0['epoch']} of that run)", flush=True)
        else:
            # standardisation: mean and SD per dimension over the tokens of 1,024 training windows
            # of 600 letters (102,400 tokens; for longer windows the same number of tokens)
            rng = np.random.default_rng([args.seed, 5])
            pick = np.sort(rng.choice(n_train, n_norm, replace=False))
            hs = torch.cat([bb(ids["train"][pick[a:a + nb_fwd]])[:, 1:, :].reshape(-1, bb.dim).cpu()
                            for a in range(0, len(pick), nb_fwd)])
            head.mean.copy_(hs.mean(0).to(dev))
            head.std.copy_(hs.std(0).clamp_min(1e-6).to(dev))
            del hs
        if ft:      # AdamW as finetune_ntv2: the head as before (lr 1e-3, no decay), the backbone slower
            opt = torch.optim.AdamW([
                {"params": list(head.parameters()), "lr": 1e-3, "weight_decay": 0.0},
                {"params": bb.params(), "lr": lr_bb, "weight_decay": args.wd_backbone}])
            clip_params = list(head.parameters()) + bb.params()
        else:
            opt = torch.optim.Adam(head.parameters(), lr=1e-3)
            clip_params = list(head.parameters())
        gen = torch.Generator().manual_seed(args.seed)
        yt = torch.from_numpy(y["train"])
        max_ep = SMOKE_EPOCHS if args.smoke and args.max_epochs else args.max_epochs
        sched = lr_scheduler(torch, opt, args.lr_schedule, args.warmup_steps,
                             max(1, max_ep * -(-per_epoch // bsz)))
        best = {"val_loss": float("inf"), "epoch": 0}
        since, t_start = 0, time.time()
        if max_ep == 0:                     # --max-epochs 0: score the starting head as it is
            Pv = predict(head, bb, ids["val"], torch)
            vt = {c: topk_windows(Pv, y["val"], c)["top_k"] for c in COL}
            best = {"val_loss": loss_sums(Pv, y["val"], w, args.focal_gamma), "epoch": 0, "val_top_k": vt}
            save_ck(0)
            print(f"  not trained: val loss {best['val_loss']:.5f}  val top-k {vt}", flush=True)
        order, pos = None, n_train          # windows are drawn from a shuffled pass, pass after pass
        for ep in range(1, max_ep + 1):
            head.train()
            bb.train(ft)
            t0 = time.time()
            parts, need = [], per_epoch
            while need:
                if pos == n_train:
                    order, pos = torch.randperm(n_train, generator=gen), 0
                k = min(need, n_train - pos)
                parts.append(order[pos:pos + k])
                pos, need = pos + k, need - k
            perm = torch.cat(parts)
            tot, nb = 0.0, 0
            for a in range(0, len(perm), bsz):
                b = perm[a:a + bsz]
                opt.zero_grad()
                if mb >= len(b):                        # one pass (every run before E4)
                    logits = run_head(head, bb(ids["train"][b], grad=ft), ids["train"][b])
                    yb = yt[b].to(dev, non_blocking=True).long()
                    loss = loss_fn(logits.reshape(-1, 3), yb.reshape(-1))
                    loss.backward()
                    batch_loss = float(loss.detach())
                    cnt = int((yb != IGNORE).sum())
                else:   # passes of mb windows: summed loss / the batch's total weight = the same mean
                    ya = yt[b].long()
                    lab = ya[ya != IGNORE]
                    den = max(float(w_t[lab].sum()), 1e-12)
                    batch_loss = 0.0
                    for c in range(0, len(b), mb):
                        bc = b[c:c + mb]
                        logits = run_head(head, bb(ids["train"][bc], grad=ft), ids["train"][bc])
                        yb = yt[bc].to(dev, non_blocking=True).long()
                        loss = loss_sum(logits.reshape(-1, 3), yb.reshape(-1)) / den
                        loss.backward()
                        batch_loss += float(loss.detach())
                    cnt = int(len(lab))
                if (ft or args.clip_frozen) and args.clip:
                    torch.nn.utils.clip_grad_norm_(clip_params, args.clip)
                opt.step()
                if sched is not None:
                    sched.step()
                tot += batch_loss * cnt
                nb += cnt
            if not math.isfinite(tot):
                raise SystemExit(f"epoch {ep}: the training loss is not a number")
            bb.train(False)
            Pv = predict(head, bb, ids["val"], torch)
            vl = loss_sums(Pv, y["val"], w, args.focal_gamma)
            vt = {c: topk_windows(Pv, y["val"], c)["top_k"] for c in COL}
            h = {"epoch": ep, "train_loss": round(tot / nb, 7), "val_loss": round(vl, 7),
                 "val_top_k_donor": vt["donor"], "val_top_k_acceptor": vt["acceptor"]}
            if n_ts:                    # the fixed train sample, scored as the validation windows
                Pt = predict(head, bb, ids_ts, torch)
                tt = {c: topk_windows(Pt, y_ts, c)["top_k"] for c in COL}
                h.update(train_sample_loss=round(loss_sums(Pt, y_ts, w, args.focal_gamma), 7),
                         train_sample_top_k_donor=tt["donor"],
                         train_sample_top_k_acceptor=tt["acceptor"])
                del Pt
            h["seconds"] = round(time.time() - t0, 1)
            hist.append(h)
            if vl < best["val_loss"] - args.min_delta:
                best = {"val_loss": vl, "epoch": ep, "val_top_k": vt}
                save_ck(ep)
                since = 0
            else:
                since += 1
            mem = (f", peak GPU memory {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB"
                   if dev.type == "cuda" else "")
            print(f"  epoch {ep:3d}  train loss {h['train_loss']:.7f}  val loss {vl:.7f}  val "
                  f"top-k donor {vt['donor']}  acceptor {vt['acceptor']}"
                  + (f"  train-sample loss {h['train_sample_loss']:.7f}  top-k donor "
                     f"{tt['donor']}  acceptor {tt['acceptor']}" if n_ts else "")
                  + f"  ({h['seconds']:.0f}s{mem})", flush=True)
            if since >= args.patience:
                print(f"  early stop at epoch {ep}; restoring epoch {best['epoch']}")
                break
        train_secs = round(time.time() - t_start, 1)
        ck = torch.load(head_path, map_location=dev)
        head.load_state_dict(ck["state_dict"])
        bb.load_state(ck.get("backbone"))
        ck.update(history=hist, best=best)
        torch.save(ck, head_path)
    bb.train(False)
    fig = out / "figures" / "loss_curve.png"
    if hist:
        save_loss_curve(hist, fig, f"Per-position model ({MODEL_NAME} "
                        + {"none": "frozen", "lora": "LoRA", "full": "fine-tuned"}[args.finetune]
                        + " + " + HEAD_NAMES[args.head] + ")"
                        + (" (SMOKE)" if args.smoke else ""),
                        f"{W:,}-letter windows · {per_epoch:,} train windows per epoch · validation "
                        f"= chr2, {len(y['val']):,} windows · cross-entropy per base, class weights {w}",
                        best_epoch=best["epoch"])

    if args.no_test:   # improvements round: chosen on the validation genes; test only for the final pick
        win = same = per_chrom = genes = ex = None
        print("--no-test: the test windows and test genes are not scored (validation genes: step 22 "
              "--split val)", flush=True)
    else:
        win, same, per_chrom, genes, ex = score_test(args, head, bb, tok, torch, ids, y, data, kept,
                                                     n_test_all, counts, pad, out, store, W)
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "smoke": args.smoke, "run": run, "config": args.config, "data": args.data,
           "test_data": args.test_data, "model": MODEL, "revision": REVISION,
           "backbone": "frozen (no_grad in every step, weights unchanged)" if not ft else
                       (f"fine-tuned: {args.finetune}"
                        + (f" (LoRA rank {args.lora_rank}, alpha {args.lora_alpha}, on "
                           f"{bb.lora_layers} Linear layers)" if args.finetune == "lora" else "")
                        + f", {n_bb_train:,} weights train, AdamW lr {lr_bb}, weight decay "
                          f"{args.wd_backbone}, gradient norm clipped to {args.clip}"),
           "finetune": args.finetune, "backbone_trained_weights": n_bb_train,
           "lr_backbone": lr_bb if ft else None, "amp": args.amp, "init_head": args.init_head,
           "patience": args.patience,
           "head_kind": args.head, "head": f"{head_text(args.head, bb.dim)}; "
                   f"reshape ({T},18) -> ({W},3); standardised input (mean/SD over the tokens of "
                   f"{n_norm:,} train windows)",
           "head_parameters": int(n_params), "class_weight": w,
           "window": W, "data_window": D, "pieces_per_data_window": D // W,
           "windows_per_epoch": per_epoch, "letters_per_epoch": per_epoch * W,
           "batch_windows": bsz, "letters_per_batch": bsz * W, "min_delta": args.min_delta,
           "micro_batch_windows": mb, "dna_model": MODEL_NAME,
           "val_bases_wanted": args.val_bases, "train_sample_windows": int(n_ts),
           "train_gene_fraction": args.train_gene_fraction, "train_gene_share": share,
           "train_data_windows_all": int(n_train_all),
           "max_epochs": args.max_epochs,
           "recipe": f"Adam lr 1e-3, batch {bsz} windows of {W:,} letters, cross-entropy per base "
                     f"(ignore -100), {per_epoch:,} windows per epoch, early stopping on val loss "
                     f"(patience {args.patience}, min delta {args.min_delta}, at most "
                     f"{SMOKE_EPOCHS if args.smoke else args.max_epochs} epochs), best weights kept",
           "shapes": {"X": f"({W},) letters -> input_ids ({T + 1},)",
                      "backbone_out": f"({T + 1}, {bb.dim})", "head_out": f"({W}, 3)", "Y": f"({W},)"},
           "test_context": {"letters_each_side": pad, "windows": n_test_all, "kept": int(len(kept)),
                            "left_out": int(n_test_all - len(kept)),
                            "run_600_same_windows": same},
           "counts": counts, "seed": args.seed, "deterministic": args.deterministic,
           "no_test": args.no_test, "lr_schedule": args.lr_schedule, "warmup_steps": args.warmup_steps,
           "clip_frozen": args.clip_frozen, "focal_gamma": args.focal_gamma,
           "train_seconds": train_secs,
           "best_epoch": best["epoch"], "epochs_run": len(hist), "best_val_loss": best["val_loss"],
           "best_val_top_k": best.get("val_top_k"), "history": hist,
           "test_windows": win, "test_top_k_per_chromosome": per_chrom, "genes": genes,
           "example": ex, "loss_curve": rel(fig), "head_file": rel(head_path)}
    write_json_atomic(out / "runs.json", res)
    write_report(out, res)
    print(f"wrote {rel(out)}/")
    return 0


def score_test(args, head, bb, tok, torch, ids, y, data, kept, n_test_all, counts, pad, out, store, W):
    """The test windows (top-k, PR-AUC, ...), the 15 test genes and the example window."""
    print("scoring the test windows ...", flush=True)
    P = predict(head, bb, ids["test"], torch, keep=(pad, pad + WINDOW))
    np.save(store / "test_probs.npy", P)
    win = score_windows(P, y["test"])
    print(f"  top-k donor {win['top_k']['donor']['top_k']}, acceptor "
          f"{win['top_k']['acceptor']['top_k']}; PR-AUC {win['pr_auc']}; argmax site recall "
          f"{win['argmax']['site_recall_at_argmax']}", flush=True)
    # the 600-letter run on exactly the same test windows, if some could not be read in context
    same, base_probs = None, EMB_DIR / model_slug(MODELS["50m"][0]) / "per_position_80_20" / "per_position" \
        / "test_probs.npy"
    if len(kept) < n_test_all and not args.smoke and args.test_data == "per_position_80_20" \
            and base_probs.exists():
        Pb = np.load(base_probs, mmap_mode="r")
        if len(Pb) == n_test_all:
            sb = score_windows(np.asarray(Pb[kept]), y["test"])
            same = {"top_k": {c: sb["top_k"][c]["top_k"] for c in COL}, "pr_auc": sb["pr_auc"]}
            print(f"  600-letter run on the same {len(kept):,} windows: {same}", flush=True)
    per_chrom = {}
    for c in counts["test"]["chromosomes"]:
        m = np.array(data["test"]["chrom"]) == c
        per_chrom[c] = {"windows": int(m.sum()), **{k: topk_windows(P[m], y["test"][m], k)["top_k"]
                                                     for k in COL}}
    print("scanning the whole genes ...", flush=True)
    genes = score_genes(head, bb, tok, torch, SMOKE_GENES if args.smoke else None, W)
    ex_i = pick_example(y["test"])
    ex = example_window(ex_i, data["test"]["sequence"][ex_i], data["test"]["name"][ex_i],
                        y["test"][ex_i], P[ex_i].astype(np.float32), out)
    ex["context_letters_each_side"] = pad

    return win, same, per_chrom, genes, ex


def write_report(out, r):
    tw, g = r["test_windows"], r["genes"]
    if tw is None:                               # --no-test
        md = [f"# Per-position model, run `{r['run']}`" + (" (SMOKE: not a result)" if r["smoke"] else ""),
              "", f"_Made by `scripts/21_per_position.py` on {r['generated_utc'][:16]} UTC; every "
              "number is in `runs.json`._", "",
              f"{r.get('dna_model', 'NT-v2-50M')} {r['backbone']}; head: {r['head']} "
              f"({r['head_parameters']:,} weights). Recipe: {r['recipe']}.", "",
              f"Kept epoch {r['best_epoch']} of {r['epochs_run']} (validation loss "
              f"{r['best_val_loss']:.5f}, validation top-k {r['best_val_top_k']}); training took "
              f"{r['train_seconds']} s.", "",
              "Test windows and test genes not scored (`--no-test`): this run is judged on the "
              "validation genes (`results/<run>_valgenes/`, step 22 `--split val`).", "",
              "![Loss curve](figures/loss_curve.png)", ""]
        (out / "report.md").write_text("\n".join(md))
        return
    c = r["counts"]
    md = [f"# Per-position model, run `{r['run']}`" + (" (SMOKE: not a result)" if r["smoke"] else ""),
          "", f"_Made by `scripts/21_per_position.py` on {r['generated_utc'][:16]} UTC; every number "
          "is in `runs.json`. The plain-words summary is `summary.md`._", "",
          f"{r.get('dna_model', 'NT-v2-50M')} {r['backbone']}; head: {r['head']} "
          f"({r['head_parameters']:,} weights). "
          f"Recipe: {r['recipe']}. Class weights (none, acceptor, donor): {r['class_weight']}.", "",
          f"Window: {r.get('window', WINDOW):,} letters. Train and validation data: `{r['data']}`"
          + (f" ({r['data_window']:,}-letter windows, each cut into {r['pieces_per_data_window']} "
             f"pieces)" if r.get("pieces_per_data_window", 1) > 1 else "")
          + f"; test windows: `{r.get('test_data', r['data'])}`.", "",
          "| split | chromosomes | windows | donor bases | acceptor bases | ignored bases |",
          "|---|---|---:|---:|---:|---:|"]
    for sp in SPLITS:
        md.append(f"| {sp} | {', '.join(c[sp]['chromosomes'])} | {c[sp]['windows']:,} | "
                  f"{c[sp]['donor']:,} | {c[sp]['acceptor']:,} | {c[sp]['ignore']:,} |")
    md += ["", f"Kept epoch {r['best_epoch']} of {r['epochs_run']} (validation loss "
           f"{r['best_val_loss']:.5f}); training took {r['train_seconds']} s.", "",
           "## Test windows", ""]
    tc = r.get("test_context")
    if tc and tc["letters_each_side"]:
        md += [f"Each 600-letter test window was read inside {r['window']:,} letters of genome "
               f"({tc['letters_each_side']:,} more on each side) and scored on its middle 600 "
               f"letters. {tc['kept']:,} of {tc['windows']:,} windows kept ({tc['left_out']:,} "
               "would run past a chromosome end or take in a letter other than A/C/G/T)."
               + (f" The 600-letter run on the same windows: top-k donor "
                  f"{tc['run_600_same_windows']['top_k']['donor']}, acceptor "
                  f"{tc['run_600_same_windows']['top_k']['acceptor']}; PR-AUC "
                  f"{tc['run_600_same_windows']['pr_auc']}." if tc["run_600_same_windows"] else ""),
               ""]
    md += ["| class | k (true bases) | top-k | PR-AUC | one-site windows | top base = site | within 2 bases |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for cl in ("donor", "acceptor"):
        t, o = tw["top_k"][cl], tw["one_site_windows"][cl]
        md.append(f"| {cl} | {t['k']:,} | {t['top_k']} | {tw['pr_auc'][cl]} | {o['windows']:,} | "
                  f"{o['exact_share']} | {o['within_2_share']} |")
    a = tw["argmax"]
    md += ["", f"Plain argmax over non-ignored test bases: site recall {a['site_recall_at_argmax']}; "
           f"{a['bases_called_site']:,} bases called a site; predicts none everywhere: "
           f"{'YES' if a['none_everywhere'] else 'no'}.", "",
           "Top-k per test chromosome: " + ", ".join(
               f"{ch} donor {v['donor']}, acceptor {v['acceptor']} (n={v['windows']:,})"
               for ch, v in r["test_top_k_per_chromosome"].items()) + ".", "",
           "## Whole genes, against today's sliding classifier", "",
           f"Same genes and scoring as `results/position_scan_summary.md` (top-k, {g['tolerance_bases']}-base "
           f"tolerance). Sliding = `{g['sliding_track']}`.", "",
           "| gene | chrom | strand | donors k | new | sliding | acceptors k | new | sliding | windows |",
           "|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in g["genes"]:
        md.append(f"| {row['gene']} | {row['chrom']} | {row['strand']} | {row['donor']['k']} | "
                  f"{row['donor']['new']} | {row['donor']['sliding']} | {row['acceptor']['k']} | "
                  f"{row['acceptor']['new']} | {row['acceptor']['sliding']} | {row['windows']} |")
    t = g["totals"]
    md += [f"| **all** | | | {t['donor']['k']} | **{t['donor']['new']}** | {t['donor']['sliding']} | "
           f"{t['acceptor']['k']} | **{t['acceptor']['new']}** | {t['acceptor']['sliding']} | "
           f"{g['forward_passes']['new']} |", "",
           f"Top-k: donors {t['donor']['new_top_k']} (sliding {t['donor']['sliding_top_k']}), "
           f"acceptors {t['acceptor']['new_top_k']} (sliding {t['acceptor']['sliding_top_k']}). "
           f"Forward passes of the big model: {g['forward_passes']['new']:,} (sliding "
           f"{g['forward_passes']['sliding']:,}).", "",
           "## Figures", "", "![Loss curve](figures/loss_curve.png)", "",
           "![One test window](figures/example_window.png)", "",
           f"The example's 600 letters and labels: `example_window.txt`.", ""]
    (out / "report.md").write_text("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
