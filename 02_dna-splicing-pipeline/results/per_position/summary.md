# Per-position ("where") model, version 1: summary

## What to show on Monday

1. New model: one pass over 600 letters gives a donor / acceptor / none score for **every** letter.
2. DNA model NT-v2-50M is frozen; only a small head learns (136,000 weights). Trained on the cluster (L40S, 1 h 42 min).
3. On 15 whole test genes it finds **76 of 127 donors (0.60)** and **66 of 127 acceptors (0.52)**.
4. Today's sliding classifier on the same genes: 50 donors (0.39) and 24 acceptors (0.19).
5. It is better on 11 of 15 genes for donors (worse on 1) and on 13 of 15 for acceptors (worse on 0), with 753 DNA-model passes instead of 177,928.
6. The example figure: the true sites get the top scores, but a wrong AG next to the acceptor also scores high.

Numbers: `report.md` and `runs.json` in this folder. Figures: `figures/`.

## What was done

- **Data** (`scripts/16_genome_dataset.py --per-position`, report `results/genome_dataset_per_position_80_20.md`):
  410,473 windows of 600 letters. 89% are built around a MANE splice site placed at a random
  spot; the other 11% hold no site. Every MANE site inside a window is labelled.
  Sites of other transcripts are marked "ignore" (−100) and do not count.
  Train: 19 chromosomes. Validation: chr2. Test: chr1, chr3, chr20, chr21.
- **Model** (`scripts/21_per_position.py`): frozen NT-v2-50M → the same small MLP on each of
  the 100 tokens → 6 letters × 3 classes per token → output 600 × 3.
  Shapes, step by step: `docs/INPUT_OUTPUT.md`, section 4.
- **Training:** Adam, learning rate 0.001, batch 128, cross-entropy at every letter.
  Early stopping on validation loss kept **epoch 10** of 30 (`figures/loss_curve.png`).
- **Class weights:** not needed. The model does not say "none" everywhere: plain argmax
  already finds 58% of test donors and 43% of test acceptors (`runs.json`, `argmax`).

## Results

**Test windows** (81,345 windows on chr1, 3, 20, 21; `report.md`):

| | top-k | PR-AUC | one-site windows: top letter is the site | within 2 letters |
|---|---:|---:|---:|---:|
| donor | 0.70 | 0.76 | 0.79 | 0.79 |
| acceptor | 0.60 | 0.64 | 0.66 | 0.66 |

- Top-k: take the k letters with the highest score (k = number of true sites); the share that are true sites.
- "Exact" and "within 2" are the same number: when the model finds the site, it finds the exact letter.
- The four test chromosomes give almost the same top-k (donors 0.69–0.70, acceptors 0.59–0.60).

**Whole genes** (the 15 genes of `results/position_scan_summary.md`, same top-k scoring with
2-letter tolerance; windows every 300 letters, each letter scored by the window it is most central in):

| | new model | sliding classifier |
|---|---:|---:|
| donors (127) | **76 (0.60)** | 50 (0.39) |
| acceptors (127) | **66 (0.52)** | 24 (0.19) |
| DNA-model passes | 753 | 177,928 |

Per gene (`report.md`):
- Donors: better on 11 genes, equal on 3, worse on 1 (ZNF512B: 6 vs 8).
- Acceptors: better on 13, equal on 2, worse on none.

## Why it is better (likely)

The sliding classifier learned from class-balanced windows (one third sites), so it was never
taught how rare sites are along a gene (about 1 in 700 letters). The new model learns from all
600 letters of each window, where sites are rare, as in a real gene.

## Limits

- **15 genes is a small set.** The per-gene counts above are the honest view. No confidence interval yet.
- **Not the same training chromosomes.** The sliding classifier trained on chr1–19, X, Y. The new model
  trained on chr4–19, 22, X, Y (chr1, 3 are test, chr2 is validation). The 15 genes are on chr20 and
  chr21, which were held out by both.
- **Gene scores are lower than window scores** (0.60 vs 0.70 for donors). A whole gene has long
  introns full of GT and AG look-alikes. The windows always contain a site.
- **Wrong AGs.** In the example window (`figures/example_window.png`, chr1, − strand), the true
  acceptor gets P = 0.74 but an AG 23 letters before it gets 0.76. The true donor is the top
  donor letter, but with a low P = 0.07.
- **Early stopping is strict.** It needs a gain of 0.0001 in validation loss, about 2% of the loss.
  So it kept epoch 10, although later epochs were a little better on validation top-k (best
  0.714 / 0.609 at epoch 23, against 0.708 / 0.604 at epoch 10). The difference is small.

## Next, if the advisor agrees

- Version 2 of the plan (a 1-D convolution over the 600 scores, so letters see their neighbours
  across token edges) only if version 1 is weak at token edges. Not checked yet.
- More genes, or a gene-bootstrap interval, to make the comparison firmer.
