# Per-position ("where") model, version 1: summary

## What to show on Monday

1. New model: one pass over 600 letters gives a donor / acceptor / none score for **every** letter. DNA model (NT-v2-50M) frozen; only a small head learns.
2. On **all 3,546 MANE genes** of the 4 test chromosomes: donors top-k **0.51** (95%: 0.50–0.52), acceptors **0.42** (0.41–0.43).
3. On the 15 earlier genes: donors 0.60, acceptors 0.52, against 0.39 and 0.19 for today's sliding classifier (better on 11 and 13 of the 15 genes).
4. Long genes are harder: donors 0.68 under 4 kb, 0.42 at 100 kb and over. Genes of 4–25 kb, like the 15, give 0.59 / 0.50: the 15 were not a lucky pick.
5. The main mistake (77–80% of wrong picks): a GT or AG deep inside an intron gets a higher score than a real site.
6. Fake GT/AG close to a real site: only 3–4% of mistakes. Real sites with a very low score (below 0.01): only 5–6%.

Numbers: `report.md` and `runs.json` (step 21, this folder) and
`results/per_position_genes/report.md` and `genes.json` (step 22). Figures: `figures/`.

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
- **All test genes** (`scripts/22_per_position_genes.py`, job 72489, 11 min on L40S): the same
  kept model, not retrained, run over every MANE Select gene with an intron on chr1, chr3,
  chr20, chr21. Same scan (600-letter windows every 300 letters, keep the middle 300) and the
  same top-k (k = true sites per gene, 2-letter tolerance). 3,546 genes, 753,935 windows;
  7 genes skipped because their sequence has an N.

## Results

**Test windows** (81,345 windows on chr1, 3, 20, 21; `report.md`):

| | top-k | PR-AUC | one-site windows: top letter is the site | within 2 letters |
|---|---:|---:|---:|---:|
| donor | 0.70 | 0.76 | 0.79 | 0.79 |
| acceptor | 0.60 | 0.64 | 0.66 | 0.66 |

- Top-k: take the k letters with the highest score (k = number of true sites); the share that are true sites.
- "Exact" and "within 2" are the same number: when the model finds the site, it finds the exact letter.

**All MANE genes of the test chromosomes** (`results/per_position_genes/report.md`; 95% interval
from 2,000 bootstrap samples of genes):

| genes | number | donors top-k | 95% interval | acceptors top-k | 95% interval |
|---|---:|---:|---|---:|---|
| all 4 test chromosomes | 3,546 | **0.51** (18,352 / 36,103) | 0.50–0.52 | **0.42** (15,193 / 36,103) | 0.41–0.43 |
| chr20 + chr21 only | 660 | 0.51 (3,178 / 6,190) | 0.50–0.53 | 0.41 (2,551 / 6,190) | 0.40–0.43 |
| chr1 | 1,891 | 0.52 | 0.51–0.53 | 0.43 | 0.42–0.44 |
| chr3 | 995 | 0.48 | 0.47–0.50 | 0.40 | 0.39–0.42 |

By gene length (same file):

| length of the transcript | genes | donors top-k | acceptors top-k |
|---|---:|---:|---:|
| under 4 kb | 271 | 0.68 | 0.56 |
| 4–25 kb (as the 15 genes) | 1,436 | 0.59 | 0.50 |
| 25–100 kb | 1,302 | 0.52 | 0.43 |
| 100 kb and over | 537 | 0.42 | 0.34 |

Longer genes have longer introns, so more GT and AG look-alikes compete with the real sites.

**The 15 earlier genes, against today's sliding classifier** (`report.md`, same scoring):

| | new model | sliding classifier |
|---|---:|---:|
| donors (127) | **76 (0.60)** | 50 (0.39) |
| acceptors (127) | **66 (0.52)** | 24 (0.19) |
| DNA-model passes | 753 | 177,928 |

- Donors: better on 11 genes, equal on 3, worse on 1 (ZNF512B: 6 vs 8).
- Acceptors: better on 13, equal on 2, worse on none.
- The sliding classifier was only run on these 15 genes, so the all-gene numbers have no sliding number next to them.

## Most common mistakes (all 3,546 genes; `results/per_position_genes/report.md`)

Every top-k miss is one wrong pick plus one real site left out.

**What the wrong picks are:**

| | donors | acceptors |
|---|---:|---:|
| wrong picks | 17,751 | 20,910 |
| GT / AG **far** (over 50 letters) from a real site, **in an intron** | 13,718 (77%) | 16,664 (80%) |
| GT / AG far from a real site, in an exon | 1,521 (9%) | 1,865 (9%) |
| a real splice site of **another transcript** (GENCODE) | 1,787 (10%) | 1,455 (7%) |
| GT / AG **close** (within 50 letters) to a real site | 557 (3%) | 820 (4%) |
| a true site of the other type, or no GT / AG at all | 168 (1%) | 106 (1%) |

**The real sites that were left out, by the model's score there:**

| | donors | acceptors |
|---|---:|---:|
| very low, below 0.01 | 932 (5%) | 1,244 (6%) |
| low, 0.01–0.1 | 3,346 (19%) | 5,007 (24%) |
| 0.1 or more (seen, but beaten by a fake) | 13,473 (76%) | 14,659 (70%) |
| no GT / AG at the site (for example a GC donor) | 295 | 47 |

In simple words: the model usually does see the real site. It loses because, in a long gene,
a few of the thousands of intron GT / AG letters score even higher. Fakes right next to a real
site, and real sites the model misses completely, are both rare. About 1 wrong pick in 10 is a
real site of another transcript, so it may not be a real mistake.

## Why it beats the sliding classifier (likely)

The sliding classifier learned from class-balanced windows (one third sites), so it was never
taught how rare sites are along a gene (about 1 in 700 letters). The new model learns from all
600 letters of each window, where sites are rare, as in a real gene.

## Limits

- **The sliding comparison is still 15 genes.** The new model is now measured on 3,546 genes,
  but the old one only on the 15.
- **Where the windows fall matters a little.** Step 22 starts the window grid 1,000 letters
  before the transcript; step 21 started it 1,000 letters before the gene. On the same 15 genes
  this alone gives 75 donors / 71 acceptors instead of 76 / 66, and single genes move by up to 3.
- **Not the same training chromosomes.** The sliding classifier trained on chr1–19, X, Y. The new model
  trained on chr4–19, 22, X, Y. The chr20 + chr21 genes were held out by both; chr1 and chr3
  genes only by the new model.
- **Early stopping is strict.** It needs a gain of 0.0001 in validation loss, about 2% of the loss.
  So it kept epoch 10, although later epochs were a little better on validation top-k (best
  0.714 / 0.609 at epoch 23, against 0.708 / 0.604 at epoch 10). The difference is small.
- **The example window** (`figures/example_window.png`, chr1, − strand): the true acceptor gets
  P = 0.74 but an AG 23 letters before it gets 0.76; the true donor is the top donor letter,
  but with a low P = 0.07.

## Next, if the advisor agrees

- The main problem is intron GT / AG letters far from any site. Version 2 of the plan (a 1-D
  convolution over the 600 scores) only helps letters near token edges, so it is not aimed at
  this. What would help with intron look-alikes is a question for the advisor.
