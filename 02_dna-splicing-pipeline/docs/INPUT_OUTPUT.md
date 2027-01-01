# What goes in, what comes out

Plain-words map of the code: sections 1–4 for NT-v2-50M, section 4b for the large model with all weights fine-tuned
(NT-v2-500M, run `e4_500m_full6000`, the best run of the ladder on 6 Dec; the final model since 9 Dec is the same model trained with LoRA, see the note in section 4b). Every step gives `file:line` (paths are inside
`02_dna-splicing-pipeline/`). Notebook steps give the cell number and the line inside the cell,
counting cells from 0, the way VS Code and Jupyter show them.

To see every step on real data, run:

```bash
python scripts/inspect_shapes.py                    # the window classifier (section 1)
hpc/submit.sh hpc/inspect_shapes.sbatch --per-position    # the run of section 4b, on the cluster
```

## 1. The window classifier

**The question it answers:** "Is base 300 of this 600-letter piece of DNA a splice site, and
which kind?"

**Y (the answer)** is one number per window:

| Y | name | meaning |
|---|---|---|
| 0 | none | base 300 is not a splice site |
| 1 | acceptor | base 300 is the first base of an exon (the intron before it ends in AG) |
| 2 | donor | base 300 is the last base of an exon (the intron after it starts with GT) |

The mapping is in `data/label_info.json`, which `01_get_data.py` works out from the GT/AG
motifs. `16_genome_dataset.py` stops if it changes (`scripts/16_genome_dataset.py:350`).

### Step by step

| # | what happens | shape | where |
|---|---|---|---|
| 1 | **Raw input.** One window = a 600-letter string of A/C/G/T, cut from the genome so the base we ask about sits at index 300. The window is always the + strand of the genome, so on − strand genes the motifs show up reverse-complemented (a donor shows AC at 298–299 instead of GT at 301–302). | `str`, length 600 | cut by `scripts/13_hard_negatives.py:190` (`window`), called at `scripts/16_genome_dataset.py:397`; read back by `scripts/phase1_common.py:64` (`load_genome_split`) |
| 2 | **Tokens.** NT-v2 cuts the string into 6-letter pieces from the start (bases 0–5, 6–11, …), giving 100 tokens, and puts a `<cls>` token in front. | `input_ids` (batch, 101) | `scripts/10_scan_gene.py:493` |
| 3 | **Frozen model.** NT-v2-50M reads all 101 tokens and gives one vector of 512 numbers per token (its last layer). It runs under `torch.no_grad()`, so it never learns. | (batch, 101, 512) | `scripts/try_dna_models.py:101` (`get_hidden`, model call at line 110), called at `scripts/10_scan_gene.py:496` |
| 4 | **Keep two tokens.** C = the token that contains base 300 (input index 51, bases 300–305). P = the token just before it (input index 50, bases 294–299). The other 99 vectors are dropped. | C (batch, 512), P (batch, 512) | `scripts/10_scan_gene.py:510` (finds C), lines 515–516 (keeps C and P); saved as float16 (n, 2, 512) at `scripts/10_scan_gene.py:552` |
| 5 | **Feature vector X** = C and P glued end to end (`center_plus_prev_concat`), rounded to float16 and back. | (batch, 1024) | `scripts/phase1_common.py:174` (`pair_features`, the glue at line 185); used at `scripts/18_learning_curve.py:150` |
| 6 | **Standardise.** Each of the 1,024 columns: subtract its mean, divide by its spread, both measured on the training rows only. | (batch, 1024) | `scripts/18_learning_curve.py:171` (`standardise`) |
| 7 | **MLP head** (the only part that trains): Linear 1024→256, ReLU, Dropout 0.2, Linear 256→3. Its 3 outputs are scores for none / acceptor / donor; softmax turns them into 3 probabilities that sum to 1. | (batch, 256) then (batch, 3) | `scripts/03_train_head.py:112`; training loop `scripts/03_train_head.py:94` (`train_mlp`): cross-entropy loss (line 114), Adam lr 0.001 (line 113), batch 128, stop when the validation loss has not improved for 20 epochs (line 141). Each run also saves its loss curve (`results/<run>/figures/loss_curve*.png`) |
| 8 | **Prediction** = the class with the highest score, compared with Y: accuracy, macro-F1, confusion matrix. | (batch,) of 0/1/2 | `scripts/18_learning_curve.py:362–364`; scoring `scripts/03_train_head.py:57` (`evaluate`) |

Steps 2–4 run once per window and are cached (`data/emb/…/genome/*.features.npy`). The head
then trains on the cached vectors in seconds to minutes, so trying a new head never needs the
big model again.

`scripts/20_split_head.py` runs the same steps on the ~80/20 chromosome split, on the cluster
GPU: steps 2–4 through the same `window_features`, the head through the same `train_mlp`, with
the whole validation chromosome (chr2) as its validation set.

### The first training window and the first test window

From `python scripts/inspect_shapes.py` (genome dataset, `data/genome/splice_sites_genome/`,
head `head_n529152_s0.pt` from `18_learning_curve.py`). The centre base is in `[brackets]`.

**Train, row 0**: `chr11:45927206-45927806`, Y = 0 (**none**). It has GT at 301–302, so it
looks like a donor, but it is not a real site: it is one of the GT "decoys" put in on purpose.

```
        0  AAGTCACTTGAGGAGGTGGCAGCAGCAGCTAACTGGGGAGGTTTGCCAGGCCTCCCTGAG
       60  CTCCTGTGCAAGAGGGGCAGAGCTGTGCTGACCTCCCTCTCCCCATAGGCTGCAGATGTT
      120  GGAAGCCCTGTGCAGGCACTGGCCTGGCCCCATGAGCCTGGCCTTGTACCTGACAGACGC
      180  AGAAGCTCAGCAGTTCCTGCATTTCGTCGAGGCCTCACCAGTGCTTGCTGCCCGGCAGGA
      240  CGTGGCCTACCATGTGGTGTACCGTGAGGGGCCCCTATACCCCGTCAACCAGCTTCGCAA
      300  [C]GTGGCCTTGGCCCAGGCCCTCACGCCTTACGTCTTCCTCAGTGACATTGACTTCCTGCC
      360  TGCCTATTCTCTCTACGACTACCTCAGGTGGGCCTGCAGGCAGAGAGGGGAACAATATAT
      420  GGGGTGGACGTGGACGGGGCATGCGTGGGACCCCAGGCTTCCATGTCCCTGCTCCTTTCT
      480  GGGCCTCAGTGGCCTCTGTCAATTGGGGTTTGTATTAGGCTGTTTCTCTGGGCTGTCAAC
      540  AGGGAGGCCAGGGCCGGCTTCAACAGCAGCTCCACCTGTGGTTGTGCCCACCCGTCGCAT
2. tokens      input_ids (1, 101) (batch, tokens): '<cls>' + 100 tokens of 6 bases
   token 50 = 'TCGCAA' (bases 294-299) = previous token P
   token 51 = 'CGTGGC' (bases 300-305) = centre token C
3. NT-v2-50M   last hidden layer (1, 101, 512) (batch, tokens, hidden)
4. two tokens  C (1, 512), P (1, 512) (= hidden[0, 51] and hidden[0, 50], checked)
5. feature X   (1, 1024) = concat(C, P), rounded to float16 and back
6. scaled X    (1, 1024) (x - mean) / std, per column
7. Linear      (1, 256)
7. ReLU        (1, 256)
7. Dropout     (1, 256)
7. Linear      (1, 3)
   logits [3.832, -6.066, 1.303]   softmax [0.926, 0.000, 0.074]   (order: none, acceptor, donor)
8. predicted   0 (none)   true Y = 0 (none)   correct
```

**Test, row 0**: `chr21:45981829-45982429`, Y = 0 (**none**). Feature shape (1, 1024).

```
        0  TGGTGACCGCAGGCCCCAGACATGAGGGCGGCCCGTGCTCTGCTGCCCCTGCTGCTGCAG
       60  GCCTGCTGGACAGCCGCGCAGGATGAGCCGGAGACCCCGAGGGCCGTGGCCTTCCAGGGT
      120  GAGTGGTGGCTTGGGGTGCAGGCTCCAGACCCCCCGCTCTTTGCTGCCGGCCAGGGCCAG
      180  ATGCGCGGGGTCCCCTCCCACGCGTGGAACTGCAGACTGGGGGCCTGGAGCCCCTGAACC
      240  CCACTCCCCGCTCGGGGCGGCTGCAGCGCCCAGCTCTGCCCCACCGGGCCTTGGCCGGGG
      300  [C]CCCTAGAGGCTCAGCATTCAGCATTCTCAGCGGGGCCGGACCGCAGGCAGCTCGGGAGG
      360  GGCTCCCTGGCGAGGGGGAGCTGGTGCGGGGCTGTCTCGGCGCCCCGTGAATCCGTTTGA
      420  CCCCTCACCTGGCAGTGAGTCCAGACGCACGGCCCCCCCGACCCCCGTTCTAGAAGAAGT
      480  CGTGCGCTGCTGGTTCTGAATCCAGCGAGAAACCTTCCCGTGAGGTCTCACTTGTCCGGT
      540  CCCGTGCCGGGGACGCCCTGCCCTTCGGGGGAGGTTGTGAAGGTTTCTGACTCCCCTCGA
   token 51 = 'CCCCTA' (bases 300-305) = centre token C
   logits [4.396, 1.676, -9.259]   softmax [0.938, 0.062, 0.000]   (order: none, acceptor, donor)
8. predicted   0 (none)   true Y = 0 (none)   correct
```

Both first rows happen to be "none". `python scripts/inspect_shapes.py --per-class` shows the
first none, acceptor and donor of each split instead.

## 2. Gene scan and top-k

**The question:** "Along a whole gene, where are the splice sites?" The window classifier only
answers for base 300, so we **slide the window**: for every base p of the gene, cut the 600
letters around it (p at index 300), run steps 2–8, and keep the 3 probabilities as the score
of base p.

```
gene (transcript direction), L bases
 ... A C G T T A G G T A A G T C ... 
     |<-- 300 -->[p]<-- 299 -->|        the window for base p (one window per base)
                  |
                  v
   NT-v2-50M (frozen) -> C, P -> head -> [p(none), p(acceptor), p(donor)]
                  |
                  v
 scores: (L, 3)   row p = that vector     (NaN where nothing was scored)
                  |
                  v
 donor column scores[:, 2]  -> take the k highest (k = number of true donors)
                             -> how many of them are within 2 bases of a true donor?
                             -> top-k accuracy = hits / k     (same for acceptors, column 1)
```

| what | where |
|---|---|
| The script that scans: `10_scan_gene.py --context window` | `scripts/10_scan_gene.py` |
| Bases to score: every base of the gene's main transcript | `scripts/10_scan_gene.py:723` |
| One 600-letter window per base, centred on it, then steps 2–4 | `scripts/10_scan_gene.py:527` (`window_features`), the window cut at line 550 |
| The head (the `03_train_head.py` head trained on 8,000 `splice_sites_all` windows, `center_plus_prev_concat`) | `scripts/10_scan_gene.py:391` (`load_head`), softmax at line 411 |
| **The `scores` array is made** (L, 3) and filled | `scripts/10_scan_gene.py:727–728`; saved as `data/scan/<GENE>/<track>.scores.npy` |
| Faster default (`--context long`): long pieces of 12,000 bases, read 6 times shifted by 0–5 bases so each base starts a token once | `scripts/10_scan_gene.py:445` (the 6 shifts), scores filled at lines 467–470 |
| The score vector of one class, inside the transcript | `scripts/11_scan_report.py:329` (`unit_table`, defined at line 78) |
| **top-k is defined** | `scripts/11_scan_report.py:100` (`top_k`) |
| **top-k is called** (k = number of true sites of that class in the gene) | `scripts/11_scan_report.py:330`, inside `class_record`, which is called for every gene, track and class at line 626 |

`top_k` in words: sort the gene's positions by score, highest first. Take positions one by one,
skipping any within 2 bases of one already taken, until there are k. A taken position is a hit
if a true site is within 2 bases of it; each true site can be matched once. Pooled over genes:
all hits ÷ all true sites.

## 3. Fine-tuning (`kaggle/finetune_ntv2.ipynb`, Run B)

**In simple words.** In the other experiments of November the DNA model is frozen: only the
small head learns. In this one test (Run B) we let the **whole** NT-v2-50M learn too: all its weights, in
every layer, change a little at each step. It is full fine-tuning, not LoRA (LoRA would train
only small extra matrices and leave the model's own weights alone). The DNA model learned slowly
(learning rate 2e-5), the new head 50 times faster (1e-3). It saw the 7,200 training windows twice
(2 epochs, 16 windows per step) on one Kaggle T4 GPU. Window accuracy went from 0.9405 (frozen) to
0.967. But on whole genes the fine-tuned model picked donors worse (top-k −0.17,
`results/position_scan_summary.md`), and 7,200 windows is far too few for this; the advisor said
so on 23 Nov. The experiments right after it kept the backbone frozen, the design from the first
meeting. From E3 on (5 Dec) the DNA model is fine-tuned again, on far more data (section 4b).

**A note on the −0.17 (added on 1 Jan 2027).** It is at least partly an effect of equal scores,
not only of worse picks. In the fine-tuned track 86 of the 254 true sites score exactly 1.0000
(frozen head: 10 of 254), and top-k ranks equal scores from left to right. In the gene YTHDF1 all
four true donors are at 1.0000 and none of them is picked. The same track has the higher AUROC
(+0.003). So the −0.17 should not be quoted as "fine-tuning made the picks worse" without this.
Sources: `results/position_scan.json` (`score_at_true_sites`); `docs/REVIEW_2027-01.md`, P2 and
W1. The ranking is measured in `docs/EXPERIMENTS.md`, "R1".

| question | answer | where |
|---|---|---|
| Which backbone layers were trained? | **All of them**: every parameter of NT-v2-50M (the embeddings and all 12 transformer layers). Nothing is frozen; no `requires_grad = False` anywhere. | the optimizer gets `backbone.parameters()`: cell 13, line 5 |
| LoRA or full? | **Full fine-tuning.** No LoRA, no adapters. | cell 13, line 5 |
| Optimizer and learning rate | AdamW, **2e-5** for the backbone, **1e-3** for the head, weight decay 0.01 | cell 2, line 18 |
| Epochs, batch | **2 epochs**, batch 16; fp16 on the GPU; the epoch with the lowest validation loss is kept (it was epoch 2) | cell 2, lines 16–17; cell 3, line 12; cell 13, line 67 |
| Which head | The same head as the frozen run: Linear 1024→256, ReLU, Dropout 0.2, Linear 256→3, on [centre token, previous token]. No standardising step here: the head reads the backbone's vectors directly, and both learn together. | `make_head`: cell 9, line 36; `pooled`: cell 9, lines 28–33; head built at cell 13, line 4 |
| Data | `splice_sites_all`, the same 8,000 train windows as the frozen run (7,200 to train, 800 for validation) and 2,000 test windows from chr20/21 | cell 2, line 11; cell 5, line 65 |
| Result | test accuracy **0.967**, macro-F1 **0.967**, against 0.9405 accuracy for the frozen backbone with the same head and windows | `results/finetuned_scan_manifest.json` (`run_b`, from `finetune_scan_genes.ipynb`, which repeats this Run B exactly); `results/phase1_results.json` |

## 4. The per-position ("where") model (`scripts/21_per_position.py`)

**The question it answers:** "For each of these 600 letters, is it a donor, an acceptor, or
neither?" One pass of the DNA model gives 600 answers, so the site can be anywhere in the window.

| # | what | shape | where |
|---|---|---|---|
| 1 | **X**: 600 letters, read in the gene's direction (− strand genes reverse-complemented) | `str`, length 600 | built by `scripts/16_genome_dataset.py:1074` (`build_per_position`), read by `:1267` (`read_pp`) |
| 2 | **Y**: one label per letter: 0 none, 1 acceptor, 2 donor, −100 ignore (a site of another transcript, ±2 bases) | `(600,)` int8 | `scripts/16_genome_dataset.py:1054` (`pp_labels`) |
| 3 | Tokens: `<cls>` + 100 six-letter tokens | `input_ids (batch, 101)` | `scripts/21_per_position.py:166` (`token_ids`) |
| 4 | Frozen NT-v2-50M, last layer, under `no_grad` | `(batch, 101, 512)` | `scripts/21_per_position.py:433` (`Backbone.__call__`); for the frozen 50M it is the first run's exact call, `:438` (`get_hidden`, which runs under `no_grad`) |
| 5 | Drop `<cls>`, standardise | `(batch, 100, 512)` | `scripts/21_per_position.py:274` |
| 6 | The same MLP on every token: 512 → 256 → 18 (= 6 letters × 3 classes) | `(batch, 100, 18)` | `scripts/21_per_position.py:275` (built at `:270`) |
| 7 | Reshape: token t's 18 numbers become letters 6t … 6t+5 | **output `(batch, 600, 3)`** | `scripts/21_per_position.py:277` |
| 8 | Loss: cross-entropy at every letter, −100 left out | one number | `scripts/21_per_position.py:1024` (`loss_fn`, made by `make_losses`, `:458`), used at `:1119` |
| 9 | Softmax → probabilities; row b = [P(none), P(acceptor), P(donor)] of letter b | `(600, 3)` per window | `scripts/21_per_position.py:502` (in `predict`, `:491`) |

_Line numbers checked on 1 Jan 2027, on the code of commit `223d51b` (before that: 7 Dec 2026). Step 21 grew
for E1–E4 (longer windows, the U-Net head, fine-tuning, other DNA models) and for the config
files and the improvements round, so these numbers move: check them after every change to the script. For this
first model (`--model 50m --head mlp`, frozen) the code still takes the first run's path: the
`first_call` switch at `scripts/21_per_position.py:420`._

So for one window: **X = 600 letters (101 token ids), Y = 600 labels, output = 600 × 3
probabilities.** Only the head learns (136,000 weights); the DNA model never changes. One real
test window, its labels and its 600 probabilities: `results/per_position/example_window.txt`
and `results/per_position/figures/example_window.png`. In that window (chr1, − strand) the
model gives the true acceptor (base 146) P = 0.74, but also a wrong AG at base 123 P = 0.76;
the true donor (base 234) is its top donor base, with a low P = 0.07.

## 4b. The large model (E4: NT-v2-500M fine-tuned, 6,000 letters, U-Net head)

Run `e4_500m_full6000` (`docs/EXPERIMENTS.md`, "E4 500M, stage 2"). Same script as section 4,
`scripts/21_per_position.py`, run with `--model 500m --head unet --finetune full --amp bf16
--micro-batch 4 --init-head per_position_tiled6000_80_20/e4_500m_unet6000` on the 6,000-letter
windows of `per_position_tiled6000_80_20` (all its settings: `configs/e4_500m_full6000.yaml`). On all
3,546 test genes it finds **95.3% of donors and 95.6% of acceptors** (top-k;
`results/e4_500m_full6000_genes/report.md`).

**This is not the final model.** It was the best run of the ladder on 6 Dec. Since 9 Dec the
final model is the same NT-v2-500M trained with LoRA in place of full fine-tuning (run
`v2_500m_lora6000` and two more seeds): 96.2% of donors and 96.4% of acceptors, mean of 3 seeds
(`results/v3_seeds/report.md`, `docs/REPORT.md`). Steps 1 to 3 and 5 to 8 below are the same for
it. In step 4 the DNA model's own weights stay fixed and only LoRA's 5,226,496 added weights
train (DNA model learning rate 2e-4).

**What is different from section 4, in plain words:**

- The window is 10 times longer: 6,000 letters, so 1,000 tokens.
- The DNA model is 10 times bigger: NT-v2-500M gives 1,024 numbers per token (50M: 512).
- The DNA model is not frozen: all its 498 million weights learned too, slowly (learning rate
  2e-5). This started from the head of the frozen run (`e4_500m_unet6000`).
- The head is a small 1-D U-Net, so each letter's score also sees about ±42 tokens (±250 letters)
  around it. The MLP of section 4 saw one token.
- The test windows are the same 600-letter windows as before. Each one is read inside 6,000
  letters of genome (2,700 more on each side), and only its middle 600 letters are scored.

| # | what | shape | where |
|---|---|---|---|
| 1 | **X**. Training: a 6,000-letter window. The windows are cut back to back along every MANE gene (plus 1,000 letters on each side), in the gene's direction. Test: a 600-letter test window, read inside 6,000 letters of genome. | `str`, length 6,000 | training windows built by `scripts/16_genome_dataset.py:1165` (`build_per_position_tiled`), read by `:1267` (`read_pp`), called at `scripts/21_per_position.py:950`; test windows put in their genome context by `scripts/21_per_position.py:214` (`context_windows`), called at `:979` |
| 2 | **Y**: one label per letter, as in section 4 (0 none, 1 acceptor, 2 donor, −100 ignore). A test window has labels for its 600 letters only: the 5,400 letters around it are read but not scored. | training `(6000,)` int8; test `(600,)` | `scripts/16_genome_dataset.py:1054` (`pp_labels`, the same function as section 4; called for the 6,000-letter windows at `:1232`) |
| 3 | **Token ids**: `<cls>` + 1,000 six-letter tokens | `input_ids (batch, 1001)` | `scripts/21_per_position.py:166` (`token_ids`), called at `:967` (train, val) and `:982` (test) |
| 4 | **NT-v2-500M, fine-tuned**: last layer. Every weight trains (`:422`). It runs under bfloat16 autocast and its output is turned back into float32. Its trained weights are saved in `head.pt` and loaded back for scoring. | `(batch, 1001, 1024)` | class `Backbone`, `scripts/21_per_position.py:406`; the model call at `:441` (autocast at `:436`); weights loaded back at `:451` (`load_state`) |
| 5 | **U-Net head** (1,399,826 weights): drop `<cls>` and standardise; per token Linear 1024→64; a 1-D U-Net over the 1,000 tokens (1,000 → 500 → 250 tokens and back up, with skip connections); per token Linear 64→18; reshape, so token t gives letters 6t … 6t+5. Each part's shape is in the output below. | `(batch, 1000, 1024)` → `(batch, 64, 1000)` → … → `(batch, 1000, 18)` → **`(batch, 6000, 3)`** | class `UNetHead`, `scripts/21_per_position.py:279`; `forward` at `:303` (drop `<cls>` `:304`, Linear `:306`, U-Net `:308–312`, Linear `:313`, reshape `:314`); built at `:998`; started from the frozen run's head at `:1059–1067` (`--init-head`) |
| 6 | **Probabilities**: softmax over the 3 scores of each letter. For a test window only its middle 600 letters (2,700 … 3,299) are kept. | `(batch, 6000, 3)`; test `(600, 3)` per window | `scripts/21_per_position.py:491` (`predict`), softmax at `:502`; the test windows at `:1250` (in `score_test`), saved as `test_probs.npy` (81,334 × 600 × 3) at `:1251` |
| 7 | **Loss**: cross-entropy at every letter, −100 left out, class weights 1, 1, 1. A batch is 13 windows. They go through the model 4 at a time (4 + 4 + 4 + 1); each pass's summed loss is divided by the number of labelled letters in the whole batch, so the gradients add up to the batch's mean loss. | one number per batch | `scripts/21_per_position.py:1024` (`loss_fn` and `loss_sum`, the one used here; both made by `make_losses`, `:458`); the passes of 4 at `:1123–1135` (loss at `:1132`) |
| – | **Training loop**: AdamW (head lr 1e-3; DNA model lr 2e-5, weight decay 0.01); gradient norm clipped to 1; 29,713 windows per epoch; validation loss on 3,200 chr2 windows after each epoch; stop after 4 epochs without a better one (at most 12); the best epoch is kept (epoch 7 of 11) | | `scripts/21_per_position.py:1100–1175` (batches `:1113`, step `:1138`, validation `:1146`, early stop `:1160–1175`); AdamW at `:1079`; clipping at `:1137`; checkpoint `save_ck` at `:1015` |
| 8 | **Top-k**: k = the number of true sites of a class. Take the k highest letters, skipping any within 2 letters of one already taken. A pick is a hit if a true site is within 2 letters. For whole genes: 6,000-letter windows every 3,000 letters, each letter taken from the window where it is most central. | one number per class | defined in `scripts/11_scan_report.py:100` (`top_k`). Called for the 3,546 test genes at `scripts/22_per_position_genes.py:129` (in `score_gene`, `:116`), after the gene scan at `:354` (`scan_gene`, `scripts/21_per_position.py:627`); pooled over genes with the 95% bootstrap interval at `:145` (`pooled`), called at `:370`. The 15 genes: `scripts/21_per_position.py:672` (in `score_genes`, `:648`). Over test windows instead of genes: `scripts/21_per_position.py:522` (`topk_windows`), called at `:578` and `:1252` |

So for one window: **X = 6,000 letters (1,001 token ids), Y = 6,000 labels (600 for a test
window), output = 6,000 × 3 probabilities (600 × 3 kept for a test window).**

### One real test window, every shape

From `hpc/submit.sh hpc/inspect_shapes.sbatch --per-position` (one L40S, job 76895, code
`74ede70`, 6 Dec 2026). It loads the run's `head.pt` and uses step 21's own functions. The window
is step 21's example window, the same one as in section 4.

```
Run     e4_500m_full6000: NT-v2-500M, backbone full (bf16), head unet, 6,000-letter windows, kept epoch 7
Head    data/emb/InstaDeepAI__nucleotide-transformer-v2-500m-multi-species/per_position_tiled6000_80_20/e4_500m_full6000/head.pt
Device  cuda (NVIDIA L40S)

Training window (row 0 of data/genome/per_position_tiled6000_80_20/train.parquet): chr17:40405603-40411603(-) (TOP2A)
   X str, len 6,000;  Y (6000,) int8: 0 none 5,979, 1 acceptor 8, 2 donor 8, -100 ignore 5
Below: one test window, step by step.

1. X       test window 3 of data/genome/per_position_80_20/test.parquet: chr1:154061220-154061820(-) (NUP210L), gene direction
           read inside 6,000 letters of genome (2,700 more on each side): str, len 6,000
           letters 2,700..3,299 = the 600 letters of the test window (checked); X starts GCTACCCTGAGAAAGTGACATTTA...
2. Y       (600,) int8: 0 none 598, 1 acceptor 1, 2 donor 1, -100 ignore 0
           true acceptor letter 146 of the window = letter 2,846 of X: ATGTTTCCAG|GTCATCAGAT (intron|exon)
           true donor    letter 234 of the window = letter 2,934 of X: AAGCCCAAAA|GTGAGTGGAG (exon|intron)
3. tokens  input_ids (1, 1001) (batch, tokens) torch.int64: '<cls>' + 1,000 tokens of 6 letters
           first ids [3, 3664, 2514, 226] = ['<cls>', 'GCTACC', 'CTGAGA', 'AAGTGA']
           letter 2,846 (acceptor) is letter 2 of token 474 = input position 475: 'AGGTCA'
           letter 2,934 (donor) is letter 0 of token 489 = input position 490: 'AGTGAG'
4. NT-v2-500M  498,345,436 weights, fine-tuned, all its weights loaded from head.pt, bfloat16 autocast
           last layer (1, 1001, 1024) (batch, tokens, hidden) torch.float32
5. head    1-D U-Net head, 1,399,826 weights
           drop <cls>, standardise                           -> (1, 1000, 1024)
           inp   Linear + GELU + Dropout, per token          (1, 1000, 1024) -> (1, 1000, 64)
           enc1  2 convolutions (kernel 5) + GELU            (1, 64, 1000) -> (1, 64, 1000)
           down1 convolution, stride 2: half the tokens      (1, 64, 1000) -> (1, 128, 500)
           enc2  2 convolutions                              (1, 128, 500) -> (1, 128, 500)
           down2 convolution, stride 2: half again           (1, 128, 500) -> (1, 256, 250)
           mid   2 convolutions                              (1, 256, 250) -> (1, 256, 250)
           up2   transposed convolution: twice the tokens    (1, 256, 250) -> (1, 128, 500)
           dec2  2 convolutions on [up2, enc2] joined        (1, 256, 500) -> (1, 128, 500)
           up1   transposed convolution: twice again         (1, 128, 500) -> (1, 64, 1000)
           dec1  2 convolutions on [up1, enc1] joined        (1, 128, 1000) -> (1, 64, 1000)
           out   Dropout + Linear, per token: 6 letters x 3  (1, 1000, 64) -> (1, 1000, 18)
           reshape: token t -> letters 6t..6t+5              -> (1, 6000, 3) (batch, letters, 3 scores)
6. softmax (1, 6000, 3): each row = [P(none), P(acceptor), P(donor)], sums to 1 (largest error 1.2e-07)
           letters 2,700..3,299 kept: (600, 3), by 21_per_position.predict as in the runs (float16; largest difference from above 2.2e-04)
           letter 146 (true acceptor): [0.0012, 0.9990, 0.0000]
           letter 234 (true donor): [0.9995, 0.0000, 0.0006]
           highest P(acceptor): letter 146 = 0.9990, letter 123 = 0.0293, letter 124 = 0.0004
           highest P(donor): letter 252 = 1.0000, letter 233 = 0.0045, letter 234 = 0.0006
           check: row 3 of the run's test_probs.npy (81334, 600, 3), largest difference 2.0e-03
           the run's example window is chr1:154061220-154061820(-): the same window
7. loss    scores (600, 3), labels (600,) -> cross-entropy 0.0289 (training: all 6,000 letters of each training window)
8. top-k   acceptor k = 1: picked letter [146], true [146] -> 1/1
8. top-k   donor    k = 1: picked letter [252], true [234] -> 0/1
```

How to read it:

- **Shapes.** X is 6,000 letters, 1,001 token ids. The DNA model gives 1,001 × 1,024 numbers. The
  head halves the 1,000 tokens twice (to 250) and builds them back up, then gives 6,000 × 3
  scores. The test window keeps 600 × 3 of them.
- **Check.** The probabilities are the run's own: they differ from the saved `test_probs.npy` by
  at most 0.002. That gap comes from bfloat16 maths, because the run scored 25 windows per pass
  and this check scores 1.
- **This window, against section 4 (the first model).** The acceptor (letter 146) goes from
  P = 0.74 to 0.999, and the wrong AG at letter 123 drops from 0.76 to 0.03. But the donor is
  missed. The true donor (letter 234) gets P = 0.0006. The model puts its donor at letter 252
  instead (P = 1.000), 18 letters further on. Letters 253–258 there read GTAAGA, a textbook donor
  start, and no GENCODE transcript has a site there (the window has no ignored letter). The
  first model had letter 234 as its top donor, with P = 0.07. So one window is not the whole
  story: over all 3,546 test genes this model finds 95.3% of donors.

## 5. How to debug it

**One example, end to end, in the debugger on the laptop:** `scripts/debug_one_example.py` takes
one small test gene through E3 LoRA, from the letters to the top-k score, and checks its numbers
against the saved cluster report. F5 in VS Code starts it (`.vscode/launch.json`). Breakpoints and
what each one shows: `docs/DEBUG_WALKTHROUGH.md`.

`scripts/inspect_shapes.py` loads a few windows and prints the shape after every step above,
using the pipeline's own functions. It writes nothing.

```bash
python scripts/inspect_shapes.py               # first train + first test window
python scripts/inspect_shapes.py --per-class   # first none, acceptor, donor of each split
python scripts/inspect_shapes.py --n 3         # first 3 of each split
python scripts/inspect_shapes.py --per-position              # section 4b: the run e4_500m_full6000, one test window
python scripts/inspect_shapes.py --per-position e2_unet6000  # any other step-21 run
```

`--per-position` needs the cluster's data and the run's `head.pt`, so run it there. From
`~/dna-splicing/02_dna-splicing-pipeline`, on one GPU (a few minutes; the output is the log
`~/dna-splicing/logs/job-<id>.out`):

```bash
hpc/submit.sh hpc/inspect_shapes.sbatch --per-position
```

Each step in the script starts with a `# STEP n` comment: the window classifier at
`scripts/inspect_shapes.py:330`, 337, 349, 354, 361, 365, 371, 383; the per-position model at
`scripts/inspect_shapes.py:135` (step 0, a training window), 144, 164, 173, 186, 197, 217, 243, 253.

**Breakpoint in VS Code:**

1. Open the `FinalProject` folder. Press Ctrl+Shift+P, choose **Python: Select Interpreter**,
   and pick `02_dna-splicing-pipeline/dna-venv/bin/python`.
2. Open `scripts/inspect_shapes.py` and click just left of a line number on a `# STEP` line,
   for example line 354 (step 4). A red dot appears.
3. Press F5 and choose **Python Debugger: Debug Python File**. The run stops on the red dot.
4. Look around. Hover a variable, or type in the **Debug Console**: `hid.shape`, `seq[300]`,
   `pieces[51]`. F10 runs one line, F11 steps into a function (for example into
   `sg.window_pairs`, to watch the centre token being found), and F5 runs to the next stop.

To pass options such as `--per-class`, add this to `.vscode/launch.json` (in git, next to the
`debug_one_example` entries; on Windows the venv's Python is `dna-venv/Scripts/python.exe`):

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "inspect_shapes",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/02_dna-splicing-pipeline/scripts/inspect_shapes.py",
      "args": ["--per-class"],
      "cwd": "${workspaceFolder}/02_dna-splicing-pipeline",
      "python": "${workspaceFolder}/02_dna-splicing-pipeline/dna-venv/bin/python",
      "justMyCode": false
    }
  ]
}
```

`"justMyCode": false` lets F11 step into the `transformers` code too.

**Without VS Code:** put `breakpoint()` on any line and run the script in a terminal. Python
stops there. Type `p hid.shape` to print, `n` for the next line, `s` to step in, `c` to
continue, and `q` to quit.
