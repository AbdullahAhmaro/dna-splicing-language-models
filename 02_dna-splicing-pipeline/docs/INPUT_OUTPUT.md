# What goes in, what comes out

Plain-words map of the code, for NT-v2-50M. Every step gives `file:line` (paths are inside
`02_dna-splicing-pipeline/`). Notebook steps give the cell number and the line inside the cell,
counting cells from 0, the way VS Code and Jupyter show them.

To see every step on real data, run:

```bash
python scripts/inspect_shapes.py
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
motifs. `16_genome_dataset.py` stops if it changes (`scripts/16_genome_dataset.py:329`).

### Step by step

| # | what happens | shape | where |
|---|---|---|---|
| 1 | **Raw input.** One window = a 600-letter string of A/C/G/T, cut from the genome so the base we ask about sits at index 300. The window is always the + strand of the genome, so on − strand genes the motifs show up reverse-complemented (a donor shows AC at 298–299 instead of GT at 301–302). | `str`, length 600 | cut by `scripts/13_hard_negatives.py:190` (`window`), called at `scripts/16_genome_dataset.py:378`; read back by `scripts/phase1_common.py:62` (`load_genome_split`) |
| 2 | **Tokens.** NT-v2 cuts the string into 6-letter pieces from the start (bases 0–5, 6–11, …), giving 100 tokens, and puts a `<cls>` token in front. | `input_ids` (batch, 101) | `scripts/10_scan_gene.py:493` |
| 3 | **Frozen model.** NT-v2-50M reads all 101 tokens and gives one vector of 512 numbers per token (its last layer). It runs under `torch.no_grad()`, so it never learns. | (batch, 101, 512) | `scripts/try_dna_models.py:101` (`get_hidden`, model call at line 110), called at `scripts/10_scan_gene.py:496` |
| 4 | **Keep two tokens.** C = the token that contains base 300 (input index 51, bases 300–305). P = the token just before it (input index 50, bases 294–299). The other 99 vectors are dropped. | C (batch, 512), P (batch, 512) | `scripts/10_scan_gene.py:510` (finds C), lines 515–516 (keeps C and P); saved as float16 (n, 2, 512) at `scripts/10_scan_gene.py:552` |
| 5 | **Feature vector X** = C and P glued end to end (`center_plus_prev_concat`), rounded to float16 and back. | (batch, 1024) | `scripts/phase1_common.py:172` (`pair_features`, the glue at line 183); used at `scripts/18_learning_curve.py:150` |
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

**In simple words.** In every other experiment the DNA model is frozen: only the small head
learns. In this one test (Run B) we let the **whole** NT-v2-50M learn too: all its weights, in
every layer, change a little at each step. It is full fine-tuning, not LoRA (LoRA would train
only small extra matrices and leave the model's own weights alone). The DNA model learned slowly
(learning rate 2e-5), the new head 50 times faster (1e-3). It saw the 7,200 training windows twice
(2 epochs, 16 windows per step) on one Kaggle T4 GPU. Window accuracy went from 0.9405 (frozen) to
0.967. But on whole genes the fine-tuned model picked donors worse (top-k −0.17,
`results/position_scan_summary.md`), and 7,200 windows is far too few for this; the advisor said
so on 23 Nov. The experiments since then keep the backbone frozen, the design from the first
meeting.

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
| 1 | **X**: 600 letters, read in the gene's direction (− strand genes reverse-complemented) | `str`, length 600 | built by `scripts/16_genome_dataset.py:1064` (`build_per_position`), read by `:1170` (`read_pp`) |
| 2 | **Y**: one label per letter: 0 none, 1 acceptor, 2 donor, −100 ignore (a site of another transcript, ±2 bases) | `(600,)` int8 | `scripts/16_genome_dataset.py:1044` (`pp_labels`) |
| 3 | Tokens: `<cls>` + 100 six-letter tokens | `input_ids (batch, 101)` | `scripts/21_per_position.py:91` |
| 4 | Frozen NT-v2-50M, last layer, under `no_grad` | `(batch, 101, 512)` | `scripts/21_per_position.py:134` |
| 5 | Drop `<cls>`, standardise | `(batch, 100, 512)` | `scripts/21_per_position.py:114` |
| 6 | The same MLP on every token: 512 → 256 → 18 (= 6 letters × 3 classes) | `(batch, 100, 18)` | `scripts/21_per_position.py:115` |
| 7 | Reshape: token t's 18 numbers become letters 6t … 6t+5 | **output `(batch, 600, 3)`** | `scripts/21_per_position.py:116` |
| 8 | Loss: cross-entropy at every letter, −100 left out | one number | `scripts/21_per_position.py:440`, `:471` |
| 9 | Softmax → probabilities; row b = [P(none), P(acceptor), P(donor)] of letter b | `(600, 3)` per window | `scripts/21_per_position.py:145` |

So for one window: **X = 600 letters (101 token ids), Y = 600 labels, output = 600 × 3
probabilities.** Only the head learns (136,000 weights); the DNA model never changes. One real
test window, its labels and its 600 probabilities: `results/per_position/example_window.txt`
and `results/per_position/figures/example_window.png`. In that window (chr1, − strand) the
model gives the true acceptor (base 146) P = 0.74, but also a wrong AG at base 123 P = 0.76;
the true donor (base 234) is its top donor base, with a low P = 0.07.

## 5. How to debug it

`scripts/inspect_shapes.py` loads a few windows and prints the shape after every step above,
using the pipeline's own functions. It writes nothing.

```bash
python scripts/inspect_shapes.py               # first train + first test window
python scripts/inspect_shapes.py --per-class   # first none, acceptor, donor of each split
python scripts/inspect_shapes.py --n 3         # first 3 of each split
```

Each step in the script starts with a `# STEP n` comment (`scripts/inspect_shapes.py:121`,
128, 140, 145, 152, 156, 162, 174).

**Breakpoint in VS Code:**

1. Open the `FinalProject` folder. Press Ctrl+Shift+P, choose **Python: Select Interpreter**,
   and pick `02_dna-splicing-pipeline/dna-venv/bin/python`.
2. Open `scripts/inspect_shapes.py` and click just left of a line number on a `# STEP` line,
   for example line 145 (step 4). A red dot appears.
3. Press F5 and choose **Python Debugger: Debug Python File**. The run stops on the red dot.
4. Look around. Hover a variable, or type in the **Debug Console**: `hid.shape`, `seq[300]`,
   `pieces[51]`. F10 runs one line, F11 steps into a function (for example into
   `sg.window_pairs`, to watch the centre token being found), and F5 runs to the next stop.

To pass options such as `--per-class`, add this to `.vscode/launch.json` (that folder is
git-ignored, so it stays on your laptop):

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
