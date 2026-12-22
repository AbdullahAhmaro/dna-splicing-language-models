# Debug one example, step by step

One small test gene goes through a trained model, from the letters to the top-k score, in the
VS Code debugger, on the Windows laptop (CPU, no VPN needed). Script:
`scripts/debug_one_example.py`. A full run takes about 30 seconds.

- **Model:** E3 LoRA, run `e3_lora6000`: NT-v2-50M with LoRA adapters, a U-Net head, 6,000-letter
  windows. Top-k 0.921 donors / 0.922 acceptors on all 3,546 test genes
  (`results/e3_lora6000_genes/report.md`).
- **Gene:** MAP1LC3A (chr20, + strand). Its transcript is 1,628 letters long; with flank on both
  sides it is exactly one window of 6,000 letters, so the whole gene is one pass of the model.
  It has 3 donors and 3 acceptors. The model finds all 3 acceptors and 2 of the 3 donors, so we
  see both a hit and a miss.
- **Same code as the real runs:** the script has no functions of its own. Every step calls the
  functions that the cluster runs used: step 21 `token_ids`, `Backbone`, `build_head`, `scan_gene`;
  step 10 `gene_frame`; step 11 `unit_table`, `top_k`; step 22 `score_gene`.
- **Same numbers as the cluster:** see "The checks at the end" below. The hits (2 of 3 donors,
  3 of 3 acceptors) are the ones in the saved cluster report.

## Start the debugger

1. Open VS Code. **File → Open Folder…** and pick the repo folder `dna-splicing-language-models`
   (the whole repo, not a subfolder).
2. Open `02_dna-splicing-pipeline/scripts/debug_one_example.py`.
3. Click just left of the line numbers listed below. A red dot appears on each: a breakpoint.
4. Press **F5**. If VS Code asks, choose **debug_one_example (E3 LoRA, gene MAP1LC3A)**. (The
   other entry, "choose a gene", asks for one of the four genes.)
5. The run stops at the first red dot. Then:
   - **Variables** pane (left): every variable and its value. Click the arrow next to a variable
     to look inside it.
   - **Debug Console** (bottom): type any Python, for example `x_letters[2369:2385]` or
     `probs[2376]`, and press Enter.
   - **F5** runs to the next red dot. **F10** runs one line. **F11** steps into the function on
     this line (for example into `top_k`). **Shift+F11** steps back out.
6. The script's printout appears in the **Terminal** at the bottom.

Step 4 (the DNA model) takes about 15 seconds: the model runs in bfloat16 as on the cluster, which
is slow on this laptop's CPU.

### Which Python runs the script

Always the project venv, `02_dna-splicing-pipeline/dna-venv` (torch 2.14.1, transformers 4.49.0,
the cluster's versions). There is nothing to select. Three things pin it:

| how the script is started | what pins it to `dna-venv` | in git? |
|---|---|---|
| **F5** with a `debug_one_example` entry | the entry's `"python"` line in `.vscode/launch.json`. It wins over the interpreter VS Code has selected. | yes |
| the **Debug Python File** button (top right of the editor) | the third entry of `.vscode/launch.json`, "the open file, in dna-venv". Its `"purpose"` line tells VS Code to use it for that button. | yes |
| the **Run Python File** button (▷, top right), a new terminal, Pylance | the interpreter selected for the workspace. `.vscode/settings.json` sets it to `dna-venv`. | no, a local file: see "Setting up a laptop" |

The status bar (bottom right, when a `.py` file is open) must show **dna-venv**. To check the venv
from a terminal (PowerShell, in `02_dna-splicing-pipeline`):

```powershell
dna-venv\Scripts\python.exe -c "import sys, torch, transformers; print(sys.prefix); print(torch.__version__, transformers.__version__)"
```

It must print the `dna-venv` folder, then `2.14.1+cpu 4.49.0`.

**`No module named torch`** means the script ran in the system Python, not in `dna-venv`. This
happened in the meeting of 21 Dec 2026. VS Code's log of that day shows why: the ▷ button and the
Debug Python File button were used, and both took the system Python, because VS Code only finds
venvs named `.venv` by itself and nothing pinned ours. The F5 entry was not the problem. Both
buttons are pinned now (rows 2 and 3 of the table). Do not fix this error with `pip install`: that
puts other versions into the system Python and the script then stops at step 4 with another error.

## Breakpoints: what to look at, what we should see

Line numbers of `scripts/debug_one_example.py`. Each breakpoint is on the `print` of a step, so
the step's variables are ready when the run stops there. Values are for MAP1LC3A.

| line | step | look at (Variables pane or Debug Console) | what we should see |
|---:|---|---|---|
| 58 | 0. The trained model | `checkpoint.keys()`, `checkpoint["finetune"]`, `checkpoint["epoch"]`, `window` | A dict read from `head.pt`. `"lora"`, epoch `11` (the kept epoch), window `6000`, head `"unet"`, amp `"bf16"`. `state_dict` = the head's weights, `backbone` = the LoRA weights. |
| 71 | 1. X, the letters | `len(x_letters)`, `x_letters[:30]`, `tx_start`, `tx_end` | 6,000 letters, starting `GTCTTATGTCTCCCTATGATGGAGGACCTG`. The transcript is letters 2,186 to 3,813 (`tx_end` = 3,814 is one past the end); the rest is flank. |
| 84 | 2. Y, the true labels | `true_donors`, `true_acceptors`, `y_true.shape`, `y_true[2376]`, `x_letters[2369:2385]` | Donors at 2376, 2731, 2921; acceptors at 2676, 2815, 3204. `y_true` is (6000,): 5,994 zeros, three 1s, three 2s. `x_letters[2369:2385]` = `GAGCTTCGGTGAGGCC`: the donor is the last exon letter (G at 2376), and the intron starts with GT. |
| 95 | 3. Token ids | `input_ids.shape`, `tokens[:4]`, `tokens[397]` | (1, 1001): `<cls>` + 1,000 tokens of 6 letters. `['<cls>', 'GTCTTA', 'TGTCTC', 'CCTATG']`. Letter b is in token b // 6 + 1, so donor 2376 is in token 397 = `'GGTGAG'`. |
| 106 | 4. DNA model output | `backbone_out.shape`, `backbone_out[0, 397, :4]` | (1, 1001, 512): one vector of 512 numbers per token. The first 4 numbers of token 397 are `[0.0332, 0.6562, -0.0786, 0.3262]`. |
| 117 | 5. Head output | `head_out.shape`, `head_out[0, 2376]` | (1, 6000, 3): 3 raw scores per letter, not yet probabilities. Letter 2376: `[0.36, -16.80, 2.11]` = [none, acceptor, donor]; donor is the largest. |
| 124 | 6. Probabilities | `probs.shape`, `probs[2376]`, `probs[2921]`, `probs.sum(1)` | (6000, 3); each row sums to 1. Letter 2376: `[0.1484, 0.0000, 0.8516]`, a donor. Letter 2921 (also a true donor): `[0.9429, 0.0000, 0.0570]`, the model says "none" there. |
| 140 | 7. k (donors) | `cls`, `k`, `true_sites` | `"donor"`, k = 3: the model gets exactly 3 picks. |
| 149 | 8. The sort | `scores_in_tx.shape`, `order[:6]`, `ranked[:6]`, `site_probs[ranked[:6]]` | 1,628 scores (only transcript letters). `ranked[:6]` = 2946, 2731, 2376, 3373, 2441, 2537, with P(donor) 0.9976, 0.9966, 0.8516, 0.2664, 0.0908, 0.0688. `order` holds places inside the transcript, `ranked` = `tx_start` + `order` (places in `x_letters`). |
| 156 | 9. Into `top_k` | press **F11** here | We are now in `scripts/11_scan_report.py`, line 102: the sort. See "The top-k code, in plain words" below. **Shift+F11** comes back. |
| 160 | 9. The picks | `picked`, `hits`, `missed` | `picked = [2946, 2731, 2376]`, `hits = [False, True, True]`, `missed = {2921}`. Letter 2946 (`x_letters[2939:2955]` = `GCCAGGAGGTGGCTAG`) is a donor of another GENCODE transcript of this gene, 25 letters after the MANE donor at 2921, so top-k counts it as wrong. The true donor 2921 is 7th in `ranked`. |
| 169 | 10. Top-k score | `hits.sum()`, `k`, `topk_score` | 2 / 3 = 0.667 for donors. |
| 140 (again) | 7–10 for acceptors | press F5: the loop runs again with `cls = "acceptor"` | k = 3. `ranked[:4]` = 2676, 2815, 3204, 3640. 2676 and 2815 both have P = 0.9917 (a tie, because of float16), and the stable sort keeps them left to right. `picked = [2676, 2815, 3204]`, all hits: 3 / 3 = 1.0. |
| 189 | 11. Checks | `diff_pipeline`, `diff_cluster`, `cluster_row == saved_row`, `laptop_row["donor"]`, `saved_row["donor"]` | See the next section. |

## The checks at the end (step 11 of the script)

The script checks its own numbers three ways. MAP1LC3A, laptop run of 7 Dec 2026:

| check | result | what it means |
|---|---|---|
| (a) The pipeline's own `scan_gene` (step 21, as step 22 calls it) on the same letters | largest difference **0** | The straight code of this script does exactly what the pipeline does. |
| (b) The cluster's probabilities for this gene (`scripts/debug_export.py`, same code, on the L40S) | largest difference **0.006** (letter 3373: here P(donor) 0.2664, cluster 0.2610); no letter differs by more than 0.01 | The DNA model runs in bfloat16 (about 3 digits) on both, and a CPU and a GPU round differently. Small differences, no effect on the picks. |
| (c) The saved cluster report `results/e3_lora6000_genes/genes.json`, row MAP1LC3A, made again by step 22's `score_gene` on the laptop | from the cluster's probabilities: **the same row**. From the laptop's probabilities: **the same hits** (donors 2 / 3, acceptors 3 / 3) and the same wrong pick; only the missed donor's probability differs, 0.0570 here against 0.0561 in the report | The scoring code on the laptop gives the cluster's report exactly. The laptop's own probabilities give the same top-k. |

All four exported genes, laptop runs of 7 Dec 2026 (`--gene`):

| gene | strand | donors | acceptors | (a) | (b) largest difference | letters (of 6,000) that differ by more than 0.01 | (c) row from the cluster's probabilities | (c) row from the laptop's probabilities |
|---|:-:|---:|---:|---:|---:|---:|---|---|
| MAP1LC3A | + | 2 / 3 | 3 / 3 | 0 | 0.006 | 0 | same | same hits; missed donor's P 0.0570 (report 0.0561) |
| RPS21 | + | 5 / 5 | 5 / 5 | 0 | 0.017 | 3 | same | same |
| LIME1 | + | 4 / 5 | 5 / 5 | 0 | 0.049 | 2 | same | same hits; missed donor's P 0.1597 (report 0.1541) |
| SLPI | − | 3 / 3 | 3 / 3 | 0 | 0.007 | 0 | same | same |

So the laptop gives the same top-k as the cluster on every gene. The probabilities differ at only
a few letters, where the model is unsure (LIME1, letter 3089: P(acceptor) 0.66 here, 0.61 on the
cluster); near 0 and near 1 they agree. On the cluster (job 81279), all four genes gave exactly
their row in `genes.json`.

## The top-k code, in plain words

### `scripts/11_scan_report.py`, lines 100–119: `top_k`, one gene

This is the score of every report. It gets the probabilities of one class (say donor) at every
letter of the transcript, and k = the number of true donors in the gene.

```python
100 def top_k(score, lo, hi, sites, k):
102     order = np.argsort(-score, kind="stable")
103     picks = []
104     for j in order:
105         if any(lo[j] - TOL <= ph and pl - TOL <= hi[j] for pl, ph in picks):
106             continue
107         picks.append((int(lo[j]), int(hi[j])))
108         if len(picks) == k:
109             break
110     free = set(sites)
111     hits = []
112     for pl, ph in picks:
113         near = [s for s in free if pl - TOL <= s <= ph + TOL]
114         if near:
115             free.discard(min(near, key=lambda s: min(abs(s - pl), abs(s - ph))))
116             hits.append(True)
117         else:
118             hits.append(False)
119     return sum(hits), picks, hits
```

- **Line 102, the sort.** `np.argsort(x)` gives the places of `x` from the smallest value to the
  largest. With `-score` (minus) the order flips: the letter with the **highest** probability
  comes first. It returns places, not probabilities: `order[0]` is the place of the best letter.
  `kind="stable"` means two letters with exactly the same probability stay in their
  left-to-right order, so the result is the same every time. Ties do happen: the runs store
  probabilities as float16 (about 3 digits). In MAP1LC3A, acceptors 2676 and 2815 both get 0.9917.
- **Lines 104–109, the picks.** Walk down the sorted list. Skip a letter if it is within 2 letters
  (`TOL = 2`) of a letter already picked, so one peak is not picked twice. Stop after k picks.
  `lo` and `hi` are the first and last letter of a scoring unit; for this model a unit is one
  letter, so `lo[j] = hi[j]` = the letter's place.
- **Lines 110–118, the hits.** A pick is a hit if a true site is within 2 letters of it. That true
  site is then taken off the list (`free.discard`), so each true site can be found only once.
- **Line 119.** It returns the number of hits, the picks, and True / False for each pick.
- **Top-k of one gene** = hits ÷ k. The model gets exactly as many picks as there are true sites,
  so a perfect model scores 1.0, and there is no threshold to choose. Only the order of the
  probabilities matters, not their size.

### `scripts/22_per_position_genes.py`, lines 145–152: `pooled`, all genes together

```python
145 def pooled(rows, cls, rng):
146     hits = np.array([r[cls]["hits"] for r in rows], float)
147     k = np.array([r[cls]["k"] for r in rows], float)
148     idx = rng.integers(len(rows), size=(N_BOOT, len(rows)))
149     b = hits[idx].sum(1) / k[idx].sum(1)
150     lo, hi = np.percentile(b, [2.5, 97.5])
151     return {"genes": len(rows), "k": int(k.sum()), "hits": int(hits.sum()),
152             "top_k": round(float(hits.sum() / k.sum()), 4), "ci95": [...]}
```

- **Lines 146–147.** `hits` and `k` are arrays with one number per gene (3,546 genes): the hits
  that `top_k` found in that gene and the number of true sites in it.
- **Line 152, `hits.sum() / k.sum()`.** Add up the hits of all genes, add up the true sites of all
  genes, and divide: **all hits ÷ all true sites**. This is the number in every report. For
  E3 LoRA, donors: 33,251 ÷ 36,103 = **0.921** (`results/e3_lora6000_genes/genes.json`).
- **Why not the mean of the genes' scores?** Then a gene with 1 site would count as much as a
  gene with 30. Pooling counts every true site once. Example: gene A finds 2 of 3, gene B 29 of
  30. Pooled: 31 ÷ 33 = 0.94. Mean of the two genes: (0.67 + 0.97) ÷ 2 = 0.82. For E3 LoRA the mean
  over genes would be 0.892 instead of 0.921, because small genes with few sites miss more often.
- **Lines 148–150, the 95% interval.** Draw 3,546 genes at random from the 3,546, with
  replacement (some genes twice, some not at all), 2,000 times (`N_BOOT`). Line 149 does line
  152's sum ÷ sum on each of the 2,000 draws. The middle 95% of these 2,000 numbers (from the 2.5th
  to the 97.5th percentile) is the interval: 0.918–0.924 for E3 LoRA donors.

## Setting up a laptop (done once on 7 Dec 2026)

The laptop is Windows on ARM (Snapdragon). The cluster's pinned `tokenizers` 0.21.4 and `pyarrow`
have no Windows-ARM builds, so the venv uses the x64 Python 3.11 (the cluster's version), which
Windows runs through its x64 emulation. Same package versions as the cluster
(`hpc/requirements-hpc.txt`, torch 2.14.1 CPU). In PowerShell, from `02_dna-splicing-pipeline`:

```powershell
winget install --id Python.Python.3.11 --architecture x64 --scope user
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv dna-venv
dna-venv\Scripts\python.exe -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
dna-venv\Scripts\python.exe -m pip install --timeout 120 -r hpc\requirements-hpc.txt "PyYAML==6.0.3"
```

VS Code with the **Python** and **Python Debugger** extensions (Microsoft).

**Pin the workspace to the venv** (done on 22 Dec 2026). Make the file `.vscode/settings.json` in
the repo folder with these lines. Git ignores it (`.vscode/*` in `.gitignore`), so it stays on the
laptop. On Linux or macOS the path ends in `dna-venv/bin/python`.

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/02_dna-splicing-pipeline/dna-venv/Scripts/python.exe",
  "python-envs.workspaceSearchPaths": [".venv", "*/.venv", "02_dna-splicing-pipeline/dna-venv"]
}
```

The first line selects `dna-venv` for the workspace. The second adds it to the list of
environments VS Code shows. Close and open VS Code once; the status bar then shows **dna-venv**.

**The model and the genes** are only on the cluster, so they are copied once (VPN on, Git Bash,
from `02_dna-splicing-pipeline`):

```bash
ssh jce-hpc 'cd ~/dna-splicing/02_dna-splicing-pipeline && hpc/submit.sh hpc/debug_export.sbatch'
# when the job has finished (a minute):
bash hpc/fetch_debug_example.sh
```

`hpc/debug_export.sbatch` runs `scripts/debug_export.py` on one L40S: for MAP1LC3A, RPS21, LIME1
and SLPI it does exactly what step 22 did for them and saves the gene and the GPU's probabilities
in `data/debug/e3_lora6000/`. `hpc/fetch_debug_example.sh` copies that folder and the run's
`head.pt` (9.8 MB: the U-Net head and the LoRA weights) to the same places on the laptop. Both are
under `data/`, which git ignores, so no model weights go into the repo. NT-v2-50M itself comes
from Hugging Face the first time the script runs.
