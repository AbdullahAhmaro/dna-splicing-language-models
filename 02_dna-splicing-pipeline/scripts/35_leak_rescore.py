#!/usr/bin/env python3
"""
Step 35: the leak check of V4 for runs that were scored after it. No alignment is made again.

    python scripts/35_leak_rescore.py        # the three NT-v2-500M LoRA seeds and their mean
    python scripts/35_leak_rescore.py --runs run_a run_b --out v4_leak_other

Step 27 (V4) found the test genes that are near-copies of training genes and wrote them to
results/v4_leak/leak.json. This step reads the genes of its strict rule (identity >= 80% over
>= 80% of the test gene: 12 genes) and, for each run, scores three sets of test genes from the
run's saved gene report (results/<run>_genes/genes.json, step 22): all test genes, the genes not
flagged, and the flagged genes alone. Scoring is step 22's own pooled() (all hits / all true
sites, 95% interval from 2,000 bootstrap samples of genes), called as step 27 calls it. With
more than one run it also scores their mean: for every gene the runs' hits are averaged, as
step 24 does for "a+b+c".

Nothing is trained or scanned (seconds, no GPU). Outputs: results/<out>/leak_rescore.json and
report.md. results/v4_leak/ is only read.
"""

import argparse
import importlib
import json
from datetime import datetime, timezone

import numpy as np

from phase1_common import RESULTS_DIR, write_json_atomic

g22 = importlib.import_module("22_per_position_genes")

COL = tuple(g22.pp.COL)          # step 21's order of the classes, so the bootstrap draws are step 22's
LORA_SEEDS = ["v2_500m_lora6000", "v3_500m_lora6000_s1", "v3_500m_lora6000_s2"]
SETS = ("all test genes", "not flagged", "flagged")


def rows_of(run):
    p = RESULTS_DIR / f"{run}_genes" / "genes.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    d = json.loads(p.read_text())
    if d.get("smoke"):
        raise SystemExit(f"{p} is a smoke run")
    return d["genes"]


def mean_rows(all_rows):
    """One row per gene with the runs' hits averaged (floats); k is the same in every run."""
    by_gene = [{(r["gene"], r["transcript"]): r for r in rows} for rows in all_rows]
    if any(set(g) != set(by_gene[0]) for g in by_gene):
        raise SystemExit("the runs do not have the same genes")
    out = []
    for key, r in by_gene[0].items():
        if any(g[key][c]["k"] != r[c]["k"] for g in by_gene for c in COL):
            raise SystemExit(f"{key}: true sites differ between the runs")
        out.append({**r, **{c: {"k": r[c]["k"], "hits": float(np.mean([g[key][c]["hits"] for g in by_gene]))}
                            for c in COL}})
    return out


def score(rows, flag_tx):
    rng = np.random.default_rng(0)                                          # as steps 22 and 27
    sets = {"all test genes": rows,
            "not flagged": [r for r in rows if r["transcript"] not in flag_tx],
            "flagged": [r for r in rows if r["transcript"] in flag_tx]}
    res = {name: {c: g22.pooled(rs, c, rng) for c in COL} for name, rs in sets.items() if rs}
    for name, rs in sets.items():                                           # pooled() keeps whole hits only
        for c in COL:
            if rs:
                res[name][c]["hits"] = round(float(sum(r[c]["hits"] for r in rs)), 2)
    res["change without the flagged genes"] = {
        c: round(res["not flagged"][c]["top_k"] - res["all test genes"][c]["top_k"], 4) + 0.0 for c in COL}
    return res


def write_report(r, out):
    fl = r["flagged_genes"]
    md = [f"# Leak check of V4, scored again for {len(r['runs'])} runs",
          "",
          f"_Made by `scripts/35_leak_rescore.py` on {r['generated_utc'][:16]} UTC; every number is in "
          "`leak_rescore.json`. No alignment was made again: the flagged genes are read from "
          f"`{r['flagged_from']}` (step 27, strict rule: identity ≥ {r['rule']['identity']}, coverage ≥ "
          f"{r['rule']['coverage']})._",
          "",
          f"The {len(fl)} flagged test genes: {', '.join(g['gene'] for g in fl)}.",
          "",
          "Top-k from each run's saved gene report (`results/<run>_genes/genes.json`), with step 22's "
          "`pooled()` (95% interval over genes):",
          "",
          "| run | genes | donors: all | not flagged | flagged alone | change | acceptors: all | not flagged | flagged alone | change |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def cell(s, c):
        a, n, f, ch = s["all test genes"][c], s["not flagged"][c], s.get("flagged", {}).get(c), s["change without the flagged genes"][c]
        alone = f"{f['hits']:g}/{f['k']} = {f['top_k']}" if f else "–"
        return f"{a['top_k']} | {n['top_k']} ({n['ci95'][0]}–{n['ci95'][1]}) | {alone} | {ch:+.4f}"

    for name, s in {**r["runs"], **({"mean of the runs": r["mean"]} if r.get("mean") else {})}.items():
        n = s["not flagged"]["donor"]["genes"]
        f = s["flagged"]["donor"]["genes"] if "flagged" in s else 0
        label = f"`{name}`" if name in r["runs"] else f"**{name}**"
        md.append(f"| {label} | {n:,} + {f} | {cell(s, 'donor')} | {cell(s, 'acceptor')} |")
    md += ["",
           "\"Change\" = top-k without the flagged genes minus top-k on all test genes. The mean of the runs "
           "averages, for every gene, the runs' hits (as step 24 does for `a+b+c`)."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=LORA_SEEDS, help="runs with results/<run>_genes/genes.json")
    ap.add_argument("--out", default="v4_leak_lora", help="folder in results/ (default v4_leak_lora)")
    a = ap.parse_args()

    src = RESULTS_DIR / "v4_leak" / "leak.json"
    leak = json.loads(src.read_text())
    flagged = [g for g in leak["flagged_genes"] if g["strict"]]
    if len(flagged) != leak["counts"]["strict"]["any"]:
        raise SystemExit("the flagged genes do not match leak.json's own count")
    flag_tx = {g["transcript"] for g in flagged}

    all_rows = {run: rows_of(run) for run in a.runs}
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "flagged_from": "results/v4_leak/leak.json", "rule": leak["rules"]["strict"],
           "flagged_genes": [{"gene": g["gene"], "transcript": g["transcript"], "chrom": g["chrom"]} for g in flagged],
           "bootstrap": {"samples": g22.N_BOOT, "seed": 0, "unit": "gene"},
           "runs": {run: score(rows, flag_tx) for run, rows in all_rows.items()}}
    if len(a.runs) > 1:
        res["mean_of"] = a.runs
        res["mean"] = score(mean_rows(list(all_rows.values())), flag_tx)
    out = RESULTS_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "leak_rescore.json", res)
    write_report(res, out)
    for name, s in {**res["runs"], **({"mean": res["mean"]} if "mean" in res else {})}.items():
        print(name, {k: (v["donor"]["top_k"], v["acceptor"]["top_k"], v["donor"]["genes"]) for k, v in s.items() if k in SETS},
              "change", s["change without the flagged genes"])
    print("wrote", out / "report.md")


if __name__ == "__main__":
    main()
