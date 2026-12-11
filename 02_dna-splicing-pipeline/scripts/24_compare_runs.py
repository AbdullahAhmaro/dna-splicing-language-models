#!/usr/bin/env python3
"""
Step 24: is run B really better than run A on all test genes? A paired comparison.

    python scripts/24_compare_runs.py --base e2_unet6000 --runs e3_lora6000 e3_full6000
    python scripts/24_compare_runs.py --base e3_lora6000 --runs e3_full6000
    python scripts/24_compare_runs.py --base v1_spliceai --runs e4_500m_full6000 --chroms chr1 chr3
    python scripts/24_compare_runs.py --base v1_spliceai --runs v5_e4_500m_full6000 --hits hits_any_transcript
    python scripts/24_compare_runs.py --split val --base i12_s0_base+i12_s1_base+i12_s2_base --runs i12_ens_base
A name joined with "+" stands for the mean of those runs: for every gene, their hits are averaged
(e.g. three training seeds); both sides of a comparison can be such a mean.

Reads results/<run>_genes/genes.json (step 22) of each run. Both runs scored the same genes, so
the comparison is paired: each of 2,000 bootstrap samples draws genes (with replacement) once and
scores BOTH runs on that same sample; the 95% interval of B - A comes from those differences.
This interval is much narrower than comparing the two runs' own intervals, because gene-to-gene
differences (some genes are easy for every model) cancel out. Top-k as in step 22: all hits /
all true sites, pooled over genes. Also counted: genes where B finds more sites, fewer, the same.

Nothing is trained or scanned (seconds, no GPU). Outputs: results/compare/<B>_vs_<A>.json, and
results/compare/README.md, one table of every comparison in that folder.
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np

from phase1_common import RESULTS_DIR, write_json_atomic

COL = ("donor", "acceptor")
N_BOOT = 2000
OUT = RESULTS_DIR / "compare"


def load(run, split="test"):
    """One run's genes.json and rows by gene; "a+b+c": the mean of those runs (hits averaged per
    gene, as floats; the rest from the first run)."""
    if "+" in run:
        parts = [load(r, split) for r in run.split("+")]
        d, g0 = parts[0]
        if any(sorted(g) != sorted(g0) for _, g in parts):
            raise SystemExit(f"{run}: the runs do not have the same genes")
        rows = {}
        for key, row in g0.items():
            rows[key] = {**row, **{c: {**row[c], **{f: float(np.mean([g[key][c][f] for _, g in parts]))
                                                    for f in ("hits", "hits_any_transcript")
                                                    if all(f in g[key][c] for _, g in parts)}}
                                   for c in COL}}
        return {**d, "smoke": any(x.get("smoke") for x, _ in parts)}, rows
    p = RESULTS_DIR / (f"{run}_genes" if split == "test" else f"{run}_valgenes") / "genes.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    d = json.loads(p.read_text())
    if d.get("smoke"):
        raise SystemExit(f"{p} is a smoke run")
    return d, {(g["gene"], g["transcript"]): g for g in d["genes"]}


def compare(base, run, seed, chroms=None, field="hits", split="test"):
    da, ga = load(base, split)
    db, gb = load(run, split)
    keys = sorted(set(ga) & set(gb))
    if len(keys) != len(ga) or len(keys) != len(gb):
        raise SystemExit(f"{base} has {len(ga):,} genes, {run} {len(gb):,}, shared {len(keys):,}: "
                         "not the same gene set")
    if chroms:                                   # only the genes of these chromosomes
        keys = [g for g in keys if ga[g]["chrom"] in chroms]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(keys), size=(N_BOOT, len(keys)))      # the same samples for both classes
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "base": base, "run": run, "genes": len(keys), "chromosomes": chroms or "all", "hits": field, "split": split,
           "base_model": f"{da.get('dna_model', 'NT-v2-50M')}, {da.get('window', 600):,} letters, "
                         f"{da.get('head_kind', 'mlp')}, {da.get('finetune', 'none')}",
           "run_model": f"{db.get('dna_model', 'NT-v2-50M')}, {db.get('window', 600):,} letters, "
                        f"{db.get('head_kind', 'mlp')}, {db.get('finetune', 'none')}",
           "bootstrap": {"samples": N_BOOT, "seed": seed, "unit": "gene", "paired": True}}
    for c in COL:
        k = np.array([ga[g][c]["k"] for g in keys], float)
        if not np.array_equal(k, [gb[g][c]["k"] for g in keys]):
            raise SystemExit(f"{c}: true sites differ between the runs")
        ha = np.array([ga[g][c][field] for g in keys], float)
        hb = np.array([gb[g][c][field] for g in keys], float)
        ks = k[idx].sum(1)
        diff = (hb[idx].sum(1) - ha[idx].sum(1)) / ks
        lo, hi = np.percentile(diff, [2.5, 97.5])
        num = lambda x: int(x) if float(x).is_integer() else round(float(x), 2)   # noqa: E731
        out[c] = {"k": int(k.sum()), "base_hits": num(ha.sum()), "run_hits": num(hb.sum()),
                  "base_top_k": round(float(ha.sum() / k.sum()), 4),
                  "run_top_k": round(float(hb.sum() / k.sum()), 4),
                  "difference": round(float((hb.sum() - ha.sum()) / k.sum()), 4) + 0.0,  # no -0.0
                  "ci95": [round(float(lo), 4) + 0.0, round(float(hi), 4) + 0.0],  # no -0.0
                  "share_of_samples_run_better": round(float((diff > 0).mean()), 4),
                  "genes_run_more": int((hb > ha).sum()), "genes_run_fewer": int((hb < ha).sum()),
                  "genes_same": int((hb == ha).sum())}
    return out


def verdict(c):
    lo, hi = c["ci95"]
    return "better" if lo > 0 else "worse" if hi < 0 else "no clear difference"


def write_readme():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*_vs_*.json"))]
    lines = ["# Paired comparisons of runs on all test genes",
             "",
             "_Made by `scripts/24_compare_runs.py`; one JSON file per comparison in this folder._",
             "",
             "Each row: run B against run A on the same 3,546 test genes. Difference = B's top-k "
             "minus A's (pooled over genes). The 95% interval comes from 2,000 bootstrap samples "
             "of genes, with both runs scored on the same sample (paired). If the interval does "
             "not include 0, the difference is clear.",
             "",
             "| B | A | donors: B − A | 95% | genes B more / fewer | acceptors: B − A | 95% | "
             "genes B more / fewer | verdict (donors / acceptors) |",
             "|---|---|---:|---|---|---:|---|---|---|"]
    for r in rows:
        d, a = r["donor"], r["acceptor"]
        lines.append(
            f"| `{r['run']}` | `{r['base']}`" + (f" ({', '.join(r['chromosomes'])} only)"
            if isinstance(r.get("chromosomes"), list) else "")
            + (" (any GENCODE transcript)" if r.get("hits", "hits") != "hits" else "")
            + (" (validation genes, chr2)" if r.get("split") == "val" else "") + f" | {d['difference']:+.4f} | {d['ci95'][0]:+.4f} to "
            f"{d['ci95'][1]:+.4f} | {d['genes_run_more']:,} / {d['genes_run_fewer']:,} | "
            f"{a['difference']:+.4f} | {a['ci95'][0]:+.4f} to {a['ci95'][1]:+.4f} | "
            f"{a['genes_run_more']:,} / {a['genes_run_fewer']:,} | {verdict(d)} / {verdict(a)} |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="run A (folder results/<A>_genes/)")
    ap.add_argument("--runs", nargs="+", required=True, help="runs B, each compared with A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chroms", nargs="+", help="only the genes of these chromosomes, e.g. chr1 chr3")
    ap.add_argument("--hits", default="hits", choices=["hits", "hits_any_transcript"],
                    help="hits_any_transcript: a pick on a real site of the same type of any GENCODE "
                         "transcript counts too (verification V5; step 22 rows made since 7 Dec)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val: compare on the validation genes (chr2; folders <run>_valgenes)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = (("_" + "_".join(args.chroms) if args.chroms else "") + ("_any" if args.hits != "hits" else "")
           + ("_val" if args.split == "val" else ""))
    for run in args.runs:
        r = compare(args.base, run, args.seed, args.chroms, args.hits, args.split)
        name = lambda x: x.replace("+", "__")                         # noqa: E731
        write_json_atomic(OUT / f"{name(run)}_vs_{name(args.base)}{tag}.json", r)
        for c in COL:
            x = r[c]
            print(f"{run} vs {args.base}  {c:8s} {x['run_top_k']:.4f} - {x['base_top_k']:.4f} = "
                  f"{x['difference']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]  genes more "
                  f"{x['genes_run_more']:,}, fewer {x['genes_run_fewer']:,}, same {x['genes_same']:,}"
                  f"  ({verdict(x)})")
    write_readme()
    print(f"wrote {OUT}/README.md")


if __name__ == "__main__":
    main()
