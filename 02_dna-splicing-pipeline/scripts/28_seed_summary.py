#!/usr/bin/env python3
"""
Verification V3: mean and spread over training seeds, and comparisons that use the mean of the
seeds instead of one run. Reads step 22's genes.json of each run (and script 25's for SpliceAI);
nothing is trained or scanned (seconds, no GPU).

    python scripts/28_seed_summary.py

Recipes (NT-v2-500M, 6,000-letter windows, U-Net head; seed 0 = the original run):
  full    stage 2, all weights fine-tuned:  e4_500m_full6000, v3_500m_full6000_s1, v3_500m_full6000_s2
  lora    stage 2, LoRA (V2):               v2_500m_lora6000, v3_500m_lora6000_s1, v3_500m_lora6000_s2
  frozen  stage 1, frozen + U-Net head:     e4_500m_unet6000, v3_500m_unet6000_s1, v3_500m_unet6000_s2
For each recipe and class: top-k of every seed (all hits / all true sites, as step 22), their
mean, standard deviation (n - 1) and range; the same for the any-transcript score (V5) where the
runs have it (seed 0 of full fine-tuning: its second scan, v5_e4_500m_full6000).

Comparisons with the seed mean: for every gene, the hits of the three seeds are averaged; then
B - A is pooled over genes and its 95% interval comes from 2,000 bootstrap samples of genes,
both sides on the same sample (paired, as step 24, seed 0). This interval covers the choice of
genes; the spread over seeds is given apart.

Outputs: results/v3_seeds/seeds.json, report.md.
"""

import json
from datetime import datetime, timezone

import numpy as np

from phase1_common import RESULTS_DIR, write_json_atomic

COL = ("donor", "acceptor")
N_BOOT = 2000
OUT = RESULTS_DIR / "v3_seeds"
RECIPES = {
    "full": {"name": "NT-v2-500M, full fine-tuning",
             "runs": ["e4_500m_full6000", "v3_500m_full6000_s1", "v3_500m_full6000_s2"],
             "any": ["v5_e4_500m_full6000", "v3_500m_full6000_s1", "v3_500m_full6000_s2"]},
    "lora": {"name": "NT-v2-500M, LoRA",
             "runs": ["v2_500m_lora6000", "v3_500m_lora6000_s1", "v3_500m_lora6000_s2"],
             "any": ["v2_500m_lora6000", "v3_500m_lora6000_s1", "v3_500m_lora6000_s2"]},
    "frozen": {"name": "NT-v2-500M frozen + U-Net (stage 1)",
               "runs": ["e4_500m_unet6000", "v3_500m_unet6000_s1", "v3_500m_unet6000_s2"],
               "any": None},
}
SPLICEAI = "v1_spliceai"
SETS = {"all test genes": None, "chr1 + chr3": ["chr1", "chr3"]}


def rows(run):
    d = json.loads((RESULTS_DIR / f"{run}_genes" / "genes.json").read_text())
    if d.get("smoke"):
        raise SystemExit(f"{run} is a smoke run")
    return {(g["gene"], g["transcript"]): g for g in d["genes"]}


def table(runs, field):
    """Per gene: k (n,), the hits of each run (seeds, n), the chromosome (n,)."""
    rs = [rows(r) for r in runs]
    keys = sorted(rs[0])
    if any(sorted(r) != keys for r in rs):
        raise SystemExit(f"{runs}: not the same genes")
    out = {}
    for c in COL:
        k = np.array([rs[0][g][c]["k"] for g in keys], float)
        h = np.array([[r[g][c][field] for g in keys] for r in rs], float)
        out[c] = (k, h)
    return keys, out, np.array([rs[0][g]["chrom"] for g in keys])


def spread(k, h):
    v = h.sum(1) / k.sum()
    return {"seeds": [round(float(x), 4) for x in v], "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


def paired(ka, ha, hb, rng):
    """B - A pooled over genes, ha/hb = per-gene hits (seed means allowed), paired bootstrap."""
    idx = rng.integers(len(ka), size=(N_BOOT, len(ka)))
    d = (hb[idx].sum(1) - ha[idx].sum(1)) / ka[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"a": round(float(ha.sum() / ka.sum()), 4), "b": round(float(hb.sum() / ka.sum()), 4),
            "difference": round(float((hb.sum() - ha.sum()) / ka.sum()), 4),
            "ci95": [round(float(lo), 4) + 0.0, round(float(hi), 4) + 0.0]}


def main():
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "recipes": {}, "comparisons": [],
           "bootstrap": {"samples": N_BOOT, "seed": 0, "unit": "gene", "paired": True}}
    seedmean = {}                                # (recipe, field) -> keys, {cls: (k, mean hits)}, chroms
    for key, r in RECIPES.items():
        keys, t, chrom = table(r["runs"], "hits")
        entry = {"name": r["name"], "runs": r["runs"], "top_k": {c: spread(*t[c]) for c in COL}}
        seedmean[(key, "hits")] = (keys, {c: (t[c][0], t[c][1].mean(0)) for c in COL}, chrom)
        if r["any"]:
            keys2, t2, chrom2 = table(r["any"], "hits_any_transcript")
            entry["any_transcript"] = {c: spread(*t2[c]) for c in COL}
            seedmean[(key, "hits_any_transcript")] = (keys2, {c: (t2[c][0], t2[c][1].mean(0)) for c in COL}, chrom2)
        res["recipes"][key] = entry
    for field in ("hits", "hits_any_transcript"):
        keys, t, chrom = table([SPLICEAI], field)
        seedmean[("spliceai", field)] = (keys, {c: (t[c][0], t[c][1][0]) for c in COL}, chrom)

    pairs = [("full", "lora", "hits"), ("full", "lora", "hits_any_transcript"),
             ("spliceai", "lora", "hits"), ("spliceai", "lora", "hits_any_transcript"),
             ("spliceai", "full", "hits"), ("spliceai", "full", "hits_any_transcript")]
    for a, b, field in pairs:
        ka_, ta, ca = seedmean[(a, field)]
        kb_, tb, _ = seedmean[(b, field)]
        if ka_ != kb_:
            raise SystemExit(f"{a} and {b}: not the same genes")
        for sname, chroms in SETS.items():
            m = np.ones(len(ca), bool) if chroms is None else np.isin(ca, chroms)
            rng = np.random.default_rng(0)
            res["comparisons"].append({
                "a": a, "b": b, "score": field, "genes": sname, "n": int(m.sum()),
                **{c: paired(ta[c][0][m], ta[c][1][m], tb[c][1][m], rng) for c in COL}})
    OUT.mkdir(parents=True, exist_ok=True)
    write_json_atomic(OUT / "seeds.json", res)
    write_report(res)
    for key, e in res["recipes"].items():
        print(key, {c: e["top_k"][c] for c in COL})
        if "any_transcript" in e:
            print("   any", {c: e["any_transcript"][c] for c in COL})
    for x in res["comparisons"]:
        print(f"{x['b']} - {x['a']} ({x['score']}, {x['genes']}): donors {x['donor']['difference']:+.4f} "
              f"{x['donor']['ci95']}, acceptors {x['acceptor']['difference']:+.4f} {x['acceptor']['ci95']}")
    return 0


def write_report(r):
    name = {"full": "full fine-tuning (3-seed mean)", "lora": "LoRA (3-seed mean)",
            "spliceai": "SpliceAI", "frozen": "frozen (3-seed mean)"}
    score = {"hits": "MANE sites", "hits_any_transcript": "any GENCODE transcript"}
    md = ["# V3: three training seeds per recipe", "",
          f"_Made by `scripts/28_seed_summary.py` on {r['generated_utc'][:16]} UTC; every number is "
          "in `seeds.json`. Top-k on all 3,546 test genes; seed 0 = the original run._", "",
          "| recipe | score | seed 0 | seed 1 | seed 2 | mean | SD | range |",
          "|---|---|---:|---:|---:|---:|---:|---|"]
    for key, e in r["recipes"].items():
        for part, label in (("top_k", "MANE sites"), ("any_transcript", "any GENCODE transcript")):
            if part not in e:
                continue
            for c in COL:
                s = e[part][c]
                md.append(f"| {e['name']} | {label}, {c}s | {s['seeds'][0]} | {s['seeds'][1]} | "
                          f"{s['seeds'][2]} | **{s['mean']}** | {s['sd']} | {s['min']}–{s['max']} |")
    md += ["", "Comparisons with the seed mean (per gene, the hits of the three seeds averaged; "
           "95% interval from 2,000 paired bootstrap samples of genes):", "",
           "| B − A | score | genes | donors | 95% | acceptors | 95% |",
           "|---|---|---|---:|---|---:|---|"]
    for x in r["comparisons"]:
        d, a = x["donor"], x["acceptor"]
        md.append(f"| {name[x['b']]} − {name[x['a']]} | {score[x['score']]} | {x['genes']} ({x['n']:,}) | "
                  f"{d['difference']:+.4f} | {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f} | "
                  f"{a['difference']:+.4f} | {a['ci95'][0]:+.4f} to {a['ci95'][1]:+.4f} |")
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
