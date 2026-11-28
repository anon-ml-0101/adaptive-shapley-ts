import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
B = 10000
MULT = [1, 4, 16]
CFG = {
    "Wafer": dict(prefix="wafer_baselines_k8_p2000_pa", fine="fidelity_spearman_res4", coarse="fidelity_spearman_res8",
                  stab="stability_res4"),
    "ECG200": dict(prefix="ecg200_baselines_k6_pa", fine="fidelity_spearman_res4", coarse="fidelity_spearman_res8",
                   stab="stability_res4"),
}
REF = ["partition_owen", "uniform_block2", "adaptive_probe_abs"]


def load(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    rng = np.random.default_rng(0)
    rows = []
    for name, c in CFG.items():
        sw = [load(f"{c['prefix']}_ksweep_scores.csv"), load(f"{c['prefix']}_held_ksweep_scores.csv")]
        if any(x is None for x in sw):
            print(f"{name}: sweep files missing, skipped")
            continue
        sw = pd.concat(sw, ignore_index=True)
        ids = set(sw.sample_index)
        main_df = pd.concat([load(f"{c['prefix']}_scores.csv"), load(f"{c['prefix']}_held_scores.csv")], ignore_index=True)
        main_df = main_df[main_df.method.isin(REF) & main_df.sample_index.isin(ids)]
        df = pd.concat([main_df, sw], ignore_index=True)
        metrics = [c["fine"], c["coarse"], c["stab"]]
        ps = df.groupby(["sample_index", "method", "multiplier"])[metrics].mean()
        methods = REF + sorted({m for m in sw.method.unique()}, key=lambda m: int(m.split("_k")[-1]))
        print(f"\n{name}: {len(ids)} samples; fine-resolution fidelity (rows: method, cols: x1 x4 x16)")
        for m in methods:
            vals = [ps.xs((m, x), level=("method", "multiplier"))[c["fine"]].mean() for x in MULT]
            print(f"  {m:<28}" + "  ".join(f"{v:.3f}" for v in vals))
        print(f"  paired difference to PartitionExplainer (95% CI, wins/{len(ids)})")
        for m in methods:
            if not m.startswith("adaptive_probe_abs_k"):
                continue
            cells = []
            for x in MULT:
                a = ps.xs((m, x), level=("method", "multiplier"))[c["fine"]]
                b = ps.xs(("partition_owen", x), level=("method", "multiplier"))[c["fine"]]
                d = (a - b).dropna().values
                lo, hi = np.percentile(rng.choice(d, (B, len(d))).mean(axis=1), [2.5, 97.5])
                cells.append(f"{d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] {int((d > 0).sum())}")
                rows.append(dict(dataset=name, method=m, multiplier=x, mean_diff=d.mean(), lo=lo, hi=hi,
                                 wins=int((d > 0).sum()), n=len(d)))
            print(f"  {m:<28}" + " | ".join(cells))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ksweep_pooled.csv"), index=False)
    print(f"\nWrote {OUT}/ksweep_pooled.csv")


if __name__ == "__main__":
    main()
