import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
B = 10000
MULT = [1, 4, 16]
SCALED = "adaptive_probe_abs_kscaled"
CFG = {
    "Wafer": dict(prefix="wafer_baselines_k8_p2000_pa", fine="fidelity_spearman_res4",
                  coarse="fidelity_spearman_res8", stab="stability_res4"),
    "ECG200": dict(prefix="ecg200_baselines_k6_pa", fine="fidelity_spearman_res4",
                   coarse="fidelity_spearman_res8", stab="stability_res4"),
}
ALPHAS = ["08", "09"]


def load(path):
    p = os.path.join(OUT, path)
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    rng = np.random.default_rng(0)
    rows = []
    for name, c in CFG.items():
        metrics = [c["fine"], c["coarse"], c["stab"]]
        main_parts = [load(f"{c['prefix']}_scores.csv"), load(f"{c['prefix']}_held_scores.csv")]
        main_df = pd.concat([p for p in main_parts if p is not None], ignore_index=True)
        base = main_df[main_df.method.isin(["adaptive_probe_abs", "partition_owen"])]
        for a in ALPHAS:
            parts = [load(f"{c['prefix']}_kscaled_a{a}_scores.csv"), load(f"{c['prefix']}_held_kscaled_a{a}_scores.csv")]
            if any(p is None for p in parts):
                print(f"{name} alpha 0.{a[1]}: scaled-k files missing, skipped")
                continue
            sc = pd.concat(parts, ignore_index=True)
            ids = set(sc.sample_index)
            df = pd.concat([base[base.sample_index.isin(ids)], sc], ignore_index=True)
            ps = df.groupby(["sample_index", "method", "multiplier"])[metrics + ["k"]].mean()
            print(f"\n{name}, alpha 0.{a[1]}: {len(ids)} samples")
            for m in MULT:
                kk = ps.xs((SCALED, m), level=("method", "multiplier"))["k"].mean()
                for metric in metrics:
                    s = ps.xs((SCALED, m), level=("method", "multiplier"))[metric]
                    rec = {"dataset": name, "alpha": f"0.{a[1]}", "multiplier": m, "k": kk, "metric": metric,
                           "scaled": s.mean(), "n": len(s)}
                    for other, tag in (("partition_owen", "partition"), ("adaptive_probe_abs", "fixedk")):
                        o = ps.xs((other, m), level=("method", "multiplier"))[metric]
                        d = (s - o).dropna().values
                        lo, hi = np.percentile(rng.choice(d, (B, len(d))).mean(axis=1), [2.5, 97.5])
                        rec.update({tag: o.mean(), f"diff_{tag}": d.mean(), f"lo_{tag}": lo, f"hi_{tag}": hi,
                                    f"wins_{tag}": int((d > 0).sum())})
                    rows.append(rec)
                    if metric == c["fine"]:
                        print(f"  x{m:<2} k={kk:4.1f}  scaled {rec['scaled']:.3f} | vs Partition {rec['diff_partition']:+.3f} "
                              f"[{rec['lo_partition']:+.3f},{rec['hi_partition']:+.3f}] wins {rec['wins_partition']}/{len(s)} "
                              f"| vs fixed-k {rec['diff_fixedk']:+.3f} [{rec['lo_fixedk']:+.3f},{rec['hi_fixedk']:+.3f}] "
                              f"wins {rec['wins_fixedk']}/{len(s)}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "kscaled_pooled.csv"), index=False)
    print(f"\nWrote {OUT}/kscaled_pooled.csv")


if __name__ == "__main__":
    main()
