import sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

K = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MULTIPLIER = int(sys.argv[2]) if len(sys.argv) > 2 else 4
COARSE = int(sys.argv[3]) if len(sys.argv) > 3 else 500      # coarse-pass coalitions
ONLY = sys.argv[4] if len(sys.argv) > 4 else None
HELD = len(sys.argv) > 5 and sys.argv[5] == "held"
PROBE = int(sys.argv[6]) if len(sys.argv) > 6 else 500      # probe-pass coalitions (args: K MULT COARSE METHOD held|- PROBE)
SUFFIX = (("" if K == 4 else f"_k{K}") + ("" if COARSE == 500 else f"_c{COARSE}") + ("" if PROBE == 500 else f"_p{PROBE}")
          + ("_pa" if ONLY == "adaptive_probe_abs" else "") + ("_held" if HELD else ""))
RES = 4
METHODS = [ONLY] if ONLY else ["adaptive_importance", "adaptive_importance_x_concentration"]

runs = pd.read_csv(f"results/wafer_baselines{SUFFIX}_runs.csv")
scores = pd.read_csv(f"results/wafer_baselines{SUFFIX}_scores.csv")
raw = np.load(f"results/wafer_baselines{SUFFIX}_raw.npy", allow_pickle=True).item()["explanations"]

selection = runs[runs.method.isin(METHODS) & (runs.multiplier == 1)]


def res(values):
    return np.asarray(values).reshape(-1, RES).sum(axis=1)


pair_rows, sample_rows = [], []
for method in METHODS:
    for i, g in selection[selection.method == method].groupby("sample_index"):
        chosen = {int(r.seed): frozenset(int(b) for b in str(r.selected_blocks).split())
                  for _, r in g.iterrows()}
        jaccards = []
        for a, b in combinations(sorted(chosen), 2):
            jaccard = len(chosen[a] & chosen[b]) / len(chosen[a] | chosen[b])
            jaccards.append(jaccard)
            rho = spearmanr(res(raw[(i, method, MULTIPLIER, a)]["values"]),
                            res(raw[(i, method, MULTIPLIER, b)]["values"]))[0]
            pair_rows.append({"method": method, "sample_index": i, "same_selection": chosen[a] == chosen[b],
                              "jaccard": jaccard, "spearman_res4": rho})
        stab = scores[(scores.sample_index == i) & (scores.method == method)
                      & (scores.multiplier == MULTIPLIER)]["stability_res4"].iloc[0]
        sample_rows.append({"method": method, "sample_index": i,
                            "selection_agreement": float(np.mean(jaccards)), "stability_res4": stab,
                            "all_seeds_same": len(set(chosen.values())) == 1})

pairs, samples = pd.DataFrame(pair_rows), pd.DataFrame(sample_rows)
print(f"k = {K}, multiplier x{MULTIPLIER}\n")
for method in METHODS:
    p, s = pairs[pairs.method == method], samples[samples.method == method]
    print(f"=== {method} ===")
    print(f"seed pairs with identical selection: {int(p.same_selection.sum())}/{len(p)}; "
          f"samples where all 3 seeds agree: {int(s.all_seeds_same.sum())}/{len(s)}; "
          f"mean Jaccard {s.selection_agreement.mean():.3f}")
    print(p.groupby("same_selection")["spearman_res4"].agg(["mean", "count"]).round(3).to_string())
    print(f"across samples: Spearman(selection agreement, stability) = "
          f"{spearmanr(s.selection_agreement, s.stability_res4)[0]:.3f}")
    print()

reference = scores[(scores.multiplier == MULTIPLIER) & (scores.method == "uniform_block8")] \
    .groupby("sample_index")["stability_res4"].first()
s = samples[samples.method == METHODS[0]].set_index("sample_index")
print("Per sample (adaptive_importance): selection agreement, its stability, uniform_block8 stability")
print(pd.DataFrame({"agreement": s.selection_agreement, "adaptive_stability": s.stability_res4,
                    "uniform_block8_stability": reference}).sort_values("agreement").round(3).to_string())