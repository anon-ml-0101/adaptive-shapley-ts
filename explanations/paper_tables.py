import os
import sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
BOOTSTRAPS = 10000
MULTIPLIERS = [1, 4, 16]

DATASETS = {
    "FordA": dict(
        design="forda_adaptive_fair_scores.csv", held="forda_adaptive_fair_held_scores.csv",
        seg=10, fine="fidelity_spearman_res10", coarse="fidelity_spearman_res50", stability="stability_res10",
        fine_label="10-step", coarse_label="50-step",
        adaptive=["adaptive_importance", "adaptive_importance_x_concentration", "adaptive_probe_abs"],
        baselines=[("partition_owen", "PartitionExplainer"), ("uniform_block25", "Uniform 25-step blocks"),
                   ("uniform_block10", "Uniform 10-step blocks$^\\dagger$"), ("uniform_block5", "Uniform 5-step blocks"),
                   ("focusing", "Focusing"), ("dynamic_windowshap", "Dynamic WindowSHAP")],
        reference_game="uniform_block10", caption="FordA (500 steps, $k=4$ of 20 blocks)", label="forda"),
    "Wafer": dict(
        design="wafer_baselines_k8_p2000_pa_scores.csv", held="wafer_baselines_k8_p2000_pa_held_scores.csv",
        seg=4, fine="fidelity_spearman_res4", coarse="fidelity_spearman_res8", stability="stability_res4",
        fine_label="4-step", coarse_label="8-step",
        adaptive=["adaptive_importance", "adaptive_importance_x_concentration", "adaptive_probe_abs"],
        baselines=[("partition_owen", "PartitionExplainer"), ("uniform_block8", "Uniform 8-step blocks"),
                   ("uniform_block4", "Uniform 4-step blocks$^\\dagger$"), ("uniform_block2", "Uniform 2-step blocks"),
                   ("focusing", "Focusing"), ("dynamic_windowshap", "Dynamic WindowSHAP")],
        reference_game="uniform_block4", caption="Wafer (152 steps, $k=8$ of 19 blocks, probe 2000)", label="wafer"),
    "ECG200": dict(
        design="ecg200_baselines_k6_pa_scores.csv", held="ecg200_baselines_k6_pa_held_scores.csv",
        seg=4, fine="fidelity_spearman_res4", coarse="fidelity_spearman_res8", stability="stability_res4",
        fine_label="4-step", coarse_label="8-step",
        adaptive=["adaptive_importance", "adaptive_importance_x_concentration", "adaptive_probe_abs"],
        baselines=[("partition_owen", "PartitionExplainer"), ("uniform_block8", "Uniform 8-step blocks"),
                   ("uniform_block4", "Uniform 4-step blocks$^\\dagger$"), ("uniform_block2", "Uniform 2-step blocks"),
                   ("focusing", "Focusing"), ("dynamic_windowshap", "Dynamic WindowSHAP")],
        reference_game="uniform_block4", caption="ECG200 (96 steps, $k=6$ of 12 blocks)", label="ecg200"),
    "ECG200 tight": dict(
        design="ecg200_baselines_k6_c100_p100_pa_scores.csv", held="ecg200_baselines_k6_c100_p100_pa_held_scores.csv",
        seg=4, fine="fidelity_spearman_res4", coarse="fidelity_spearman_res8", stability="stability_res4",
        fine_label="4-step", coarse_label="8-step",
        adaptive=["adaptive_importance", "adaptive_importance_x_concentration", "adaptive_probe_abs"],
        baselines=[("partition_owen", "PartitionExplainer"), ("uniform_block8", "Uniform 8-step blocks"),
                   ("uniform_block4", "Uniform 4-step blocks$^\\dagger$"), ("uniform_block2", "Uniform 2-step blocks"),
                   ("focusing", "Focusing"), ("dynamic_windowshap", "Dynamic WindowSHAP")],
        reference_game="uniform_block4", caption="ECG200, tighter budget (coarse and probe passes of 100 coalitions)",
        label="ecg200tight"),
}
ADAPTIVE_LABELS = {"adaptive_importance": "Adaptive, $|\\phi|$ score",
                   "adaptive_importance_x_concentration": "Adaptive, $|\\phi|\\times$ concentration",
                   "adaptive_probe_abs": "Adaptive, probe score"}


FAITH_PCT = (10, 20)


def faith_cols(cfg):
    return [f"{kind}_gap_seg{cfg['seg']}_{pct}pct" for pct in FAITH_PCT for kind in ("deletion", "insertion")]


def faith_table(results):
    """One compact table: deletion/insertion gaps at x4 (matched segment length), per dataset."""
    seg_cols = [(p, k) for p in FAITH_PCT for k in ("deletion", "insertion")]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Deletion and insertion faithfulness at budget $\times$4 (mean over 30 samples and 3 seeds; "
             r"gap to a shape-matched random set; segments of the dataset's fine resolution, $p$ = fraction of segments removed or kept; larger is better). "
             r"Best per column and dataset in bold, excluding $^\dagger$.}",
             r"\label{tab:faithfulness}", r"\begin{tabular}{l" + "c" * len(seg_cols) + "}", r"\toprule",
             "Method & " + " & ".join(rf"{'Del.' if k == 'deletion' else 'Ins.'} {p}\%" for p, k in seg_cols) + r" \\"]
    for name, (cfg, means) in results.items():
        if name == "ECG200 tight":
            continue
        cols = faith_cols(cfg)
        methods = [(m, l) for m, l in cfg["baselines"]] + [(m, ADAPTIVE_LABELS[m]) for m in cfg["adaptive"]]
        avail = [(m, l) for m, l in methods if (m, 4) in means.index]
        best = {c: (means.loc[[(m, 4) for m, _ in avail if m != cfg["reference_game"]], c].agg(FAITH_BEST[c.split("_")[0]]))
                for c in cols}
        lines += [r"\midrule", rf"\multicolumn{{{1 + len(cols)}}}{{l}}{{\emph{{{name}}}}} \\"]
        for m, label in avail:
            cells = []
            for c in cols:
                v = means.loc[(m, 4), c]
                t = "--" if np.isnan(v) else f"{v:.3f}"
                if not np.isnan(v) and m != cfg["reference_game"] and abs(v - best[c]) < 5e-4:
                    t = rf"\textbf{{{t}}}"
                cells.append(t)
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


FAITH_BEST = {"deletion": "max", "insertion": "max"}


def per_sample(cfg):
    """Mean over seeds per (sample, method, multiplier); design and held-out samples stacked."""
    frames = []
    for part in ("design", "held"):
        df = pd.read_csv(os.path.join(OUT, cfg[part]))
        df = df[~df.method.str.contains("saved", regex=False)]
        frames.append(df.assign(split=part))
    design_ids = set(frames[0].sample_index)
    held_ids = set(frames[1].sample_index)
    assert not design_ids & held_ids, "design and held-out samples overlap"
    metrics = [cfg["fine"], cfg["coarse"], cfg["stability"]] + faith_cols(cfg)
    df = pd.concat(frames, ignore_index=True)
    return df.groupby(["sample_index", "method", "multiplier"])[metrics].mean(), len(design_ids), len(held_ids)


def bootstrap_ci(diff, rng):
    boot = rng.choice(diff, (BOOTSTRAPS, len(diff))).mean(axis=1)
    return np.percentile(boot, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    mean_rows, diff_rows, tex, faith_results = [], [], [], {}
    for name, cfg in DATASETS.items():
        try:
            ps, n_design, n_held = per_sample(cfg)
        except FileNotFoundError as e:
            print(f"skipping {name}: {e}")
            continue
        metrics = [cfg["fine"], cfg["coarse"], cfg["stability"]] + faith_cols(cfg)
        methods = [m for m, _ in cfg["baselines"]] + cfg["adaptive"]
        n = ps.index.get_level_values(0).nunique()
        print(f"{name}: {n_design} design + {n_held} held-out = {n} samples")

        means = ps.groupby(["method", "multiplier"])[metrics].mean()
        for (method, multiplier), row in means.iterrows():
            for metric in metrics:
                mean_rows.append({"dataset": name, "method": method, "multiplier": multiplier,
                                  "metric": metric, "mean": row[metric], "n_samples": n})

        for adaptive in cfg["adaptive"]:
            for baseline, _ in cfg["baselines"]:
                for multiplier in MULTIPLIERS:
                    for metric in metrics[:3]:
                        a = ps.xs((adaptive, multiplier), level=("method", "multiplier"))[metric]
                        b = ps.xs((baseline, multiplier), level=("method", "multiplier"))[metric]
                        diff = (a - b).dropna().values
                        lo, hi = bootstrap_ci(diff, rng)
                        diff_rows.append({"dataset": name, "adaptive": adaptive, "baseline": baseline,
                                          "multiplier": multiplier, "metric": metric, "mean_diff": diff.mean(),
                                          "ci95_low": lo, "ci95_high": hi, "wins": int((diff > 0).sum()),
                                          "n_samples": len(diff)})

        faith_results[name] = (cfg, means)
        columns = [(cfg["fine"], f"Fidelity, {cfg['fine_label']}"), (cfg["coarse"], f"Fidelity, {cfg['coarse_label']}"),
                   (cfg["stability"], "Stability")]
        best = {}
        for metric, _ in columns:
            for multiplier in MULTIPLIERS:
                candidates = {m: means.loc[(m, multiplier), metric] for m in methods
                              if m != cfg["reference_game"] and (m, multiplier) in means.index}
                best[(metric, multiplier)] = max(candidates.values())
        lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                 rf"\caption{{{cfg['caption']}: mean over {n} samples ({n_design} evaluation + {n_held} held-out) and 3 seeds, "
                 rf"budgets $\times$1/$\times$4/$\times$16 equal for all methods. Best per column in bold, "
                 rf"excluding $^\dagger$ (explains the reference's own game).}}",
                 rf"\label{{tab:{cfg['label']}}}",
                 r"\begin{tabular}{l" + "ccc" * len(columns) + "}", r"\toprule",
                 "Method & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{label}}}" for _, label in columns) + r" \\",
                 "& " + " & ".join(r"$\times$1 & $\times$4 & $\times$16" for _ in columns) + r" \\", r"\midrule"]
        rows = [(m, label) for m, label in cfg["baselines"]] + [(m, ADAPTIVE_LABELS[m]) for m in cfg["adaptive"]]
        for position, (method, label) in enumerate(rows):
            if position == len(cfg["baselines"]):
                lines.append(r"\midrule")
            cells = []
            for metric, _ in columns:
                for multiplier in MULTIPLIERS:
                    value = means.loc[(method, multiplier), metric] if (method, multiplier) in means.index else np.nan
                    text = "--" if np.isnan(value) else f"{value:.3f}"
                    if not np.isnan(value) and method != cfg["reference_game"] and abs(value - best[(metric, multiplier)]) < 5e-4:
                        text = rf"\textbf{{{text}}}"
                    cells.append(text)
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        tex.append("\n".join(lines))

    pd.DataFrame(mean_rows).to_csv(os.path.join(OUT, "paper_means.csv"), index=False)
    pd.DataFrame(diff_rows).to_csv(os.path.join(OUT, "paper_differences.csv"), index=False)
    with open(os.path.join(OUT, "paper_tables.tex"), "w") as f:
        f.write("% Needs \\usepackage{booktabs}\n\n" + "\n".join(tex) + "\n" + faith_table(faith_results))
    print(f"\nWrote {OUT}/paper_tables.tex, paper_means.csv, paper_differences.csv")


if __name__ == "__main__":
    main()