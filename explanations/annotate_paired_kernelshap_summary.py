import os
import numpy as np
import pandas as pd

from explanations.validate_paired_kernelshap import OUTPUT_FILES, PREFIX


ANNOTATED_FILE = PREFIX + "_summary_annotated.csv"


def main():

    if os.path.exists(ANNOTATED_FILE):
        raise FileExistsError(f"Refusing to overwrite: {ANNOTATED_FILE}")

    summary = pd.read_csv(OUTPUT_FILES["summary"])
    summary["pass"] = summary["pass"].astype(object)
    no_threshold = summary["check"].isin(["f", "h"])
    summary.loc[no_threshold, "pass"] = None
    summary.loc[no_threshold, "note"] = (
        "no threshold (recorded pass=True in the original summary); "
        + summary.loc[no_threshold, "note"].fillna("").astype(str)
    ).str.rstrip("; ")
    coverage = pd.read_csv(OUTPUT_FILES["se"])
    estimator = pd.read_csv(OUTPUT_FILES["estimator"])

    fid = (
        estimator.groupby(["M", "nsamples", "estimator"])["fidelity_spearman"]
        .mean().unstack()
    )
    fid["difference"] = fid["consistent"] - fid["unbiased"]
    settings = "; ".join(
        f"M={M} n={n}: {r.consistent:.3f} vs {r.unbiased:.3f}"
        for (M, n), r in fid.iterrows()
    )
    rows = [{
        "check": "i",
        "criterion": "min over settings of mean fidelity (consistent - unbiased)",
        "threshold": 0.0,
        "value": float(fid["difference"].min()),
        "pass": bool(fid["difference"].min() >= 0),
        "note": (
            "threshold added post hoc on 2026-09-29, after results were seen; "
            f"consistent vs unbiased fidelity: {settings}"
        ),
    }]

    series = []
    for (check, M), group in coverage.groupby(["check", "M"]):
        group = group.sort_values("nsamples")
        series.append(
            f"{check} M={M}: "
            + " -> ".join(f"{c:.3f}" for c in group["coverage_2se"])
            + f" (n={'/'.join(map(str, group['nsamples']))})"
        )
    ecg = coverage[coverage["check"] != "forda"]
    top = ecg.groupby(["check", "M"])["nsamples"].transform("max") == ecg["nsamples"]
    rows.append({
        "check": "e",
        "criterion": "NOTE (not graded): coverage declines with budget in every series",
        "threshold": np.nan,
        "value": np.nan,
        "pass": None,
        "note": (
            "All rows are within 0.90-0.98, but coverage falls as nsamples grows: "
            + "; ".join(series)
            + ". At the highest ECG200 budgets coverage is "
            f"{ecg[top]['coverage_2se'].min():.3f}-{ecg[top]['coverage_2se'].max():.3f}, near or "
            "slightly below the nominal 0.954 for +/-2 SE. The decline persists with the "
            "reference SE added, so reference noise alone does not explain it; the "
            "estimator's O(1/n) bias would predict the opposite trend. Most consistent "
            "reading: the jackknife SE is conservative at low budgets and approaches "
            "nominal coverage. Untested above n=5000 on ECG200 (FordA n=2000 is "
            "confounded by LARS-zeroed reference blocks), so a continued decline below "
            "nominal at higher budgets is not ruled out."
        ),
    })

    annotated = pd.concat([summary, pd.DataFrame(rows)], ignore_index=True)
    annotated.to_csv(ANNOTATED_FILE, index=False)

    graded = annotated[annotated["pass"].notna()]
    print(f"Graded rows: {len(graded)}, passed: {int(graded['pass'].astype(bool).sum())}")
    print(f"Checks graded: {sorted(graded['check'].unique())}")
    with pd.option_context("display.width", 250, "display.max_colwidth", 400):
        print(annotated.tail(len(rows)).to_string(index=False))
    print(f"\nSaved: {ANNOTATED_FILE}")


if __name__ == "__main__":
    main()
