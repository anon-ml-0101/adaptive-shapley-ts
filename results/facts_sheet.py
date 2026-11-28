import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
means = pd.read_csv("results/paper_means.csv")
print("== paper_means.csv columns:", list(means.columns))
for ds, g in means.groupby("dataset"):
    print(f"\n=== {ds} ===")
    t = g.pivot_table(index=["method", "metric"], columns="multiplier", values="mean").round(3)
    print(t.to_string())
try:
    diff = pd.read_csv("results/paper_differences.csv")
    print("\n=== paired differences (adaptive minus baseline) ===")
    print(diff.round(3).to_string(index=False))
except FileNotFoundError:
    print("paper_differences.csv missing")
for f in ("kscaled_pooled.csv", "ksweep_pooled.csv", "wafer_calibration.csv", "ecg200_calibration.csv"):
    try:
        d = pd.read_csv(f"results/{f}"); print(f"\n=== {f} ===\n{d.round(4).to_string(index=False)}")
    except FileNotFoundError:
        print(f"\n(missing {f})")
