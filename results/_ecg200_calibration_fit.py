import pandas as pd
import numpy as np
import statsmodels.api as sm

df = pd.read_csv("results/ecg200_calibration.csv")
df["log_se2"] = np.log(df["mean_se2"])
df["log_M"] = np.log(df["M"])
df["log_n"] = np.log(df["nsamples"])

sample_dummies = pd.get_dummies(df["sample_index"], prefix="c", drop_first=True)
X = pd.concat([df[["log_M", "log_n"]], sample_dummies], axis=1).astype(float)
X = sm.add_constant(X)
y = df["log_se2"]

model = sm.OLS(y, X).fit()
gamma = model.params["log_M"]
beta = model.params["log_n"]
gamma_se = model.bse["log_M"]
beta_se = model.bse["log_n"]

print(f"gamma (M exponent)  = {gamma:.4f}  (SE {gamma_se:.4f})")
print(f"beta  (n exponent)  = {beta:.4f}  (SE {beta_se:.4f})")
print(f"R^2 = {model.rsquared:.4f}, n_obs = {len(df)}, n_samples = {df.sample_index.nunique()}")
print(f"\nFordA comparison: gamma=2.03, beta=-1.21")
