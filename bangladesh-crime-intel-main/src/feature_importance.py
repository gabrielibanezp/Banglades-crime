import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance

def prepare():
    df = pd.read_csv("data/raw/bangladesh_crime.csv")
    df.columns = (df.columns.str.lower()
                  .str.replace(" ", "_").str.replace("-", "_"))
    df["month"] = pd.to_numeric(df["incident_month"], errors="coerce").astype("Int64")
    df["district"] = df["incident_district"].astype(str).str.strip().str.lower()
    df["year"] = 2020

    agg = (df.groupby(["year","month","district"], as_index=False)
             .size().rename(columns={"size":"incidents"}))
    agg = agg.sort_values(["district","year","month"]).reset_index(drop=True)

    g = agg.groupby("district")["incidents"]
    agg["lag1"] = g.shift(1)
    agg["rolling3"] = g.shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    agg["year_sin"] = np.sin(2*np.pi*agg["month"]/12)
    agg["year_cos"] = np.cos(2*np.pi*agg["month"]/12)
    agg = agg.dropna(subset=["lag1"]).reset_index(drop=True)
    agg["rolling3"] = agg["rolling3"].fillna(0.0)

    X = agg[["month","year","lag1","rolling3","year_sin","year_cos"]]
    y = agg["incidents"]
    return X, y

if __name__ == "__main__":
    X, y = prepare()
    model = GradientBoostingRegressor(random_state=42).fit(X, y)

    # Model-based
    imp = model.feature_importances_
    labels = X.columns.tolist()
    order = np.argsort(imp)
    plt.figure(figsize=(8,5))
    plt.barh(np.array(labels)[order], imp[order])
    plt.title("Feature Importance — Gradient Boosting")
    plt.xlabel("Relative importance")
    plt.tight_layout()
    plt.savefig("data/feature_importance_model.png", dpi=220)

    # Permutation
    perm = permutation_importance(model, X, y, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=42)
    order2 = np.argsort(perm.importances_mean)
    plt.figure(figsize=(8,5))
    plt.barh(np.array(labels)[order2], perm.importances_mean[order2], xerr=perm.importances_std[order2])
    plt.title("Permutation Importance (↓ RMSE impact)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("data/feature_importance_permutation.png", dpi=220)

    print("✅ Saved: data/feature_importance_model.png & data/feature_importance_permutation.png")
