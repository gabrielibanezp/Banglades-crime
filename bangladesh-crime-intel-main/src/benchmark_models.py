# src/benchmark_models.py
import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# relative import (pastikan src/__init__.py ada)
from .benchmark_prepare import prepare_data

# optional models
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

def evaluate(model, X_train, X_test, y_train, y_test, name):
    start = time.time()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    runtime = time.time() - start

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    return {"Model": name, "MAE": mae, "RMSE": rmse, "R²": r2, "Runtime (s)": runtime}

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, df_all = prepare_data()

    models = [
        (GradientBoostingRegressor(random_state=42), "Gradient Boosting"),
        (RandomForestRegressor(n_estimators=300, random_state=42), "Random Forest"),
    ]
    if HAS_XGB:
        models.append(
            (XGBRegressor(
                objective='reg:squarederror',
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42
            ), "XGBoost")
        )
    if HAS_LGBM:
        models.append(
            (LGBMRegressor(
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42
            ), "LightGBM")
        )

    results = []
    for m, name in models:
        print(f"Training {name}...")
        res = evaluate(m, X_train, X_test, y_train, y_test, name)
        results.append(res)

    df_results = pd.DataFrame(results).sort_values("RMSE")
    print("\n=== Benchmark Results (single-dataset) ===")
    print(df_results.to_string(index=False))

    # save
    out_path = "data/benchmark_results_single.csv"
    df_results.to_csv(out_path, index=False)
    print(f"\n✅ Saved: {out_path}")
