import argparse, joblib
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .prepare import load_bangladesh, monthly_counts, weekday_part_counts

def fit_sarimax(series:pd.Series):
    order=(1,0,1); sorder=(1,0,1,12)
    try:
        model = SARIMAX(series, order=order, seasonal_order=sorder,
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        return res
    except Exception:
        model = SARIMAX(series, order=(1,0,0), seasonal_order=(0,0,0,12),
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        return res

def build_hotspot_model(monthly_region:pd.DataFrame, meta:dict):
    df = monthly_region.copy()
    df = df.sort_values([meta['region_col'], 'year','month'])
    df['t'] = df['incidents']
    df['lag1'] = df.groupby(meta['region_col'])['incidents'].shift(1).fillna(0)
    df['roll3'] = df.groupby(meta['region_col'])['incidents'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df['target_next'] = df.groupby(meta['region_col'])['incidents'].shift(-1).fillna(df['incidents'])
    X = df[['month','lag1','roll3',meta['region_col']]].copy()
    y = df['target_next'].values
    ct = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), [meta['region_col'],'month'])],
                           remainder='passthrough')
    model = Pipeline([('prep', ct), ('gbr', GradientBoostingRegressor(random_state=42))])
    model.fit(X, y)
    return model

def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--horizon', type=int, default=6)
    ns = p.parse_args(args)

    df, meta = load_bangladesh(ns.input)

    nat = monthly_counts(df, meta, per_region=False)
    nat['date'] = pd.to_datetime(nat['year'].astype(str)+'-'+nat['month'].astype(str)+'-01')
    nat = nat.sort_values('date')
    nat_series = nat.set_index('date')['incidents'].asfreq('MS').fillna(0)
    nat_model = fit_sarimax(nat_series)

    reg = monthly_counts(df, meta, per_region=True)
    reg['date'] = pd.to_datetime(reg['year'].astype(str)+'-'+reg['month'].astype(str)+'-01')
    reg = reg.sort_values(['date'])
    models_by_region = {}
    for region, g in reg.groupby(meta['region_col']):
        s = g.set_index('date')['incidents'].asfreq('MS').fillna(0)
        if s.sum() == 0 or len(s) < 6:
            continue
        models_by_region[region] = fit_sarimax(s)

    shift = weekday_part_counts(df, meta)
    hotspot_model = build_hotspot_model(reg[['year','month',meta['region_col'],'incidents']].copy(), meta)

    artifact = {
        'meta': meta,
        'horizon_default': ns.horizon,
        'nat_model': nat_model,
        'models_by_region': models_by_region,
        'shift_table': shift,
        'hotspot_model': hotspot_model,
        'regions': sorted(reg[meta['region_col']].dropna().unique().tolist()),
    }
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ns.out)

if __name__ == '__main__':
    main()
