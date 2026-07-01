# src/prepare.py
import pandas as pd
import numpy as np

def load_bangladesh(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

    # always build a Series for date (safe for .dt)
    if 'date' in df.columns:
        date_s = pd.to_datetime(df['date'], errors='coerce')
    else:
        date_s = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')

    # count proxy (1 per row if absent)
    if 'count' not in df.columns:
        df['count'] = 1

    # ---- month column
    if 'incident_month' in df.columns:
        mcol = 'incident_month'
    elif 'month' in df.columns:
        mcol = 'month'
    else:
        derived_month = date_s.dt.month
        if derived_month.isna().all():
            derived_month = pd.Series(1, index=df.index, dtype='int64')
        else:
            derived_month = derived_month.fillna(1).astype(int)
        df['incident_month'] = derived_month
        mcol = 'incident_month'

    # ---- year column
    if 'year' not in df.columns:
        derived_year = date_s.dt.year
        if derived_year.isna().all():
            derived_year = pd.Series(2020, index=df.index, dtype='int64')
        else:
            derived_year = derived_year.fillna(derived_year.dropna().median()).astype(int)
        df['year'] = derived_year

    # ---- region (district/place/division)
    region = None
    for cand in ['incident_district','district','incident_place','place','incident_division','division']:
        if cand in df.columns:
            region = cand
            break
    if region is None:
        df['incident_district'] = 'dhaka'
        region = 'incident_district'

    # ---- weekday & part of day
    if 'incident_weekday' not in df.columns:
        if date_s.notna().any():
            df['incident_weekday'] = date_s.dt.day_name().str.lower().fillna('unknown')
        else:
            df['incident_weekday'] = 'unknown'

    if 'part_of_the_day' not in df.columns:
        if 'hour' in df.columns:
            h = pd.to_numeric(df['hour'], errors='coerce')
            bins = [-1, 5, 11, 17, 21, 24]
            labels = ['night','morning','afternoon','evening','night']
            df['part_of_the_day'] = pd.cut(h, bins=bins, labels=labels, include_lowest=True).astype(str).fillna('unknown')
        else:
            df['part_of_the_day'] = 'unknown'

    return df, {'month_col': mcol, 'region_col': region}

def monthly_counts(df: pd.DataFrame, meta: dict, per_region: bool = False) -> pd.DataFrame:
    """Aggregate incidents per (year, month) and optionally per region."""
    keys = ['year', meta['month_col']]
    if per_region:
        keys = ['year', meta['month_col'], meta['region_col']]
    g = df.groupby(keys, dropna=False)['count'].sum().reset_index()
    g.rename(columns={meta['month_col']: 'month', 'count': 'incidents'}, inplace=True)
    return g

def weekday_part_counts(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Aggregate incidents per weekday × part_of_the_day."""
    g = df.groupby(['incident_weekday', 'part_of_the_day'], dropna=False)['count'].sum().reset_index()
    g.rename(columns={'count': 'incidents'}, inplace=True)
    return g
