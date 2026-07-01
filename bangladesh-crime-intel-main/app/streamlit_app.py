# app/streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import json
import pydeck as pdk
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime


st.set_page_config(page_title="Crime Pattern Intelligence – Bangladesh", page_icon="🛡️", layout="wide")
st.title("🛡️ Crime Pattern Intelligence – Bangladesh")

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "bundle.pkl"

# ============================ Utils to load packaged bundle ====================
@st.cache_resource
def load_packaged_bundle():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None

# ============================ In-app training helpers ==========================
def plot_forecast_bars(mean, ci, horizon, title="Forecast — Next Months (80% Prediction Intervals)"):
    ci80 = ci  
    start = pd.Timestamp(datetime.utcnow().year, datetime.utcnow().month, 1) + pd.offsets.MonthBegin(1)
    months = pd.date_range(start=start, periods=horizon, freq='MS')
    labels = [d.strftime('%b %Y') for d in months]

    m = mean.values
    low = ci80.iloc[:, 0].values
    high = ci80.iloc[:, 1].values
    yerr = [m - low, high - m]

    fig, ax = plt.subplots(figsize=(9.5, 6))
    bars = ax.bar(range(horizon), m, yerr=yerr, capsize=4, color='#d62728', edgecolor='black', linewidth=0.6)
    ax.set_xticks(range(horizon))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Expected Incidents')
    ax.set_title(title, pad=10)
    ax.grid(axis='y', linestyle=':', alpha=0.4)
    plt.tight_layout()
    return fig

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    return df

def _load_df_for_build(file) -> pd.DataFrame:
    try:
        df = pd.read_csv(file)
    except Exception:
        file.seek(0)
        df = pd.read_csv(file, sep=';')
    return _normalize_columns(df)

def _monthly_counts(df: pd.DataFrame, month_col: str, region_col: str | None, per_region: bool) -> pd.DataFrame:
    keys = ['year', month_col] if not per_region else ['year', month_col, region_col]
    g = df.groupby(keys, dropna=False)['count'].sum().reset_index()
    return g.rename(columns={month_col: 'month', 'count': 'incidents'})

def _weekday_part_counts(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(['incident_weekday', 'part_of_the_day'], dropna=False)['count'].sum().reset_index()
    return g.rename(columns={'count': 'incidents'})

def _derive_time_region(df: pd.DataFrame):
    if 'date' in df.columns:
        date_s = pd.to_datetime(df['date'], errors='coerce')
    else:
        date_s = pd.Series(pd.NaT, index=df.index, dtype='datetime64[ns]')

    if 'count' not in df.columns:
        df['count'] = 1

    if 'incident_month' in df.columns:
        month_col = 'incident_month'
    elif 'month' in df.columns:
        month_col = 'month'
    else:
        derived_month = date_s.dt.month
        if derived_month.isna().all():
            derived_month = pd.Series(1, index=df.index, dtype='int64')
        else:
            derived_month = derived_month.fillna(1).astype(int)
        df['incident_month'] = derived_month
        month_col = 'incident_month'

    if 'year' not in df.columns:
        derived_year = date_s.dt.year
        if derived_year.isna().all():
            derived_year = pd.Series(2020, index=df.index, dtype='int64')
        else:
            derived_year = derived_year.fillna(derived_year.dropna().median()).astype(int)
        df['year'] = derived_year

    region_col = None
    for cand in ['incident_district', 'district', 'incident_place', 'place', 'incident_division', 'division']:
        if cand in df.columns:
            region_col = cand
            break
    if region_col is None:
        df['incident_district'] = 'dhaka'
        region_col = 'incident_district'

    if 'incident_weekday' not in df.columns:
        if date_s.notna().any():
            df['incident_weekday'] = date_s.dt.day_name().str.lower().fillna('unknown')
        else:
            df['incident_weekday'] = 'unknown'
    if 'part_of_the_day' not in df.columns:
        if 'hour' in df.columns:
            h = pd.to_numeric(df['hour'], errors='coerce')
            bins = [-1, 5, 11, 17, 21, 24]
            labels = ['night', 'morning', 'afternoon', 'evening', 'night']
            df['part_of_the_day'] = pd.cut(h, bins=bins, labels=labels, include_lowest=True).astype(str).fillna('unknown')
        else:
            df['part_of_the_day'] = 'unknown'

    return df, month_col, region_col

def _fit_sarimax(series: pd.Series):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    try:
        model = SARIMAX(series, order=(1,0,1), seasonal_order=(1,0,1,12),
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        return res
    except Exception:
        model = SARIMAX(series, order=(1,0,0), seasonal_order=(0,0,0,12),
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False)

def _build_hotspot_model(reg_df: pd.DataFrame, region_col: str):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    df = reg_df.copy().sort_values([region_col, 'year', 'month'])
    df['lag1']  = df.groupby(region_col)['incidents'].shift(1).fillna(0)
    df['roll3'] = df.groupby(region_col)['incidents'].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df['target_next'] = df.groupby(region_col)['incidents'].shift(-1).fillna(df['incidents'])

    X = df[['month', 'lag1', 'roll3', region_col]].copy()
    y = df['target_next'].values

    ct = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), [region_col, 'month'])],
                           remainder='passthrough')
    model = Pipeline([('prep', ct), ('gbr', GradientBoostingRegressor(random_state=42))])
    model.fit(X, y)
    return model

def _build_bundle_from_df(df: pd.DataFrame, horizon: int = 6):
    df, month_col, region_col = _derive_time_region(df)

    nat = _monthly_counts(df, month_col, region_col, per_region=False)
    nat['date'] = pd.to_datetime(nat['year'].astype(str) + '-' + nat['month'].astype(str) + '-01')
    nat = nat.sort_values('date')
    nat_series = nat.set_index('date')['incidents'].asfreq('MS').fillna(0)
    nat_model  = _fit_sarimax(nat_series)

    reg = _monthly_counts(df, month_col, region_col, per_region=True)
    reg['date'] = pd.to_datetime(reg['year'].astype(str) + '-' + reg['month'].astype(str) + '-01')
    reg = reg.sort_values('date')
    models_by_region = {}
    for region, g in reg.groupby(region_col):
        s = g.set_index('date')['incidents'].asfreq('MS').fillna(0)
        if s.sum() == 0 or len(s) < 6:
            continue
        models_by_region[region] = _fit_sarimax(s)

    shift = _weekday_part_counts(df)
    hotspot_model = _build_hotspot_model(reg[['year','month',region_col,'incidents']].copy(), region_col)

    # simple monthly seasonality index
    nat['cal_month'] = nat['month'].astype(int)
    seas = nat.groupby('cal_month')['incidents'].mean()
    seas = (seas / seas.mean()).to_dict() if seas.mean() != 0 else {}

    return {
        'meta': {'month_col': month_col, 'region_col': region_col},
        'horizon_default': horizon,
        'nat_model': nat_model,
        'models_by_region': models_by_region,
        'shift_table': shift,
        'hotspot_model': hotspot_model,
        'regions': sorted(reg[region_col].dropna().unique().tolist()),
        'seasonality_index': seas
    }

# ============================== Data source picker =============================
st.sidebar.header("Data Source")
source = st.sidebar.radio("Choose the data source:", ["Packaged model (bundle.pkl)", "Upload CSV (session)"], index=0)

if source == "Upload CSV (session)":
    st.sidebar.write("Upload a Bangladesh crime CSV. The app will build a temporary model in memory.")
    upl = st.sidebar.file_uploader("Choose CSV", type=["csv"])
    horizon_upl = st.sidebar.slider("Horizon (months) for this session model", 1, 12, 6)
    if upl is not None and st.sidebar.button("🔧 Build session model"):
        df_upl = _load_df_for_build(upl)
        try:
            bundle = _build_bundle_from_df(df_upl, horizon=horizon_upl)
            st.session_state['bundle'] = bundle
            st.sidebar.success("Session model built from uploaded CSV.")
        except Exception as e:
            st.sidebar.error(f"Failed to build model from CSV: {e}")

packaged = load_packaged_bundle()
art = st.session_state.get('bundle') or packaged
if art is None:
    st.error("No data source available. Upload a CSV (left sidebar) or place a trained bundle at models/bundle.pkl.")
    st.stop()

meta = art['meta']
regions = art['regions']
seasonality_index = art.get('seasonality_index', {})

# ================================ Common helpers ===============================
def forecast_from_model(res, steps):
    pred = res.get_forecast(steps=steps)
    mean = pred.predicted_mean
    ci = pred.conf_int(alpha=0.05)
    return mean, ci

def plot_with_ci(x, mean, low, high, title):
    fig, ax = plt.subplots()
    ax.plot(x, mean, marker='o')
    ax.fill_between(x, low, high, alpha=0.2)
    ax.set_xlabel("Month ahead")
    ax.set_ylabel("Predicted incidents")
    ax.set_title(title)
    st.pyplot(fig)

def top_shift_notes(shift_df: pd.DataFrame, k: int = 3) -> list:
    s = shift_df.copy()
    total = s['incidents'].sum()
    s['share'] = s['incidents'] / total if total > 0 else 0
    s = s.sort_values('share', ascending=False).head(k)
    return [f"{r['incident_weekday']} × {r['part_of_the_day']} (~{r['share']:.1%})" for _, r in s.iterrows()]

def adaptivity_note(month_num: int) -> str:
    if not seasonality_index:
        return "Model adapts seasonality/trends when data available."
    idx = seasonality_index.get(int(month_num), 1.0)
    if idx >= 1.15:
        return "Seasonality: historical high season for this month."
    elif idx <= 0.85:
        return "Seasonality: historical low season for this month."
    return "Seasonality near baseline."

# ============================== Sidebar: GeoJSON ===============================
st.sidebar.header("Geo Map")
st.sidebar.write("Upload **GeoJSON** distrik Bangladesh untuk choropleth:")
geo_file = st.sidebar.file_uploader("GeoJSON file", type=["geojson", "json"], key="geojson_file")
geojson = None
geo_props = []
if geo_file is not None:
    try:
        geojson = json.load(geo_file)
        if isinstance(geojson, dict) and 'features' in geojson and len(geojson['features']) > 0:
            # collect property keys from first few features
            for f in geojson['features'][:5]:
                if 'properties' in f and isinstance(f['properties'], dict):
                    for k in f['properties'].keys():
                        if k not in geo_props:
                            geo_props.append(k)
    except Exception as e:
        st.sidebar.error(f"Invalid GeoJSON: {e}")

# ================================== TABS ======================================
tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload CSV / Session Data",
    "📈 Monthly Forecast",
    "🕒 Shift Planner",
    "🗺️ Hotspots (Next Month)",
    "📥 Batch Forecast & Recos (CSV)",
    "🗺️ Geo Hotspot Map"             # <— NEW
])

# ------------------------------ Upload / Session ------------------------------
with tab0:
    st.subheader("Upload a CSV to build a session model")
    st.write("""
Use the left sidebar ➜ **Upload CSV (session)** and click **Build session model**.  
This lets you forecast and score hotspots using your uploaded data **without retraining on disk**.
""")
    if 'bundle' in st.session_state:
        st.success("Session model is active. All tabs use the uploaded CSV.")
        st.json({
            "region_col": meta.get("region_col"),
            "horizon_default": art.get("horizon_default", 6),
            "num_regions": len(regions)
        })
    else:
        st.info("Currently using the packaged model (bundle.pkl). Upload to override for this session.")

# ------------------------------ Monthly Forecast ------------------------------
with tab1:
    st.subheader("Forecast monthly incidents (bar) with 80% intervals")
    c1, c2 = st.columns(2)
    with c1:
        scope = st.selectbox("Scope", ["National"] + regions)
    with c2:
        horizon = st.slider("Forecast horizon (months)", 1, 12, value=art.get('horizon_default', 6))

    if st.button("Run Forecast"):
        res = art['nat_model'] if scope == "National" else art['models_by_region'].get(scope, art['nat_model'])
        # penting: minta CI 80% (alpha=0.20)
        pred = res.get_forecast(steps=horizon)
        mean = pred.predicted_mean
        ci80 = pred.conf_int(alpha=0.20)

        st.success("Forecast complete.")
        fig = plot_forecast_bars(mean, ci80, horizon, title=f"Forecast — Next {horizon} Months (80% Prediction Intervals)")
        st.pyplot(fig)

        # rekomendasi singkat (berdasarkan puncak mean)
        peak_idx = int(mean.values.argmax()) + 1
        st.markdown(
            f"**Recommendation:** siapkan resource ekstra di bulan ke-**{peak_idx}** "
            f"(puncak beban forecast). Gunakan interval 80% untuk menyusun buffer."
        )


# ------------------------------ Shift Planner ---------------------------------
with tab2:
    st.subheader("Estimate load by weekday × part-of-day")
    shift = art['shift_table'].copy()
    total = shift['incidents'].sum()
    shift['share'] = shift['incidents'] / total if total > 0 else 0
    pt = shift.pivot(index='incident_weekday', columns='part_of_the_day', values='share').fillna(0)
    st.write("Distribution of incidents (probability):")
    st.dataframe(pt.style.format("{:.2%}"))

    st.download_button(
        "⬇️ Download weekday × part-of-day (CSV)",
        data=pt.reset_index().to_csv(index=False),
        file_name="shift_weekday_partofday.csv",
        mime="text/csv"
    )

    top_pairs = top_shift_notes(shift, k=4)
    st.subheader("📌 Recommendations")
    for txt in top_pairs:
        st.write(f"- **{txt}**")

# ------------------------------ Hotspots (Next Month) -------------------------
with tab3:
    st.subheader("Predict next-month hotspots (district/place level)")
    k = st.slider("Top-K areas to prioritize", 3, 20, value=10)
    next_m = (datetime.utcnow().month % 12) + 1
    model = art['hotspot_model']
    regname = meta['region_col']
    regions_list = regions if regions else ["dhaka"]

    X = pd.DataFrame({regname: regions_list, 'month': next_m, 'lag1': 0.0, 'roll3': 0.0})
    preds = model.predict(X)
    df = pd.DataFrame({regname: regions_list, 'score_next_month': preds})
    df = df.sort_values('score_next_month', ascending=False).reset_index(drop=True)
    st.write("Top-K areas by predicted incidents (proxy for risk):")
    st.dataframe(df.head(k))

    st.download_button(
        "⬇️ Download hotspots (CSV)",
        data=df.to_csv(index=False),
        file_name="hotspots_next_month.csv",
        mime="text/csv"
    )

    st.subheader("📌 Route Prioritization")
    st.write(f"Prioritize patrols for the **Top-{k}** areas above. Optimize routes to visit them first.")
    st.caption("Model: GradientBoostingRegressor with spatio-temporal features (month, simple lags).")

# ------------------------------ Batch Forecast & Recos ------------------------
with tab4:
    st.subheader("Batch Forecast → Recommendations only (CSV)")
    st.write("Upload CSV skenario dan dapatkan **satu kolom teks rekomendasi** per baris (tanpa tabel angka).")

    csv_up = st.file_uploader("Upload scenarios CSV", type=["csv"], key="batch_csv_onlyrec")
    if csv_up is not None:
        try:
            df_scen = pd.read_csv(csv_up)
        except Exception:
            csv_up.seek(0)
            df_scen = pd.read_csv(csv_up, sep=';')
        df_scen = _normalize_columns(df_scen)

# Pastikan kolom region tersedia & unik
        reg_col_name = meta.get('region_col')
        if reg_col_name not in df_scen.columns:
            for alt in ['region','district','place','incident_district','incident_place','division','incident_division']:
                if alt in df_scen.columns:
                    df_scen[reg_col_name] = df_scen[alt]
                    break
                
        if reg_col_name in df_scen.columns:
            before = len(df_scen)
            df_scen = df_scen.drop_duplicates(subset=[reg_col_name])
            after = len(df_scen)
            if before != after:
                st.info(f"Removed {before - after} duplicate region(s) based on '{reg_col_name}'.")

        if 'month_ahead' not in df_scen.columns:
            df_scen['month_ahead'] = 1
        df_scen['month_ahead'] = pd.to_numeric(df_scen['month_ahead'], errors='coerce').fillna(1).clip(1,12).astype(int)

        if reg_col_name not in df_scen.columns:
            st.error(f"Missing region column. Provide `{reg_col_name}` or an alias.")
        else:
            out_rows = []
            shift = art['shift_table'].copy()
            # ambil dua window puncak untuk dimasukkan ke teks rekomendasi
            def _top_shift(k=2):
                s = shift.copy()
                tot = s['incidents'].sum()
                s['share'] = s['incidents']/tot if tot>0 else 0
                s = s.sort_values('share', ascending=False).head(k)
                return [f"{r['incident_weekday']} × {r['part_of_the_day']}" for _, r in s.iterrows()]
            shift_top2 = _top_shift(2)

            for _, r in df_scen.iterrows():
                region = str(r.get(reg_col_name, "") or "").strip()
                steps = int(r['month_ahead'])
                model_used = art['models_by_region'].get(region, art['nat_model'])
                pred = model_used.get_forecast(steps=steps)
                mean_last = float(pred.predicted_mean.values[-1])
                ci80_last = pred.conf_int(alpha=0.20).iloc[-1]
                low, high = float(ci80_last.iloc[0]), float(ci80_last.iloc[1])

                curr_m = datetime.utcnow().month
                cal_month = ((curr_m - 1 + steps) % 12) + 1

                # rakit RECOMMENDATION string — gabungkan Goal/Granularity/Uncertainty/Adaptivity menjadi 1 paragraf
                season_note = adaptivity_note(cal_month)
                reco = (
                    f"[Goal] Fokus untuk **{region or 'National'}** bulan **{cal_month}**; "
                    f"rencanakan personel & anggaran sesuai beban.\n"
                    f"[Granularity] Target **{region or 'National'} × bulan {cal_month}**; "
                    f"prioritaskan titik rawan historis.\n"
                    f"[Uncertainty] Gunakan rentang **80% PI ~ {low:.0f}–{high:.0f}** sebagai buffer; "
                    f"siapkan kontinjensi jika realisasi > batas atas.\n"
                    f"[Adaptivity] {season_note}\n"
                    f"Action: tambah patroli pada **{', '.join(shift_top2)}**, "
                    f"operasi terarah di hotspot, koordinasi CCTV & komunitas, dan review mingguan berbasis data."
                )

                out_rows.append({
                    reg_col_name: region or "National",
                    "month_ahead": steps,
                    "RECOMMENDATION": reco,
                    "note": r.get("note","")
                })

            df_out = pd.DataFrame(out_rows)
            st.success("Recommendations generated.")
            st.dataframe(df_out[[reg_col_name, "month_ahead", "RECOMMENDATION", "note"]], use_container_width=True)
            st.download_button(
                "⬇️ Download recommendations (CSV)",
                data=df_out.to_csv(index=False),
                file_name="batch_recommendations_only.csv",
                mime="text/csv"
            )

# ------------------------------ Geo Hotspot Map (NEW) -------------------------
with tab5:
    st.subheader("Geo Hotspot Map — Next Month Risk (Choropleth)")
    st.write("""
Upload a **GeoJSON** of Bangladesh districts (sidebar).  
The app will predict next-month scores per region and visualize them on the map.
""")

    if geojson is None:
        st.info("Upload a GeoJSON first (left sidebar).")
    else:
        # Let user choose which GeoJSON property matches our region names
        default_prop = None
        # guess some common keys
        for k in ['name', 'NAME', 'ADM2_EN', 'district', 'District', 'adm2_en', 'DIST_NAME', 'Upazila', 'upazila']:
            if k in geo_props:
                default_prop = k; break
        prop_key = st.selectbox("GeoJSON property to match with region column",
                                options=geo_props, index=(geo_props.index(default_prop) if default_prop in geo_props else 0))
        st.caption(f"Model region column: **{meta.get('region_col')}**. The app will match your regions to GeoJSON property **{prop_key}**.")

        # Build next-month scores (same as Hotspots tab)
        next_m = (datetime.utcnow().month % 12) + 1
        regname = meta['region_col']
        regions_list = regions if regions else ["dhaka"]
        X = pd.DataFrame({regname: regions_list, 'month': next_m, 'lag1': 0.0, 'roll3': 0.0})
        preds = art['hotspot_model'].predict(X)
        score_df = pd.DataFrame({regname: regions_list, 'score_next_month': preds})

        # Normalize names for matching
        def _norm(s):
            return str(s).strip().lower()

        # Build a lookup from normalized region -> score
        lut = { _norm(r): float(v) for r, v in zip(score_df[regname], score_df['score_next_month']) }
        scores = []
        # Attach score into GeoJSON properties; track min/max for color scale
        smin, smax = None, None
        for feat in geojson.get('features', []):
            props = feat.get('properties', {})
            gname = props.get(prop_key, "")
            score = lut.get(_norm(gname), None)
            props['_score'] = score
            feat['properties'] = props
            if score is not None:
                scores.append(score)
                smin = score if smin is None else min(smin, score)
                smax = score if smax is None else max(smax, score)

        if not scores:
            st.warning("No region names matched. Try a different property, or make sure your CSV region names match the GeoJSON.")
        else:
            # Normalize to 0..1 for color
            rng = max(1e-9, (smax - smin))
            for feat in geojson['features']:
                sc = feat['properties'].get('_score', None)
                if sc is None:
                    feat['properties']['_score_norm'] = 0.0
                else:
                    feat['properties']['_score_norm'] = float((sc - smin) / rng)

            # Color function: green -> yellow -> red based on score
            layer = pdk.Layer(
                "GeoJsonLayer",
                data=geojson,
                pickable=True,
                stroked=True,
                filled=True,
                extruded=False,
                get_fill_color="""
                    [
                      255 * properties._score_norm,
                      255 * (1 - properties._score_norm),
                      0,
                      160
                    ]
                """,
                get_line_color=[80, 80, 80],
                line_width_min_pixels=1,
            )

            # Center over Bangladesh
            view_state = pdk.ViewState(latitude=23.685, longitude=90.356, zoom=5.5)
            tooltip = {
                "html": "<b>{"+prop_key+"}</b><br/>Score: {properties._score} <br/>Norm: {properties._score_norm}",
                "style": {"backgroundColor": "steelblue", "color": "white"}
            }
            deck = pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip)
            st.pydeck_chart(deck)

            # Simple legend
            st.markdown("""
**Legend:**  
- 🟥 Higher risk (score high)  
- 🟨 Medium risk  
- 🟩 Lower risk
""")

            # Download colored scores
            out_df = score_df.sort_values('score_next_month', ascending=False)
            st.download_button("⬇️ Download region scores (CSV)",
                               data=out_df.to_csv(index=False),
                               file_name="region_scores_next_month.csv",
                               mime="text/csv")
