# 🛡️ Crime Pattern Intelligence — Bangladesh  
**Advanced Crime Forecasting & Decision Intelligence WebApp**  
Built with **Python + Streamlit + SARIMAX + Gradient Boosting + PyDeck Geo Map**

---

## 📌 Overview
**Crime Pattern Intelligence (Bangladesh)** is an interactive web application that uses **machine learning** and **spatio-temporal forecasting** to predict crime trends, hotspots, and optimal deployment strategies for law enforcement or community safety planning.

The model learns **seasonality, trends, and interactions** (e.g., district × time × risk patterns) from Bangladesh crime data and provides actionable intelligence.

---

## 🚀 Key Features

### 🧠 Machine Learning Core
- **SARIMAX forecasting** — Predict monthly crime incidents (national or per district) with **uncertainty intervals**.
- **Gradient Boosting hotspot model** — Identify next-month **Top-K risky areas** for patrol prioritization.
- **Spatio-temporal adaptivity** — Learns seasonal and district-level variations.

---

### 🖥️ Web Application (Streamlit)

#### 1. 📈 Monthly Forecast
- Choose **National** or **District** scope.
- Forecast **N months ahead** with 95% confidence intervals.
- Export results to CSV.

#### 2. 🕒 Shift Planner
- Analyze **weekday × part-of-day** probability distribution.
- Identify **peak risk windows** for scheduling.

#### 3. 🗺️ Hotspots (Next Month)
- Generate **Top-K highest risk** districts/places.
- Export hotspot data to CSV for field planning.

#### 4. 📥 Batch Forecast & Recommendations
- Upload a **CSV of scenarios** and get:
  - Predictions
  - Confidence intervals
  - **GOAL / GRANULARITY / UNCERTAINTY / ADAPTIVITY** recommendations
  - Action plans for each scenario

#### 5. 🗺️ Geo Hotspot Map (NEW)
- Upload **GeoJSON map of Bangladesh districts**
- Automatically visualize next-month risk via **Choropleth Map**
- Interactive tooltips, legend, and downloadable risk scores
- Built using **PyDeck + GeoJsonLayer**

---

## 🧩 Project Structure

bangladesh-crime-intel/
├── app/
│ └── streamlit_app.py # Main Streamlit webapp (all 6 tabs)
├── data/
│ └── raw/
│ └── bangladesh_crime.csv # Input dataset
├── models/
│ └── bundle.pkl # Trained model bundle (generated after training)
├── src/
│ ├── config.py
│ ├── prepare.py # Data preprocessing
│ └── train_bundle.py # Model training and bundling
├── reports/ # (Optional) for storing exported reports
├── requirements.txt
└── README.md


---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/bangladesh-crime-intel.git
cd bangladesh-crime-intel

# Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

🧮 Model Training

Train models (SARIMAX + hotspot ensemble):

  python -m src.train_bundle \
  --input "data/raw/bangladesh_crime.csv" \
  --out "models/bundle.pkl" \
  --horizon 6

This creates models/bundle.pkl, containing:
National & regional SARIMAX models
Shift pattern table
Gradient Boosting hotspot regressor
Seasonality index


🕹️ Run the Web App

Start the interactive Streamlit interface:
  streamlit run app/streamlit_app.py
Then open your browser at http://localhost:8501

📊 Using the Web App
🔹 Data Source

Choose between:
Packaged Model (bundle.pkl)
Upload CSV (session) — dynamically build model in memory

🔹 Upload CSV for Batch Forecast

| region     | month_ahead | note                    |
| ---------- | ----------- | ----------------------- |
| Dhaka      | 3           | Capital city projection |
| Chittagong | 2           | Port area               |


🧭 Methodology Summary

| Aspect              | Description                                                           |
| ------------------- | --------------------------------------------------------------------- |
| **Goal**            | Predict what will happen and recommend where/when to act.             |
| **Granularity**     | Fine spatio-temporal targets (district × month).                      |
| **Uncertainty**     | Forecast intervals (SARIMAX 95% CI).                                  |
| **Adaptivity**      | Learns seasonality and local interactions.                            |
| **When to Deploy**  | Weekday × part-of-day load scheduling.                                |
| **Hotspot Mapping** | Next-month risk prediction per district via spatio-temporal features. |


📦 Output Files

| File                           | Description                                            |
| ------------------------------ | ------------------------------------------------------ |
| `forecast_<region>.csv`        | Forecasted monthly crime counts with confidence bounds |
| `hotspots_next_month.csv`      | Top-K risk areas for next month                        |
| `batch_recommendations.csv`    | Batch predictions with recommendations                 |
| `region_scores_next_month.csv` | Risk scores for choropleth map                         |
# bangladesh-crime-intel
