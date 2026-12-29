# MarketPulse

**NIFTY 50 (`^NSEI`) Market Regime Detection & Markov Transition Forecasting**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-22c55e?style=for-the-badge&logo=github)](https://priyanshisharma11.github.io/Market-Pulse/)
[![Deploy on Streamlit](https://img.shields.io/badge/Deploy%20on-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://share.streamlit.io/deploy?repository=priyanshisharma11/Market-Pulse&branch=main&mainModule=app.py)
[![Deploy Workflow](https://github.com/priyanshisharma11/Market-Pulse/actions/workflows/deploy.yml/badge.svg)](https://github.com/priyanshisharma11/Market-Pulse/actions/workflows/deploy.yml)

> **Live Demo (GitHub Pages):** [https://priyanshisharma11.github.io/Market-Pulse/](https://priyanshisharma11.github.io/Market-Pulse/)  
> **Streamlit Cloud App:** [One-click deploy `app.py` on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=priyanshisharma11/Market-Pulse&branch=main&mainModule=app.py)

MarketPulse is an end-to-end quantitative machine learning project and interactive web terminal that identifies hidden equity market regimes across 11+ years of daily NIFTY 50 history (`2015-03-17` to `2026-12-28`, `2,873` trading sessions) using **K-Means**, **Gaussian Mixture Models (GMM)**, and **Gaussian Hidden Markov Models (HMM)**.

---

## Highlights & Interactive Frontend

The React + TypeScript + Vite + Tailwind CSS dashboard inside [`frontend/`](frontend/) replaces static multi-megabyte HTML exports with a fast, responsive, zero-backend web terminal:

- **Overview Terminal:** Interactive hi-DPI Canvas price & regime timeline across `2,873` trading days with model switcher (`HMM` / `GMM` / `K-Means`), timeframe selector (`6M` / `1Y` / `3Y` / `5Y` / `ALL`), `SMA 20` / `SMA 50` overlays, out-of-sample split shading, drawdown sub-pane, and clickable historical stress events (`COVID-19 Volatility Shock`, `2022 Global Tightening`, `2024 Election Volatility`, record highs).
- **HMM Horizon Simulator:** Exact discrete-time Markov chain forecasting ($\pi_{t+h} = \pi_t A^h$) computed live in the browser for horizons `h = 1..60` trading days, custom initial state sliders, transition probability matrix heatmap (probabilities and observed counts), expected regime durations $E[T] = 1/(1 - A_{ii})$, stationary equilibrium $\pi_\infty$, and causal forward-algorithm probability timelines.
- **Model Comparison & Evaluation:** Out-of-sample test metrics (`575` unseen trading days after `2024-08-30`), cross-model agreement rates, interactive Canvas cluster scatter explorer across any pair of engineered features, and responsive regime profile statistics.
- **Indicators & EDA:** Rolling 20-day annualized volatility, Wilder RSI (14) with 70/30 bands, 20-day momentum, daily return histogram, Pearson correlation heatmap, and pipeline architecture overview.
- **Data Explorer:** Searchable, filterable, paginated table of all `2,873` trading days with one-click CSV export and Dark / Light theme support.

---

## Key Empirical Results

Chronological 80/20 split: **2,298 training observations** (scalers & models fit exclusively on train) and **575 out-of-sample test observations** starting `2024-08-30`.

| Model | Test Silhouette | Test Log Score | Strength |
| :--- | :---: | :---: | :--- |
| **K-Means** (`k=4`) | **0.2841** | — | Hard geometric separation |
| **GMM** (`k=4`, full cov.) | 0.1292 | -3.9534 | Soft elliptical clustering |
| **Gaussian HMM** (`k=4`, full cov.) | — | **-3.1835** | **+0.77 nats/day** over GMM via temporal persistence |

### HMM Transition Matrix (Learned Persistence)

| From \ To | Bullish | Bearish | Sideways | High Volatility | Expected Duration |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bullish** | **95.48%** | 2.07% | 2.27% | 0.18% | 22.1 days |
| **Bearish** | 3.57% | **95.36%** | 0.43% | 0.64% | 21.6 days |
| **Sideways** | 0.27% | 1.73% | **97.99%** | 0.00% | 49.9 days |
| **High Volatility** | 6.37% | 0.00% | 0.00% | **93.63%** | 15.7 days |

Stationary equilibrium: `Bullish 29.4%` · `Bearish 27.7%` · `Sideways 39.2%` · `High Volatility 3.7%`.

---

## Repository Structure

```text
Market-Pulse/
├── app.py                           # Interactive Streamlit + Plotly dashboard
├── .streamlit/config.toml           # Dark quant-terminal theme for Streamlit
├── .github/workflows/deploy.yml     # Automated GitHub Pages CI/CD deployment
├── data/
│   ├── raw/nifty50.csv              # Daily OHLCV NIFTY 50 source data
│   └── processed/                   # Engineered features & model predictions
├── preprocessing/
│   ├── eda.py                       # Exploratory data analysis plots
│   └── feature_engineering.py       # Returns, volatility, momentum, SMA, RSI(14)
├── models/
│   ├── kmeans_model.py              # K-Means clustering model
│   ├── gmm_model.py                 # Gaussian Mixture Model
│   └── hmm_model.py                 # 4-state Gaussian HMM + causal filtering
├── prediction/
│   └── transition_forecast.py       # Multi-horizon Markov probability forecast
├── evaluation/
│   ├── evaluate_models.py           # Out-of-sample silhouette & predictive log score
│   └── model_comparison.csv         # Summary evaluation table
├── scripts/
│   └── export_dashboard_data.py     # Exports compact verified JSON for frontend
├── visualization/                   # Standalone Plotly HTML visualizations
└── frontend/                        # React + TypeScript + Vite + Tailwind dashboard
    ├── public/data/                 # Verified JSON bundles (summary, timeseries, annual)
    └── src/
        ├── components/              # High-FPS Canvas charts, KPI cards, badges
        ├── lib/                     # Formatting & live Markov chain math utilities
        └── views/                   # Overview, Forecast, Models, Indicators, Data
```

---

## Local Development

### 1. Run the Streamlit Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Run the React Frontend

```bash
cd frontend
npm install
npm run dev
```

To build the production bundle:

```bash
npm run build
npm run preview
```

### 3. Re-export Verified Dashboard Data

After re-running any Python model scripts, refresh the compact JSON datasets consumed by the frontend:

```bash
python scripts/export_dashboard_data.py
```

The exporter verifies alignment across K-Means, GMM, and HMM CSVs and checks that the decoded HMM transition matrix reproduces `data/processed/transition_forecast.csv` within `< 1e-9` before writing `frontend/public/data/*.json`.

### 4. Re-run the ML Pipeline (Optional)

```bash
pip install -r requirements.txt
python preprocessing/feature_engineering.py
python models/kmeans_model.py
python models/gmm_model.py
python models/hmm_model.py
python prediction/transition_forecast.py
python evaluation/evaluate_models.py
python scripts/export_dashboard_data.py
```

---

## Deployment

### Option A: Streamlit Community Cloud (Recommended for `app.py`)

1. Open the pre-filled deploy link: [Deploy MarketPulse on Streamlit Cloud](https://share.streamlit.io/deploy?repository=priyanshisharma11/Market-Pulse&branch=main&mainModule=app.py) (sign in with GitHub if prompted).
2. Confirm settings:
   - **Repository:** `priyanshisharma11/Market-Pulse`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.11` or `3.12` (recommended for prebuilt wheels).
3. Click **Deploy!**. Once live, replace the Streamlit link at the top of this README with your generated `https://<app-name>.streamlit.app` URL.

### Option B: GitHub Pages (React Frontend)

This repository also includes [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml), which automatically builds `frontend/` and publishes `frontend/dist` to **GitHub Pages** on every push to `main`.

To activate GitHub Pages on the repository (one-time step by an admin if not already enabled):
1. Open [Settings → Pages](https://github.com/priyanshisharma11/Market-Pulse/settings/pages) in the GitHub repository.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. The live site will publish at [https://priyanshisharma11.github.io/Market-Pulse/](https://priyanshisharma11.github.io/Market-Pulse/).
