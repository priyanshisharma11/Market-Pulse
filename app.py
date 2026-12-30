"""MarketPulse — Interactive NIFTY 50 Market Regime Detection & Forecasting Dashboard.

Streamlit web application powered by the repository's precomputed K-Means, GMM,
and Gaussian HMM outputs and exact discrete-time Markov transition matrix.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import json
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MarketPulse — NIFTY 50 Regime Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "evaluation"
VIS_DIR = ROOT / "visualization"

FEATURES = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14",
]

FEATURE_LABELS = {
    "daily_return": "Daily Return",
    "volatility_20": "Volatility (20D Ann.)",
    "momentum_20": "Momentum (20D)",
    "price_sma20_ratio": "Price / SMA 20 Ratio",
    "rsi_14": "RSI (14)",
}

REGIME_COLORS = {
    "Bullish": "#22c55e",
    "Bearish": "#ef4444",
    "Weak / Bearish": "#f97316",
    "Sideways": "#38bdf8",
    "High Volatility": "#a855f7",
    "Extreme Bearish": "#e11d48",
}

KMEANS_NAMES = {
    0: "Bullish",
    1: "Bearish",
    2: "Sideways",
    3: "Extreme Bearish",
}

GMM_NAMES = {
    0: "Weak / Bearish",
    1: "Bullish",
    2: "Sideways",
    3: "Extreme Bearish",
}

st.markdown(
    """
<style>
  .block-container {
    padding-top: 3.15rem;
    padding-bottom: 2.25rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
    max-width: 1440px;
  }
  .mp-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem 1.25rem;
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  }
  .mp-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    min-width: 0;
  }
  .mp-title {
    font-size: 1.38rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f1f5f9;
    margin: 0;
    line-height: 1.2;
  }
  .mp-sub {
    font-size: 0.78rem;
    color: #8b9bb4;
    margin: 0.2rem 0 0 0;
    line-height: 1.35;
  }
  .mp-ticker {
    display: inline-block;
    background: rgba(56, 189, 248, 0.14);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 6px;
    padding: 0.1rem 0.45rem;
    font-size: 0.68rem;
    font-weight: 600;
    margin-left: 0.45rem;
    vertical-align: middle;
  }
  .mp-kpi {
    background: #111827;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.85rem 0.95rem 0.8rem 0.95rem;
    position: relative;
    overflow: hidden;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .mp-kpi-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
  }
  .mp-kpi-label {
    font-size: 0.66rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: #8b9bb4;
    line-height: 1.3;
    margin-bottom: 0.35rem;
  }
  .mp-kpi-valrow {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.15rem 0.45rem;
    min-width: 0;
  }
  .mp-kpi-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: clamp(1.05rem, 1.3vw, 1.28rem);
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
    word-break: break-word;
  }
  .mp-kpi-delta {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    font-weight: 600;
    white-space: nowrap;
    line-height: 1.2;
  }
  .mp-kpi-sub {
    font-size: 0.7rem;
    color: #8b9bb4;
    margin-top: 0.35rem;
    line-height: 1.35;
  }
  .mp-chart-head {
    margin: 0.2rem 0 0.15rem 0;
    line-height: 1.25;
  }
  .mp-chart-title {
    font-size: 0.92rem;
    font-weight: 650;
    color: #f1f5f9;
    margin: 0;
  }
  .mp-chart-sub {
    font-size: 0.73rem;
    color: #8b9bb4;
    margin: 0.15rem 0 0 0;
  }
  .mp-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 600;
    white-space: nowrap;
    line-height: 1.25;
  }
  .mp-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
  }
  .mp-banner {
    background: rgba(34, 197, 94, 0.07);
    border: 1px solid rgba(34, 197, 94, 0.28);
    border-radius: 12px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 1rem;
    line-height: 1.45;
  }
  .mp-card {
    background: #111827;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    margin-bottom: 0.65rem;
    line-height: 1.38;
  }
  .mp-horizon-card {
    background: #111827;
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.8rem 0.85rem;
    height: 100%;
  }
  .mp-horizon-highlight {
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 12px;
    padding: 0.8rem 0.85rem;
    height: 100%;
  }
  div[data-testid="stTabs"] button {
    font-size: 0.85rem;
    font-weight: 600;
    padding: 0.45rem 0.7rem;
  }
  div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.4rem;
    margin-bottom: 0.35rem;
  }
  div[data-testid="stSidebar"] {
    background-color: #0d1320;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
  }
  div[data-testid="stRadio"] > div {
    gap: 0.35rem 0.75rem;
    flex-wrap: wrap;
  }
  div[data-testid="stHorizontalBlock"] {
    align-items: stretch;
  }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading & statistical helpers (cached)
# ---------------------------------------------------------------------------
def _load_transition_matrix(state_labels: list[str]) -> tuple[np.ndarray, str]:
    """Load the exact 4x4 HMM transition matrix."""
    pkl_path = ROOT / "saved_models" / "hmm_model.pkl"
    if pkl_path.exists():
        import joblib

        saved = joblib.load(pkl_path)
        return np.asarray(saved["model"].transmat_, dtype=float), "saved_models/hmm_model.pkl"

    html_path = VIS_DIR / "hmm_transition_heatmap.html"
    html = html_path.read_text(encoding="utf-8")
    match = re.search(r'"bdata":"([^"]+)"', html)
    if not match:
        raise RuntimeError(f"Could not find HMM transition matrix in {html_path}")

    raw_b64 = match.group(1).encode("utf-8").decode("unicode_escape")
    raw_bytes = base64.b64decode(raw_b64)
    values = struct.unpack("<16d", raw_bytes)
    matrix = np.array(values, dtype=float).reshape(4, 4)

    label_match = re.search(r'"x":(\[[^\]]+\])', html)
    if label_match:
        html_labels = json.loads(label_match.group(1))
        if html_labels != state_labels:
            raise ValueError(f"Axis label mismatch: {html_labels} != {state_labels}")

    return matrix, "visualization/hmm_transition_heatmap.html"


def _stationary_distribution(matrix: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eig(matrix.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi = np.real(eigvecs[:, idx])
    if pi.sum() < 0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    return pi / pi.sum()


def _run_length_stats(series: pd.Series) -> dict[str, dict[str, Any]]:
    stats: dict[str, list[int]] = {}
    prev = None
    run = 0
    for val in series:
        val_s = str(val)
        if val_s == prev:
            run += 1
        else:
            if prev is not None:
                stats.setdefault(prev, []).append(run)
            prev = val_s
            run = 1
    if prev is not None:
        stats.setdefault(prev, []).append(run)
    return {
        regime: {
            "episodes": len(vals),
            "avg": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "max": int(np.max(vals)),
        }
        for regime, vals in stats.items()
    }


def _profile_table(df: pd.DataFrame, regime_col: str) -> pd.DataFrame:
    total = len(df)
    rows = []
    for regime, grp in df.groupby(regime_col):
        ret = grp["daily_return"]
        rows.append(
            {
                "Regime": str(regime),
                "Days": len(grp),
                "Share (%)": round(len(grp) / total * 100, 1),
                "Avg Daily Ret (%)": round(ret.mean() * 100, 3),
                "Ann. Volatility (%)": round(grp["volatility_20"].mean() * 100, 1),
                "Momentum 20D (%)": round(grp["momentum_20"].mean() * 100, 2),
                "RSI (14)": round(grp["rsi_14"].mean(), 1),
                "Win Rate (%)": round((ret > 0).mean() * 100, 1),
                "Min Ret (%)": round(ret.min() * 100, 2),
                "Max Ret (%)": round(ret.max() * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def _chart_heading(title: str, subtitle: str = "") -> None:
    sub_html = f"<p class='mp-chart-sub'>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"<div class='mp-chart-head'><p class='mp-chart-title'>{title}</p>{sub_html}</div>",
        unsafe_allow_html=True,
    )


def _apply_plotly_theme(
    fig: go.Figure,
    height: int = 380,
    legend_pos: str = "bottom",
    show_legend: bool = True,
) -> go.Figure:
    if not show_legend:
        legend_cfg = dict()
        top_m, bot_m = 20, 38
    elif legend_pos == "top":
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#cbd5e1"),
            bgcolor="rgba(0,0,0,0)",
        )
        top_m, bot_m = 60, 40
    else:
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=-0.26,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#cbd5e1"),
            bgcolor="rgba(0,0,0,0)",
        )
        top_m, bot_m = 20, 88

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=11.5),
        margin=dict(l=52, r=20, t=top_m, b=bot_m),
        hovermode="x unified",
        showlegend=show_legend,
        legend=legend_cfg,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.1)", zeroline=False, automargin=True)
    return fig


def _regime_badge_html(regime: str, confidence: float | None = None) -> str:
    color = REGIME_COLORS.get(regime, "#94a3b8")
    conf_str = f" &nbsp;<span style='opacity:0.85'>{confidence * 100:.1f}%</span>" if confidence is not None else ""
    return (
        f"<span class='mp-badge' style='color:{color};background:{color}22;border:1px solid {color}55;'>"
        f"<span class='mp-dot' style='background:{color};'></span>{regime}{conf_str}</span>"
    )


def _kpi_card_html(
    label: str,
    value: str,
    subtext: str,
    delta: str = "",
    delta_color: str = "#8b9bb4",
    accent: str = "#38bdf8",
) -> str:
    delta_html = f"<span class='mp-kpi-delta' style='color:{delta_color};'>{delta}</span>" if delta else ""
    return (
        f"<div class='mp-kpi'>"
        f"<div class='mp-kpi-bar' style='background:{accent};'></div>"
        f"<div>"
        f"<div class='mp-kpi-label'>{label}</div>"
        f"<div class='mp-kpi-valrow'><span class='mp-kpi-value'>{value}</span>{delta_html}</div>"
        f"</div>"
        f"<div class='mp-kpi-sub'>{subtext}</div>"
        f"</div>"
    )


@st.cache_data(show_spinner="Loading NIFTY 50 regime datasets…")
def load_all_data() -> dict[str, Any]:
    hmm = pd.read_csv(DATA_DIR / "hmm_regimes.csv")
    gmm = pd.read_csv(DATA_DIR / "gmm_regimes.csv")
    km = pd.read_csv(DATA_DIR / "kmeans_regimes.csv")
    model_comp = pd.read_csv(EVAL_DIR / "model_comparison.csv")
    test_preds = pd.read_csv(EVAL_DIR / "test_regime_predictions.csv")

    for frame in (hmm, gmm, km):
        frame["date"] = pd.to_datetime(frame["date"])
        frame.sort_values("date", inplace=True)
        frame.reset_index(drop=True, inplace=True)

    hmm["drawdown"] = hmm["close"] / hmm["close"].cummax() - 1.0
    gmm["gmm_regime_name"] = gmm["gmm_regime"].map(GMM_NAMES)
    km["kmeans_regime_name"] = km["regime"].map(KMEANS_NAMES)

    # Combined master dataframe for unified filtering & export
    master = hmm.copy()
    master["gmm_regime"] = gmm["gmm_regime"]
    master["gmm_regime_name"] = gmm["gmm_regime_name"]
    master["gmm_confidence"] = [
        float(gmm.iloc[i][f"gmm_probability_{int(gmm.iloc[i]['gmm_regime'])}"])
        for i in range(len(gmm))
    ]
    master["kmeans_regime"] = km["regime"]
    master["kmeans_regime_name"] = km["kmeans_regime_name"]
    master["hmm_confidence"] = [
        float(hmm.iloc[i][f"hmm_probability_{int(hmm.iloc[i]['hmm_state'])}"])
        for i in range(len(hmm))
    ]

    split_idx = int(len(master) * 0.80)
    master["split"] = ["Train (80%)" if i < split_idx else "Test (20%)" for i in range(len(master))]
    master["year"] = master["date"].dt.year

    state_labels = [str(hmm.loc[hmm["hmm_state"] == i, "hmm_regime"].iloc[0]) for i in range(4)]
    transmat, transmat_src = _load_transition_matrix(state_labels)
    stationary = _stationary_distribution(transmat)
    expected_durations = {state_labels[i]: 1.0 / (1.0 - transmat[i, i]) for i in range(4)}

    # Historical observed transition counts
    obs_counts = np.zeros((4, 4), dtype=int)
    states_arr = hmm["hmm_state"].to_numpy(dtype=int)
    for a, b in zip(states_arr[:-1], states_arr[1:]):
        obs_counts[a, b] += 1

    # Notable market episodes
    def _pick_event(mask: pd.Series, label: str, desc: str, col: str, asc: bool = False):
        sub = master[mask]
        if sub.empty:
            return None
        r = sub.sort_values(col, ascending=asc).iloc[0]
        return {
            "label": label,
            "date": r["date"],
            "close": float(r["close"]),
            "volatility_20": float(r["volatility_20"]),
            "regime": str(r["hmm_regime"]),
            "desc": desc,
        }

    events = [
        e
        for e in [
            _pick_event(
                (master["date"] >= "2020-02-01") & (master["date"] <= "2020-05-31"),
                "COVID-19 Volatility Shock",
                "Peak pandemic drawdown and historic volatility spike across Indian equities.",
                "volatility_20",
                False,
            ),
            _pick_event(
                (master["date"] >= "2022-01-01") & (master["date"] <= "2022-08-31"),
                "2022 Global Tightening",
                "Inflation shock and rate-hike cycle pushed NIFTY 50 into sustained bearish stress.",
                "volatility_20",
                False,
            ),
            _pick_event(
                (master["date"] >= "2024-05-01") & (master["date"] <= "2024-07-01"),
                "2024 Election Volatility",
                "Sharp single-day spike in realized volatility around general election results.",
                "daily_return",
                True,
            ),
            _pick_event(
                (master["date"] >= "2024-09-01") & (master["date"] <= "2024-12-31"),
                "2024 All-Time High Peak",
                "Strong multi-quarter bullish trend preceding late-2024 consolidation.",
                "close",
                False,
            ),
            _pick_event(
                pd.Series(True, index=master.index),
                "Dataset Record High",
                "Highest closing level recorded across the full NIFTY 50 sample window.",
                "close",
                False,
            ),
        ]
        if e is not None
    ]

    # Cross-model agreement
    hmm_norm = master["hmm_regime"].replace({"High Volatility": "Extreme / High Vol"})
    gmm_norm = master["gmm_regime_name"].replace(
        {"Weak / Bearish": "Bearish", "Extreme Bearish": "Extreme / High Vol"}
    )
    km_norm = master["kmeans_regime_name"].replace({"Extreme Bearish": "Extreme / High Vol"})

    agreement = {
        "HMM vs GMM": (
            float((hmm_norm == gmm_norm).mean()),
            float((hmm_norm.iloc[split_idx:] == gmm_norm.iloc[split_idx:]).mean()),
        ),
        "HMM vs K-Means": (
            float((hmm_norm == km_norm).mean()),
            float((hmm_norm.iloc[split_idx:] == km_norm.iloc[split_idx:]).mean()),
        ),
        "GMM vs K-Means": (
            float((gmm_norm == km_norm).mean()),
            float((gmm_norm.iloc[split_idx:] == km_norm.iloc[split_idx:]).mean()),
        ),
    }

    # Annual summary
    annual_rows = []
    for year, grp in master.groupby("year"):
        counts = {lbl: int((grp["hmm_regime"] == lbl).sum()) for lbl in state_labels}
        annual_rows.append(
            {
                "year": str(year),
                "return": float(grp["close"].iloc[-1] / grp["close"].iloc[0] - 1.0),
                "avg_vol": float(grp["volatility_20"].mean()),
                **counts,
            }
        )
    annual_df = pd.DataFrame(annual_rows)

    return {
        "master": master,
        "hmm": hmm,
        "gmm": gmm,
        "km": km,
        "model_comp": model_comp,
        "test_preds": test_preds,
        "split_idx": split_idx,
        "split_date": master.iloc[split_idx]["date"],
        "state_labels": state_labels,
        "transmat": transmat,
        "transmat_src": transmat_src,
        "stationary": stationary,
        "expected_durations": expected_durations,
        "obs_counts": obs_counts,
        "run_lengths": _run_length_stats(hmm["hmm_regime"]),
        "events": events,
        "agreement": agreement,
        "annual": annual_df,
    }


def _filter_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe == "ALL":
        return df
    end_dt = df["date"].iloc[-1]
    offsets = {
        "6M": pd.DateOffset(months=6),
        "1Y": pd.DateOffset(years=1),
        "3Y": pd.DateOffset(years=3),
        "5Y": pd.DateOffset(years=5),
    }
    cutoff = end_dt - offsets[timeframe]
    return df[df["date"] >= cutoff]


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
bundle = load_all_data()
master: pd.DataFrame = bundle["master"]
state_labels: list[str] = bundle["state_labels"]
transmat: np.ndarray = bundle["transmat"]
stationary: np.ndarray = bundle["stationary"]
expected_durations: dict[str, float] = bundle["expected_durations"]
obs_counts: np.ndarray = bundle["obs_counts"]
split_idx: int = bundle["split_idx"]
split_date: pd.Timestamp = bundle["split_date"]
events: list[dict[str, Any]] = bundle["events"]

latest = master.iloc[-1]
latest_probs = np.array([float(latest[f"hmm_probability_{i}"]) for i in range(4)], dtype=float)
latest_probs = latest_probs / latest_probs.sum()

streak = 0
for val in reversed(master["hmm_regime"].tolist()):
    if val == latest["hmm_regime"]:
        streak += 1
    else:
        break

years_cov = (master["date"].iloc[-1] - master["date"].iloc[0]).days / 365.25
cagr = (float(latest["close"]) / float(master["close"].iloc[0])) ** (1.0 / years_cov) - 1.0
total_return = float(latest["close"]) / float(master["close"].iloc[0]) - 1.0
max_dd = float(master["drawdown"].min())
max_dd_date = master.loc[master["drawdown"].idxmin(), "date"]

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### MarketPulse Controls")
    model_choice = st.radio(
        "Active Regime Model",
        options=["HMM", "GMM", "K-Means"],
        index=0,
        horizontal=True,
    )
    timeframe = st.selectbox(
        "Primary Chart Timeframe",
        options=["6M", "1Y", "3Y", "5Y", "ALL"],
        index=3,
    )
    st.markdown("**Chart Overlays**")
    show_sma20 = st.checkbox("SMA 20 Overlay", value=True)
    show_sma50 = st.checkbox("SMA 50 Overlay", value=False)
    show_split = st.checkbox("Out-of-Sample Split (80/20)", value=True)
    show_drawdown = st.checkbox("Drawdown Sub-pane", value=True)

    event_labels = ["None"] + [e["label"] for e in events]
    jump_event = st.selectbox("Highlight Market Episode", options=event_labels, index=0)

    st.divider()
    st.markdown("**Dataset Summary**")
    st.caption(
        f"**Asset:** NIFTY 50 (`^NSEI`)\n\n"
        f"**Window:** {master['date'].iloc[0].strftime('%d %b %Y')} – "
        f"{master['date'].iloc[-1].strftime('%d %b %Y')}\n\n"
        f"**Sessions:** {len(master):,} ({split_idx:,} train / {len(master)-split_idx:,} test)\n\n"
        f"**Split Date:** {split_date.strftime('%Y-%m-%d')}\n\n"
        f"**Matrix Source:** `{bundle['transmat_src']}`"
    )
    st.markdown(
        "[GitHub Repository](https://github.com/priyanshisharma11/Market-Pulse)"
    )

# Resolve active model column & labels
if model_choice == "HMM":
    active_col = "hmm_regime"
    active_labels = state_labels
elif model_choice == "GMM":
    active_col = "gmm_regime_name"
    active_labels = [GMM_NAMES[i] for i in range(4)]
else:
    active_col = "kmeans_regime_name"
    active_labels = [KMEANS_NAMES[i] for i in range(4)]

# ---------------------------------------------------------------------------
# Header & KPI row
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="mp-header">
  <div class="mp-brand">
    <div>
      <p class="mp-title">MarketPulse <span class="mp-ticker">^NSEI</span></p>
      <p class="mp-sub">NIFTY 50 Market Regime Detection &amp; Markov Transition Forecasting</p>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:0.75rem;">
    <span style="font-family:ui-monospace,monospace;font-weight:700;font-size:1.05rem;color:#f1f5f9;">
      {latest['close']:,.2f}
    </span>
    <span style="font-family:ui-monospace,monospace;font-size:0.85rem;font-weight:600;color:{'#22c55e' if latest['daily_return'] >= 0 else '#ef4444'};">
      {latest['daily_return']*100:+.2f}%
    </span>
    {_regime_badge_html(str(latest['hmm_regime']), float(latest['hmm_confidence']))}
  </div>
</div>
""",
    unsafe_allow_html=True,
)

next_day_probs = latest_probs @ transmat
next_day_probs = next_day_probs / next_day_probs.sum()
lead_idx = int(np.argmax(next_day_probs))
lead_regime = state_labels[lead_idx]
lead_prob = float(next_day_probs[lead_idx])
d20_probs = latest_probs @ np.linalg.matrix_power(transmat, 20)
d20_probs = d20_probs / d20_probs.sum()

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        _kpi_card_html(
            "NIFTY 50 Close",
            f"{latest['close']:,.2f}",
            f"As of {latest['date'].strftime('%d %b %Y')} · {total_return*100:+.0f}% total",
            f"{latest['daily_return']*100:+.2f}%",
            "#22c55e" if latest["daily_return"] >= 0 else "#ef4444",
            "#38bdf8",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        _kpi_card_html(
            "Active HMM Regime",
            str(latest["hmm_regime"]),
            f"{streak}-day streak · Exp. {expected_durations[str(latest['hmm_regime'])]:.1f}d",
            f"{latest['hmm_confidence']*100:.1f}%",
            REGIME_COLORS.get(str(latest["hmm_regime"]), "#38bdf8"),
            REGIME_COLORS.get(str(latest["hmm_regime"]), "#38bdf8"),
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        _kpi_card_html(
            "Volatility (20D Ann.)",
            f"{latest['volatility_20']*100:.1f}%",
            f"Max drawdown {max_dd*100:.1f}% ({max_dd_date.year})",
            f"avg {master['volatility_20'].mean()*100:.1f}%",
            "#94a3b8",
            "#a855f7",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        _kpi_card_html(
            "Momentum & RSI (14)",
            f"{latest['rsi_14']:.1f}",
            f"SMA20 {latest['sma_20']:,.0f} · SMA50 {latest['sma_50']:,.0f}",
            f"{latest['momentum_20']*100:+.2f}%",
            "#22c55e" if latest["momentum_20"] >= 0 else "#ef4444",
            "#f59e0b",
        ),
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        _kpi_card_html(
            "Next-Day Lead State",
            lead_regime,
            f"20D Bull {d20_probs[0]*100:.1f}% · Bear {d20_probs[1]*100:.1f}%",
            f"{lead_prob*100:.1f}%",
            REGIME_COLORS.get(lead_regime, "#38bdf8"),
            REGIME_COLORS.get(lead_regime, "#38bdf8"),
        ),
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# Main navigation tabs
# ---------------------------------------------------------------------------
tab_overview, tab_forecast, tab_models, tab_indicators, tab_data = st.tabs(
    ["Overview", "HMM Forecast", "Models", "Indicators & EDA", "Data Explorer"]
)

# ===========================================================================
# TAB 1: OVERVIEW
# ===========================================================================
with tab_overview:
    col_main, col_side = st.columns([2.15, 1], gap="medium")

    with col_main:
        effective_tf = "ALL" if jump_event != "None" else timeframe
        view_df = _filter_timeframe(master, effective_tf)

        if show_drawdown:
            fig_price = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.74, 0.26],
            )
        else:
            fig_price = make_subplots(rows=1, cols=1)

        fig_price.add_trace(
            go.Scatter(
                x=view_df["date"],
                y=view_df["close"],
                mode="lines",
                name="NIFTY 50",
                line=dict(color="rgba(226,232,240,0.45)", width=1.4),
                hovertemplate="Close: %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        for lbl in active_labels:
            sub = view_df[view_df[active_col] == lbl]
            if sub.empty:
                continue
            fig_price.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=sub["close"],
                    mode="markers",
                    name=lbl,
                    marker=dict(
                        color=REGIME_COLORS.get(lbl, "#94a3b8"),
                        size=3.8 if len(view_df) > 1000 else 5.2,
                    ),
                    hovertemplate=f"{lbl}: %{{y:,.2f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if show_sma20:
            fig_price.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["sma_20"],
                    mode="lines",
                    name="SMA 20",
                    line=dict(color="#38bdf8", width=1.2),
                    hovertemplate="SMA20: %{y:,.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
        if show_sma50:
            fig_price.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["sma_50"],
                    mode="lines",
                    name="SMA 50",
                    line=dict(color="#f59e0b", width=1.2),
                    hovertemplate="SMA50: %{y:,.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if show_split and split_date >= view_df["date"].iloc[0]:
            fig_price.add_vrect(
                x0=split_date,
                x1=view_df["date"].iloc[-1],
                fillcolor="rgba(56,189,248,0.06)",
                line_width=1,
                line_dash="dash",
                line_color="rgba(56,189,248,0.45)",
                annotation_text="TEST (20%)",
                annotation_position="top left",
                annotation=dict(
                    font=dict(size=10, color="#38bdf8"),
                    bgcolor="rgba(8,12,20,0.82)",
                    borderpad=3,
                    yshift=-6,
                    xshift=4,
                ),
                row=1,
                col=1,
            )

        if jump_event != "None":
            ev = next(e for e in events if e["label"] == jump_event)
            fig_price.add_vline(
                x=ev["date"],
                line_dash="dot",
                line_color="#facc15",
                line_width=1.5,
                row=1,
                col=1,
            )
            near_top = ev["close"] > view_df["close"].quantile(0.82)
            fig_price.add_trace(
                go.Scatter(
                    x=[ev["date"]],
                    y=[ev["close"]],
                    mode="markers+text",
                    name=ev["label"],
                    text=[ev["label"]],
                    textposition="bottom center" if near_top else "top center",
                    textfont=dict(color="#fde047", size=11),
                    marker=dict(color="#facc15", size=10, line=dict(color="#080c14", width=2)),
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

        if show_drawdown:
            fig_price.add_trace(
                go.Scatter(
                    x=view_df["date"],
                    y=view_df["drawdown"] * 100,
                    mode="lines",
                    name="Drawdown",
                    line=dict(color="#ef4444", width=1.2),
                    fill="tozeroy",
                    fillcolor="rgba(239,68,68,0.22)",
                    hovertemplate="Drawdown: %{y:.2f}%<extra></extra>",
                ),
                row=2,
                col=1,
            )
            fig_price.update_yaxes(ticksuffix="%", row=2, col=1)

        _chart_heading(
            f"NIFTY 50 Price & {model_choice} Regime Timeline ({effective_tf})",
            f"{len(view_df):,} trading sessions shown · Hover chart for daily values",
        )
        _apply_plotly_theme(fig_price, height=540 if show_drawdown else 430, legend_pos="bottom", show_legend=True)
        fig_price.update_layout(
            margin=dict(l=58, r=20, t=20, b=82),
            legend=dict(y=-0.14 if show_drawdown else -0.18),
        )
        st.plotly_chart(fig_price, width="stretch")

    with col_side:
        st.markdown("#### Next-Day Regime Forecast")
        st.caption("Markov projection π(t+1) = π(t) · A")
        order = np.argsort(-next_day_probs)
        for i in order:
            lbl = state_labels[i]
            p = float(next_day_probs[i])
            color = REGIME_COLORS.get(lbl, "#38bdf8")
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;font-size:0.8rem;margin-top:0.35rem;'>"
                f"<span><span class='mp-dot' style='background:{color};margin-right:0.4rem;'></span>{lbl}</span>"
                f"<strong style='font-family:ui-monospace,monospace;'>{p*100:.2f}%</strong></div>"
                f"<div style='height:7px;background:#1e293b;border-radius:999px;overflow:hidden;margin-top:0.2rem;'>"
                f"<div style='height:100%;width:{max(p*100,1):.1f}%;background:{color};border-radius:999px;'></div></div>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Cross-Model Consensus")
        st.caption(f"Latest classification ({latest['date'].strftime('%d %b %Y')})")
        st.markdown(
            f"<div class='mp-card'>"
            f"<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.35rem 0.5rem;padding:0.35rem 0;border-bottom:1px solid rgba(148,163,184,0.12);'>"
            f"<span style='font-size:0.8rem;'><strong>Gaussian HMM</strong></span>"
            f"{_regime_badge_html(str(latest['hmm_regime']), float(latest['hmm_confidence']))}</div>"
            f"<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.35rem 0.5rem;padding:0.4rem 0;border-bottom:1px solid rgba(148,163,184,0.12);'>"
            f"<span style='font-size:0.8rem;'><strong>Gaussian Mixture</strong></span>"
            f"{_regime_badge_html(str(latest['gmm_regime_name']), float(latest['gmm_confidence']))}</div>"
            f"<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.35rem 0.5rem;padding:0.35rem 0;'>"
            f"<span style='font-size:0.8rem;'><strong>K-Means</strong></span>"
            f"{_regime_badge_html(str(latest['kmeans_regime_name']))}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Time in regime horizontal bar
        counts = master[active_col].value_counts()
        shares = [counts.get(lbl, 0) / len(master) * 100 for lbl in active_labels]
        _chart_heading(f"Time in Regime ({model_choice})", "Share of all 2,873 trading days")
        fig_share = go.Figure(
            go.Bar(
                x=shares,
                y=active_labels,
                orientation="h",
                marker_color=[REGIME_COLORS.get(l, "#38bdf8") for l in active_labels],
                text=[f"{s:.1f}%" for s in shares],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            )
        )
        _apply_plotly_theme(fig_share, height=205, show_legend=False)
        fig_share.update_layout(margin=dict(l=10, r=62, t=12, b=16))
        fig_share.update_xaxes(range=[0, max(shares) * 1.3], showticklabels=False)
        st.plotly_chart(fig_share, width="stretch")

    # Bottom row: Annual composition + Market Episodes
    b1, b2 = st.columns([1.45, 1], gap="medium")
    with b1:
        annual_df: pd.DataFrame = bundle["annual"]
        _chart_heading(
            "Annual HMM Regime Composition",
            f"CAGR {cagr*100:.2f}% · All-Time High {master['close'].max():,.0f}",
        )
        fig_annual = go.Figure()
        for lbl in state_labels:
            fig_annual.add_trace(
                go.Bar(
                    x=annual_df["year"],
                    y=annual_df[lbl],
                    name=lbl,
                    marker_color=REGIME_COLORS.get(lbl, "#94a3b8"),
                )
            )
        _apply_plotly_theme(fig_annual, height=340, legend_pos="bottom", show_legend=True)
        fig_annual.update_layout(
            barmode="stack",
            margin=dict(l=46, r=16, t=18, b=82),
            legend=dict(y=-0.2),
        )
        st.plotly_chart(fig_annual, width="stretch")

    with b2:
        st.markdown("#### Notable Market Episodes")
        for ev in events:
            st.markdown(
                f"<div class='mp-card' style='padding:0.68rem 0.9rem;margin-bottom:0.55rem;'>"
                f"<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:0.35rem 0.5rem;'>"
                f"<div style='min-width:0;'><strong style='font-size:0.82rem;color:#f1f5f9;'>{ev['label']}</strong>"
                f"<div style='font-size:0.72rem;color:#8b9bb4;'>"
                f"{ev['date'].strftime('%d %b %Y')} · Close {ev['close']:,.0f} · Vol {ev['volatility_20']*100:.1f}%"
                f"</div></div>{_regime_badge_html(ev['regime'])}</div>"
                f"<div style='font-size:0.74rem;color:#cbd5e1;margin-top:0.35rem;'>{ev['desc']}</div></div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 2: HMM FORECAST
# ===========================================================================
with tab_forecast:
    sim_col, mat_col = st.columns([1.35, 1], gap="medium")

    with sim_col:
        st.markdown("#### Markov Chain Horizon Simulator")
        st.caption("Exact live propagation of π(t + h) = π(t) · Aʰ across 1–60 trading days")

        preset = st.radio(
            "Initial State Distribution π(t)",
            options=["Latest Filtered State", "100% Bullish", "100% Bearish", "100% Sideways", "100% High Volatility", "Custom"],
            horizontal=True,
        )

        if preset == "Latest Filtered State":
            init_vec = latest_probs.copy()
        elif preset.startswith("100% "):
            target = preset.replace("100% ", "")
            init_vec = np.array([1.0 if l == target else 0.0 for l in state_labels], dtype=float)
        else:
            scols = st.columns(4)
            raw_vals = []
            for idx, lbl in enumerate(state_labels):
                with scols[idx]:
                    raw_vals.append(
                        st.slider(
                            lbl,
                            min_value=0,
                            max_value=100,
                            value=int(round(latest_probs[idx] * 100)),
                            key=f"sim_slider_{idx}",
                        )
                    )
            arr = np.array(raw_vals, dtype=float)
            init_vec = arr / arr.sum() if arr.sum() > 0 else np.ones(4) / 4.0

        horizon = st.slider("Forecast Horizon (trading days ahead)", min_value=1, max_value=60, value=20)

        days = list(range(0, 61))
        curve = np.vstack([init_vec @ np.linalg.matrix_power(transmat, h) for h in days])
        curve = curve / curve.sum(axis=1, keepdims=True)

        fig_conv = go.Figure()
        for idx, lbl in enumerate(state_labels):
            fig_conv.add_trace(
                go.Scatter(
                    x=days,
                    y=curve[:, idx] * 100,
                    mode="lines",
                    name=lbl,
                    line=dict(color=REGIME_COLORS.get(lbl, "#38bdf8"), width=2.2),
                    hovertemplate=f"{lbl}: %{{y:.2f}}%<extra></extra>",
                )
            )
        fig_conv.add_vline(
            x=horizon,
            line_dash="dash",
            line_color="#38bdf8",
            annotation_text=f"h = {horizon}d",
            annotation_position="top",
            annotation=dict(
                font=dict(color="#38bdf8", size=11),
                bgcolor="rgba(8,12,20,0.85)",
                borderpad=3,
                yshift=-4,
            ),
        )
        _chart_heading(
            "State Probability Convergence Curve (0–60 Trading Days)",
            "Probabilities converge smoothly toward the stationary equilibrium π∞",
        )
        _apply_plotly_theme(fig_conv, height=360, legend_pos="bottom", show_legend=True)
        fig_conv.update_layout(
            margin=dict(l=52, r=20, t=22, b=96),
            legend=dict(y=-0.28),
        )
        fig_conv.update_yaxes(range=[0, 106], ticksuffix="%")
        fig_conv.update_xaxes(title_text="Trading Days Ahead", title_standoff=10)
        st.plotly_chart(fig_conv, width="stretch")

    with mat_col:
        st.markdown("#### HMM Transition Probability Matrix")
        mat_mode = st.radio("Display Mode", ["Probabilities (%)", "Observed Counts"], horizontal=True)

        short_labels = ["High Vol" if l == "High Volatility" else l for l in state_labels]
        if mat_mode == "Probabilities (%)":
            z_vals = transmat * 100
            text_vals = [[f"{v:.2f}%" for v in row] for row in z_vals]
            color_bar_title = "Prob (%)"
            zmax = 100
        else:
            z_vals = obs_counts
            text_vals = [[f"{int(v)}" for v in row] for row in z_vals]
            color_bar_title = "Count"
            zmax = int(obs_counts.max())

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=short_labels,
                y=short_labels,
                colorscale="Viridis",
                zmin=0,
                zmax=zmax,
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(size=11.5, color="white"),
                colorbar=dict(
                    title=dict(text=color_bar_title, side="right", font=dict(size=11)),
                    thickness=12,
                    len=0.92,
                ),
            )
        )
        _apply_plotly_theme(fig_hm, height=300, show_legend=False)
        fig_hm.update_layout(
            xaxis_title="Next State",
            yaxis_title="Current State",
            hovermode="closest",
            margin=dict(l=80, r=48, t=18, b=54),
        )
        fig_hm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_hm, width="stretch")

        # Persistence & Stationary Distribution Table
        persist_rows = []
        run_lengths = bundle["run_lengths"]
        for i, lbl in enumerate(state_labels):
            rl = run_lengths.get(lbl, {"episodes": 0, "avg": 0, "max": 0})
            persist_rows.append(
                {
                    "Regime": lbl,
                    "Expected E[T]": f"{expected_durations[lbl]:.1f}d",
                    "Stationary π∞": f"{stationary[i]*100:.1f}%",
                    "Episodes": rl["episodes"],
                    "Avg / Max": f"{rl['avg']:.1f}d / {rl['max']}d",
                }
            )
        st.dataframe(pd.DataFrame(persist_rows), hide_index=True, width="stretch")

    # Multi-horizon projection cards
    st.markdown("#### Multi-Horizon Projection Summary")
    h_specs = [
        ("1 Trading Day", curve[1], False),
        ("5 Trading Days", curve[5], False),
        ("20 Trading Days", curve[20], False),
        (f"Selected ({horizon}D)", curve[horizon], True),
        ("Stationary (∞)", stationary, False),
    ]
    hcols = st.columns(5)
    for col, (title, vec, is_hl) in zip(hcols, h_specs):
        cls = "mp-horizon-highlight" if is_hl else "mp-horizon-card"
        lines = "".join(
            f"<div style='display:flex;justify-content:space-between;font-size:0.78rem;margin:0.25rem 0;'>"
            f"<span><span class='mp-dot' style='background:{REGIME_COLORS[l]};margin-right:0.35rem;'></span>"
            f"{'High Vol' if l == 'High Volatility' else l}</span>"
            f"<strong style='font-family:ui-monospace,monospace;'>{float(vec[i])*100:.1f}%</strong></div>"
            for i, l in enumerate(state_labels)
        )
        with col:
            st.markdown(
                f"<div class='{cls}'><div style='font-size:0.8rem;font-weight:700;color:#f1f5f9;margin-bottom:0.45rem;'>"
                f"{title}</div>{lines}</div>",
                unsafe_allow_html=True,
            )

    st.write("")
    prob_tf = st.radio("Filtered Probability Timeline Window", ["1Y", "3Y", "5Y", "ALL"], index=1, horizontal=True)
    p_df = _filter_timeframe(master, prob_tf)
    fig_prob = go.Figure()
    for i, lbl in enumerate(state_labels):
        fig_prob.add_trace(
            go.Scatter(
                x=p_df["date"],
                y=p_df[f"hmm_probability_{i}"] * 100,
                mode="lines",
                name=lbl,
                stackgroup="one",
                line=dict(color=REGIME_COLORS.get(lbl, "#38bdf8"), width=0.8),
                fillcolor=REGIME_COLORS.get(lbl, "#38bdf8"),
                hovertemplate=f"{lbl}: %{{y:.1f}}%<extra></extra>",
            )
        )
    _chart_heading(
        "Causal Filtered HMM State Probabilities",
        "Forward-algorithm posterior P(Sₜ = k | x₁…xₜ) with zero look-ahead bias",
    )
    _apply_plotly_theme(fig_prob, height=330, legend_pos="bottom", show_legend=True)
    fig_prob.update_layout(
        margin=dict(l=52, r=20, t=16, b=82),
        legend=dict(y=-0.2),
    )
    fig_prob.update_yaxes(range=[0, 100], ticksuffix="%")
    st.plotly_chart(fig_prob, width="stretch")


# ===========================================================================
# TAB 3: MODELS
# ===========================================================================
with tab_models:
    st.markdown(
        f"""
<div class="mp-banner">
  <div style="font-size:0.88rem;font-weight:700;color:#f1f5f9;">
    Out-of-Sample Evaluation Verdict ({len(master)-split_idx} unseen trading days after {split_date.strftime('%Y-%m-%d')})
  </div>
  <div style="font-size:0.8rem;color:#cbd5e1;margin-top:0.25rem;">
    <strong style="color:#22c55e;">Gaussian HMM</strong> achieves the strongest probabilistic fit with a
    <strong style="font-family:ui-monospace,monospace;color:#22c55e;">-3.1835</strong> one-step predictive log score —
    outperforming GMM (<span style="font-family:ui-monospace,monospace;">-3.9534</span>) by
    <strong style="color:#22c55e;">+0.77 nats/day</strong> by capturing regime persistence.
    <strong>K-Means</strong> leads static geometric separation (<span style="font-family:ui-monospace,monospace;">0.2841</span> silhouette).
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3, gap="medium")
    comp_df: pd.DataFrame = bundle["model_comp"]

    with m1:
        sil = comp_df.dropna(subset=["Test Silhouette"])
        _chart_heading("Test Silhouette Score", "Higher is better · static cohesion")
        fig_sil = go.Figure(
            go.Bar(
                x=sil["Model"],
                y=sil["Test Silhouette"],
                marker_color=["#38bdf8", "#f59e0b"],
                text=[f"{v:.4f}" for v in sil["Test Silhouette"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        _apply_plotly_theme(fig_sil, height=280, show_legend=False)
        fig_sil.update_layout(margin=dict(l=46, r=16, t=22, b=38))
        fig_sil.update_yaxes(range=[0, 0.42])
        st.plotly_chart(fig_sil, width="stretch")

    with m2:
        ls = comp_df.dropna(subset=["Test Log Score"])
        _chart_heading("Test Log Score", "Less negative is better · density fit")
        fig_ls = go.Figure(
            go.Bar(
                x=ls["Model"],
                y=ls["Test Log Score"],
                marker_color=["#a855f7", "#22c55e"],
                text=[f"{v:.4f}" for v in ls["Test Log Score"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        _apply_plotly_theme(fig_ls, height=280, show_legend=False)
        fig_ls.update_layout(margin=dict(l=46, r=16, t=22, b=38))
        fig_ls.update_yaxes(range=[-5.4, 0.15])
        st.plotly_chart(fig_ls, width="stretch")

    with m3:
        tp: pd.DataFrame = bundle["test_preds"]
        km_vc = tp["kmeans_regime"].map(KMEANS_NAMES).value_counts()
        gmm_vc = tp["gmm_regime"].map(GMM_NAMES).value_counts()
        hmm_vc = tp["hmm_state"].map({i: state_labels[i] for i in range(4)}).value_counts()

        _chart_heading("Test-Set Regime Counts", "575 unseen out-of-sample sessions")
        cats = ["Bullish", "Bearish", "Sideways", "High Vol"]
        fig_td = go.Figure()
        cat_colors = {"Bullish": "#22c55e", "Bearish": "#ef4444", "Sideways": "#38bdf8", "High Vol": "#a855f7"}
        for cat in cats:
            if cat == "Bearish":
                ys = [km_vc.get("Bearish", 0), gmm_vc.get("Weak / Bearish", 0), hmm_vc.get("Bearish", 0)]
            elif cat == "High Vol":
                ys = [km_vc.get("Extreme Bearish", 0), gmm_vc.get("Extreme Bearish", 0), hmm_vc.get("High Volatility", 0)]
            else:
                ys = [km_vc.get(cat, 0), gmm_vc.get(cat, 0), hmm_vc.get(cat, 0)]
            fig_td.add_trace(go.Bar(x=["K-Means", "GMM", "HMM"], y=ys, name=cat, marker_color=cat_colors[cat]))
        _apply_plotly_theme(fig_td, height=295, legend_pos="bottom", show_legend=True)
        fig_td.update_layout(
            barmode="stack",
            margin=dict(l=46, r=16, t=18, b=92),
            legend=dict(y=-0.24),
        )
        st.plotly_chart(fig_td, width="stretch")

    # Agreement cards
    acols = st.columns(3)
    for col, (pair, (full_ag, test_ag)) in zip(acols, bundle["agreement"].items()):
        with col:
            st.markdown(
                f"<div class='mp-card'>"
                f"<div style='font-size:0.78rem;font-weight:600;color:#cbd5e1;'>{pair} Agreement</div>"
                f"<div style='display:flex;gap:1.6rem;margin-top:0.45rem;font-family:ui-monospace,monospace;'>"
                f"<div><div style='font-size:1.3rem;font-weight:700;color:#38bdf8;'>{full_ag*100:.1f}%</div>"
                f"<div style='font-size:0.66rem;color:#8b9bb4;text-transform:uppercase;'>Full Sample</div></div>"
                f"<div><div style='font-size:1.3rem;font-weight:700;color:#f1f5f9;'>{test_ag*100:.1f}%</div>"
                f"<div style='font-size:0.66rem;color:#8b9bb4;text-transform:uppercase;'>Test Period</div></div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    # Interactive Cluster Scatter Explorer
    st.markdown("#### Interactive Cluster Feature Explorer")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        scatter_model = st.selectbox("Model", ["HMM", "GMM", "K-Means"], index=["HMM", "GMM", "K-Means"].index(model_choice))
    with sc2:
        x_feat = st.selectbox("X Axis", FEATURES, index=0, format_func=lambda f: FEATURE_LABELS[f])
    with sc3:
        y_feat = st.selectbox("Y Axis", FEATURES, index=1, format_func=lambda f: FEATURE_LABELS[f])

    s_col = "hmm_regime" if scatter_model == "HMM" else "gmm_regime_name" if scatter_model == "GMM" else "kmeans_regime_name"
    s_labels = state_labels if scatter_model == "HMM" else [GMM_NAMES[i] for i in range(4)] if scatter_model == "GMM" else [KMEANS_NAMES[i] for i in range(4)]

    fig_sc = go.Figure()
    for lbl in s_labels:
        sub = master[master[s_col] == lbl]
        fig_sc.add_trace(
            go.Scatter(
                x=sub[x_feat],
                y=sub[y_feat],
                mode="markers",
                name=lbl,
                marker=dict(color=REGIME_COLORS.get(lbl, "#94a3b8"), size=4.5, opacity=0.65),
                customdata=sub["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate=f"{lbl} (%{{customdata}})<br>{FEATURE_LABELS[x_feat]}: %{{x:.4f}}<br>{FEATURE_LABELS[y_feat]}: %{{y:.4f}}<extra></extra>",
            )
        )
    _chart_heading(
        f"{scatter_model} Cluster Feature Space ({len(master):,} observations)",
        f"{FEATURE_LABELS[x_feat]} vs {FEATURE_LABELS[y_feat]} colored by detected regime",
    )
    _apply_plotly_theme(fig_sc, height=430, legend_pos="bottom", show_legend=True)
    fig_sc.update_layout(
        hovermode="closest",
        xaxis_title=FEATURE_LABELS[x_feat],
        yaxis_title=FEATURE_LABELS[y_feat],
        margin=dict(l=64, r=20, t=18, b=98),
        legend=dict(y=-0.26),
    )
    fig_sc.update_xaxes(title_standoff=10)
    st.plotly_chart(fig_sc, width="stretch")

    st.markdown(f"#### {scatter_model} Regime Statistical Profiles")
    st.dataframe(_profile_table(master, s_col), hide_index=True, width="stretch")


# ===========================================================================
# TAB 4: INDICATORS & EDA
# ===========================================================================
with tab_indicators:
    ind_tf = st.radio("Indicator Window", ["6M", "1Y", "3Y", "5Y", "ALL"], index=2, horizontal=True)
    idf = _filter_timeframe(master, ind_tf)

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        _chart_heading("20-Day Annualized Volatility", f"Rolling σ(r) × √252 · mean {master['volatility_20'].mean()*100:.1f}%")
        fig_vol = go.Figure(
            go.Scatter(
                x=idf["date"],
                y=idf["volatility_20"] * 100,
                mode="lines",
                name="Volatility (20D)",
                line=dict(color="#a855f7", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(168,85,247,0.16)",
            )
        )
        fig_vol.add_hline(y=master["volatility_20"].mean() * 100, line_dash="dash", line_color="#a855f7")
        _apply_plotly_theme(fig_vol, height=270, show_legend=False)
        fig_vol.update_layout(margin=dict(l=52, r=18, t=16, b=36))
        fig_vol.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_vol, width="stretch")

    with r1c2:
        _chart_heading("Relative Strength Index (RSI 14)", "Wilder EWM oscillator · 70 / 30 threshold bands")
        fig_rsi = go.Figure(
            go.Scatter(
                x=idf["date"],
                y=idf["rsi_14"],
                mode="lines",
                name="RSI (14)",
                line=dict(color="#f59e0b", width=1.5),
            )
        )
        fig_rsi.add_hline(y=70, line_dash="dot", line_color="#ef4444")
        fig_rsi.add_hline(y=30, line_dash="dot", line_color="#22c55e")
        _apply_plotly_theme(fig_rsi, height=270, show_legend=False)
        fig_rsi.update_layout(margin=dict(l=46, r=18, t=16, b=36))
        fig_rsi.update_yaxes(range=[10, 90])
        st.plotly_chart(fig_rsi, width="stretch")

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        _chart_heading("20-Day Price Momentum", "Trailing 20-session return (closeₜ / closeₜ₋₂₀ − 1)")
        fig_mom = go.Figure(
            go.Scatter(
                x=idf["date"],
                y=idf["momentum_20"] * 100,
                mode="lines",
                name="Momentum (20D)",
                line=dict(color="#38bdf8", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(56,189,248,0.15)",
            )
        )
        fig_mom.add_hline(y=0, line_color="rgba(148,163,184,0.4)")
        _apply_plotly_theme(fig_mom, height=270, show_legend=False)
        fig_mom.update_layout(margin=dict(l=52, r=18, t=16, b=36))
        fig_mom.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_mom, width="stretch")

    with r2c2:
        _chart_heading("Daily Return Distribution", "Full-sample histogram (±5% clipped tails)")
        clipped = np.clip(master["daily_return"].to_numpy() * 100, -5, 5)
        counts, edges = np.histogram(clipped, bins=28, range=(-5, 5))
        centers = (edges[:-1] + edges[1:]) / 2
        fig_hist = go.Figure(
            go.Bar(
                x=centers,
                y=counts,
                marker_color=["#22c55e" if c >= 0 else "#ef4444" for c in centers],
                hovertemplate="Return: %{x:.2f}%<br>Days: %{y}<extra></extra>",
            )
        )
        _apply_plotly_theme(fig_hist, height=270, show_legend=False)
        fig_hist.update_layout(margin=dict(l=46, r=18, t=16, b=36))
        fig_hist.update_xaxes(ticksuffix="%")
        st.plotly_chart(fig_hist, width="stretch")

    r3c1, r3c2 = st.columns([1.15, 1], gap="medium")
    with r3c1:
        _chart_heading("Feature Correlation Matrix (Pearson r)", "Pairwise linear correlation across all 5 engineered features")
        corr = master[FEATURES].corr()
        short_f = ["Return", "Vol 20D", "Mom 20D", "Price/SMA20", "RSI 14"]
        fig_corr = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=short_f,
                y=short_f,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=[[f"{v:.2f}" for v in row] for row in corr.values],
                texttemplate="%{text}",
                textfont=dict(size=11.5, color="white"),
                colorbar=dict(
                    title=dict(text="r", side="right", font=dict(size=11)),
                    thickness=12,
                    len=0.92,
                ),
            )
        )
        _apply_plotly_theme(fig_corr, height=345, show_legend=False)
        fig_corr.update_layout(hovermode="closest", margin=dict(l=88, r=48, t=18, b=58))
        fig_corr.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_corr, width="stretch")

    with r3c2:
        st.markdown("#### Quantitative Pipeline Architecture")
        steps = [
            ("01", "Market Ingestion", "Daily NIFTY 50 OHLCV history (2015–2026) cleaned and sorted chronologically."),
            ("02", "Feature Engineering", "Daily returns, 20D annualized volatility, 20D momentum, Price/SMA20, and Wilder RSI(14)."),
            ("03", "80 / 20 Chronological Split", "Scalers & models fit strictly on first 2,298 days; evaluated on 575 unseen days."),
            ("04", "3 Unsupervised Models", "K-Means (hard), GMM (soft elliptical), and 4-state Gaussian HMM (temporal)."),
            ("05", "Causal Filtering & Forecast", "Forward-algorithm posterior filtering drives the live Aʰ Markov simulator."),
        ]
        for num, title, desc in steps:
            st.markdown(
                f"<div class='mp-card' style='padding:0.6rem 0.85rem;margin-bottom:0.45rem;display:flex;gap:0.75rem;align-items:flex-start;'>"
                f"<span style='font-family:ui-monospace,monospace;font-size:0.72rem;font-weight:700;color:#38bdf8;"
                f"background:rgba(56,189,248,0.14);padding:0.15rem 0.45rem;border-radius:6px;'>{num}</span>"
                f"<div><strong style='font-size:0.8rem;color:#f1f5f9;'>{title}</strong>"
                f"<div style='font-size:0.73rem;color:#8b9bb4;'>{desc}</div></div></div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 5: DATA EXPLORER
# ===========================================================================
with tab_data:
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        date_q = st.text_input("Search date (e.g. 2020-03)", "")
    with f2:
        year_opts = ["All"] + sorted(master["year"].unique().tolist(), reverse=True)
        year_sel = st.selectbox("Year", year_opts)
    with f3:
        reg_sel = st.selectbox("HMM Regime", ["All"] + state_labels)
    with f4:
        split_sel = st.selectbox("Split", ["All", "Train (80%)", "Test (20%)"])

    fdf = master.copy()
    if date_q.strip():
        fdf = fdf[fdf["date"].dt.strftime("%Y-%m-%d").str.contains(date_q.strip(), na=False)]
    if year_sel != "All":
        fdf = fdf[fdf["year"] == year_sel]
    if reg_sel != "All":
        fdf = fdf[fdf["hmm_regime"] == reg_sel]
    if split_sel != "All":
        fdf = fdf[fdf["split"] == split_sel]

    fdf = fdf.sort_values("date", ascending=False)

    export_df = pd.DataFrame(
        {
            "Date": fdf["date"].dt.strftime("%Y-%m-%d"),
            "Close": fdf["close"].round(2),
            "Daily Ret (%)": (fdf["daily_return"] * 100).round(2),
            "Vol 20D (%)": (fdf["volatility_20"] * 100).round(1),
            "Momentum 20D (%)": (fdf["momentum_20"] * 100).round(2),
            "RSI (14)": fdf["rsi_14"].round(1),
            "HMM Regime": fdf["hmm_regime"],
            "HMM Conf (%)": (fdf["hmm_confidence"] * 100).round(1),
            "GMM Regime": fdf["gmm_regime_name"],
            "K-Means Regime": fdf["kmeans_regime_name"],
            "Split": fdf["split"],
        }
    )

    hleft, hright = st.columns([3, 1])
    with hleft:
        st.caption(f"Showing **{len(export_df):,}** matching trading sessions (newest first)")
    with hright:
        st.download_button(
            label=f"Download CSV ({len(export_df)})",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="marketpulse_nifty50_filtered.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(export_df, hide_index=True, width="stretch", height=520)

st.divider()
st.caption(
    f"**MarketPulse** · NIFTY 50 ({master['date'].iloc[0].strftime('%d %b %Y')} – "
    f"{master['date'].iloc[-1].strftime('%d %b %Y')}) · {len(master):,} observations · "
    "Built with Streamlit & Plotly · [priyanshisharma11/Market-Pulse](https://github.com/priyanshisharma11/Market-Pulse)"
)
