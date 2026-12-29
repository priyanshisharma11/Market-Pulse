"""Export compact, verified JSON datasets for the MarketPulse web frontend.

Reads the repository's precomputed CSVs and the trained HMM transition matrix
(from saved_models/hmm_model.pkl if present, otherwise decoded verbatim from
visualization/hmm_transition_heatmap.html) and writes typed JSON files to
frontend/public/data/.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "evaluation"
VIS_DIR = ROOT / "visualization"
OUT_DIR = ROOT / "frontend" / "public" / "data"

FEATURES = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14",
]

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


def load_transition_matrix(state_labels: list[str]) -> tuple[np.ndarray, str]:
    """Load the exact 4x4 HMM transition probability matrix."""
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

    # Sanity check axis ordering against HTML labels
    label_match = re.search(r'"x":(\[[^\]]+\])', html)
    if label_match:
        html_labels = json.loads(label_match.group(1))
        if html_labels != state_labels:
            raise ValueError(f"Label mismatch: {html_labels} != {state_labels}")

    return matrix, "visualization/hmm_transition_heatmap.html"


def safe_round(val: Any, digits: int = 6) -> float | None:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    return round(float(val), digits)


def build_profile_stats(
    df: pd.DataFrame,
    regime_col: str,
    names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(df)
    grouped = df.groupby(regime_col)

    for key, group in grouped:
        if names is not None:
            state_id = int(key)
            name = names[state_id]
        else:
            name = str(key)
            state_id = int(group["hmm_state"].iloc[0])

        ret = group["daily_return"].astype(float)
        vol = group["volatility_20"].astype(float)
        mom = group["momentum_20"].astype(float)
        sma = group["price_sma20_ratio"].astype(float)
        rsi = group["rsi_14"].astype(float)

        ann_return = float(ret.mean() * 252)
        ann_vol = float(vol.mean())
        sharpe_proxy = ann_return / float(ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0

        rows.append(
            {
                "id": state_id,
                "regime": name,
                "count": int(len(group)),
                "share": safe_round(len(group) / total, 4),
                "avgDailyReturn": safe_round(ret.mean(), 6),
                "annualizedReturn": safe_round(ann_return, 4),
                "avgVolatility": safe_round(ann_vol, 4),
                "avgMomentum20": safe_round(mom.mean(), 4),
                "avgPriceSma20Ratio": safe_round(sma.mean(), 4),
                "avgRsi14": safe_round(rsi.mean(), 2),
                "sharpeProxy": safe_round(sharpe_proxy, 2),
                "minDailyReturn": safe_round(ret.min(), 4),
                "maxDailyReturn": safe_round(ret.max(), 4),
                "winRate": safe_round(float((ret > 0).mean()), 4),
            }
        )

    rows.sort(key=lambda r: r["id"])
    return rows


def compute_stationary_distribution(matrix: np.ndarray) -> np.ndarray:
    """Compute stationary distribution pi satisfying pi @ A = pi, sum(pi) = 1."""
    eigvals, eigvecs = np.linalg.eig(matrix.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi = np.real(eigvecs[:, idx])
    if pi.sum() < 0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    return pi / pi.sum()


def compute_run_lengths(series: pd.Series) -> dict[str, dict[str, Any]]:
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

    out: dict[str, dict[str, Any]] = {}
    for regime, lengths in stats.items():
        arr = np.array(lengths, dtype=float)
        out[regime] = {
            "episodes": int(len(arr)),
            "avgDays": round(float(arr.mean()), 1),
            "medianDays": round(float(np.median(arr)), 1),
            "maxDays": int(arr.max()),
        }
    return out


def compute_drawdowns(close: pd.Series) -> tuple[pd.Series, float, int]:
    running_max = close.cummax()
    dd = close / running_max - 1.0
    max_dd = float(dd.min())
    max_dd_idx = int(dd.idxmin())
    return dd, max_dd, max_dd_idx


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hmm = pd.read_csv(DATA_DIR / "hmm_regimes.csv")
    gmm = pd.read_csv(DATA_DIR / "gmm_regimes.csv")
    km = pd.read_csv(DATA_DIR / "kmeans_regimes.csv")
    tf = pd.read_csv(DATA_DIR / "transition_forecast.csv")
    model_comp = pd.read_csv(EVAL_DIR / "model_comparison.csv")
    test_preds = pd.read_csv(EVAL_DIR / "test_regime_predictions.csv")

    for frame in (hmm, gmm, km):
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame.sort_values("date", inplace=True)
        frame.reset_index(drop=True, inplace=True)

    # Verify alignment across models
    assert len(hmm) == len(gmm) == len(km), "Model CSV lengths differ!"
    assert (hmm["date"] == gmm["date"]).all() and (hmm["date"] == km["date"]).all(), (
        "Model CSV dates are not aligned!"
    )

    state_labels = [
        str(hmm.loc[hmm["hmm_state"] == i, "hmm_regime"].iloc[0])
        for i in range(4)
    ]

    transmat, transmat_source = load_transition_matrix(state_labels)
    row_sums = transmat.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), f"Transition rows do not sum to 1: {row_sums}"

    # Verify exact reproduction of transition_forecast.csv
    p0 = hmm.iloc[-1][[f"hmm_probability_{i}" for i in range(4)]].to_numpy(dtype=float)
    p0 = p0 / p0.sum()
    for days in (1, 5, 20):
        pred = p0 @ np.linalg.matrix_power(transmat, days)
        pred = pred / pred.sum()
        csv_vals = tf[tf["trading_days"] == days].sort_values("state")["probability"].to_numpy(dtype=float)
        max_diff = float(np.max(np.abs(pred - csv_vals)))
        assert max_diff < 1e-9, f"Forecast mismatch at {days}d: max_diff={max_diff}"
    print(f"Verified transition matrix from {transmat_source} (matches CSV < 1e-9).")

    # Compute drawdowns & cumulative stats
    dd_series, max_dd, max_dd_idx = compute_drawdowns(hmm["close"])
    split_index = int(len(hmm) * 0.80)
    split_date = str(hmm.iloc[split_index]["date"])

    # Compute rolling 60-day annualized return for context
    first_close = float(hmm["close"].iloc[0])
    last_close = float(hmm["close"].iloc[-1])
    prev_close = float(hmm["close"].iloc[-2])
    years = (pd.to_datetime(hmm["date"].iloc[-1]) - pd.to_datetime(hmm["date"].iloc[0])).days / 365.25
    cagr = (last_close / first_close) ** (1.0 / years) - 1.0

    # Expected regime duration = 1 / (1 - A_ii)
    expected_durations = {
        state_labels[i]: round(float(1.0 / (1.0 - transmat[i, i])), 1)
        for i in range(4)
    }
    stationary = compute_stationary_distribution(transmat)

    # Current regime streak
    latest_regime = str(hmm["hmm_regime"].iloc[-1])
    streak = 0
    for val in reversed(hmm["hmm_regime"].tolist()):
        if val == latest_regime:
            streak += 1
        else:
            break

    # Cross-model agreement on full & test sets
    # Normalize labels into semantic buckets for intuition
    hmm_norm = hmm["hmm_regime"].replace({"High Volatility": "Extreme / High Vol"})
    gmm_norm = gmm["gmm_regime"].map(GMM_NAMES).replace(
        {"Weak / Bearish": "Bearish", "Extreme Bearish": "Extreme / High Vol"}
    )
    km_norm = km["regime"].map(KMEANS_NAMES).replace(
        {"Extreme Bearish": "Extreme / High Vol"}
    )

    test_slice = slice(split_index, len(hmm))
    agreement = {
        "hmmVsGmmFull": round(float((hmm_norm == gmm_norm).mean()), 4),
        "hmmVsKmeansFull": round(float((hmm_norm == km_norm).mean()), 4),
        "gmmVsKmeansFull": round(float((gmm_norm == km_norm).mean()), 4),
        "hmmVsGmmTest": round(float((hmm_norm.iloc[test_slice] == gmm_norm.iloc[test_slice]).mean()), 4),
        "hmmVsKmeansTest": round(float((hmm_norm.iloc[test_slice] == km_norm.iloc[test_slice]).mean()), 4),
        "gmmVsKmeansTest": round(float((gmm_norm.iloc[test_slice] == km_norm.iloc[test_slice]).mean()), 4),
    }

    # Feature correlation matrix
    corr_features = [
        "daily_return",
        "volatility_20",
        "momentum_20",
        "price_sma20_ratio",
        "rsi_14",
    ]
    corr_df = hmm[corr_features].corr()
    correlation = {
        "features": corr_features,
        "matrix": [[round(float(corr_df.loc[r, c]), 3) for c in corr_features] for r in corr_features],
    }

    # Model evaluation summary
    eval_models = []
    for _, row in model_comp.iterrows():
        eval_models.append(
            {
                "model": str(row["Model"]),
                "testSilhouette": safe_round(row["Test Silhouette"], 4),
                "testLogScore": safe_round(row["Test Log Score"], 4),
            }
        )

    # Test-period regime distribution across models
    test_dist = {
        "kmeans": {
            KMEANS_NAMES[int(k)]: int(v)
            for k, v in test_preds["kmeans_regime"].value_counts().sort_index().items()
        },
        "gmm": {
            GMM_NAMES[int(k)]: int(v)
            for k, v in test_preds["gmm_regime"].value_counts().sort_index().items()
        },
        "hmm": {
            state_labels[int(k)]: int(v)
            for k, v in test_preds["hmm_state"].value_counts().sort_index().items()
        },
    }

    # Compute HMM regime transition counts observed in historical series
    obs_counts = np.zeros((4, 4), dtype=int)
    states_arr = hmm["hmm_state"].to_numpy(dtype=int)
    for a, b in zip(states_arr[:-1], states_arr[1:]):
        obs_counts[a, b] += 1

    # Notable stress / regime events in the dataset
    def best_event(mask: pd.Series, label: str, description: str, sort_col: str = "volatility_20", asc: bool = False) -> dict[str, Any] | None:
        sub = hmm[mask]
        if sub.empty:
            return None
        row = sub.sort_values(sort_col, ascending=asc).iloc[0]
        return {
            "label": label,
            "date": str(row["date"]),
            "close": round(float(row["close"]), 2),
            "dailyReturn": round(float(row["daily_return"]), 4),
            "volatility20": round(float(row["volatility_20"]), 4),
            "rsi14": round(float(row["rsi_14"]), 1),
            "regime": str(row["hmm_regime"]),
            "description": description,
        }

    events = [
        e
        for e in [
            best_event(
                (hmm["date"] >= "2020-02-01") & (hmm["date"] <= "2020-05-31"),
                "COVID-19 Volatility Shock",
                "Peak pandemic drawdown and historic volatility spike across Indian equities.",
                "volatility_20",
                False,
            ),
            best_event(
                (hmm["date"] >= "2022-01-01") & (hmm["date"] <= "2022-08-31"),
                "2022 Global Tightening",
                "Inflation shock and rate-hike cycle pushed NIFTY 50 into sustained bearish stress.",
                "volatility_20",
                False,
            ),
            best_event(
                (hmm["date"] >= "2024-05-01") & (hmm["date"] <= "2024-07-01"),
                "2024 Election Volatility",
                "Sharp single-day spike in realized volatility around general election results.",
                "daily_return",
                True,
            ),
            best_event(
                (hmm["date"] >= "2024-09-01") & (hmm["date"] <= "2024-12-31"),
                "2024 All-Time High Peak",
                "Strong multi-quarter bullish trend preceding late-2024 consolidation.",
                "close",
                False,
            ),
            best_event(
                pd.Series(True, index=hmm.index),
                "Dataset Record High",
                "Highest closing level recorded across the full NIFTY 50 sample window.",
                "close",
                False,
            ),
        ]
        if e is not None
    ]

    # Build forecast horizon series (1..30 days) for instant rendering
    horizon_curve = []
    for h in range(0, 31):
        probs = p0 if h == 0 else (p0 @ np.linalg.matrix_power(transmat, h))
        probs = probs / probs.sum()
        entry: dict[str, Any] = {"day": h}
        for i, lbl in enumerate(state_labels):
            entry[lbl] = round(float(probs[i]), 5)
        horizon_curve.append(entry)

    # Compact summary JSON
    latest = hmm.iloc[-1]
    summary = {
        "meta": {
            "asset": "NIFTY 50",
            "ticker": "^NSEI",
            "totalObservations": int(len(hmm)),
            "trainObservations": split_index,
            "testObservations": int(len(hmm) - split_index),
            "startDate": str(hmm["date"].iloc[0]),
            "endDate": str(hmm["date"].iloc[-1]),
            "splitDate": split_date,
            "yearsCovered": round(years, 2),
            "features": FEATURES,
            "transitionMatrixSource": transmat_source,
        },
        "snapshot": {
            "date": str(latest["date"]),
            "close": round(float(latest["close"]), 2),
            "prevClose": round(prev_close, 2),
            "dailyChange": round(float(latest["close"] - prev_close), 2),
            "dailyReturn": round(float(latest["daily_return"]), 6),
            "volatility20": round(float(latest["volatility_20"]), 4),
            "momentum20": round(float(latest["momentum_20"]), 4),
            "priceSma20Ratio": round(float(latest["price_sma20_ratio"]), 4),
            "sma20": round(float(latest["sma_20"]), 2),
            "sma50": round(float(latest["sma_50"]), 2),
            "rsi14": round(float(latest["rsi_14"]), 2),
            "drawdown": round(float(dd_series.iloc[-1]), 4),
            "hmmRegime": latest_regime,
            "hmmState": int(latest["hmm_state"]),
            "hmmConfidence": round(float(p0[int(latest["hmm_state"])]), 4),
            "currentStreakDays": streak,
            "gmmRegime": GMM_NAMES[int(gmm["gmm_regime"].iloc[-1])],
            "gmmConfidence": round(float(gmm.iloc[-1][f"gmm_probability_{int(gmm['gmm_regime'].iloc[-1])}"]), 4),
            "kmeansRegime": KMEANS_NAMES[int(km["regime"].iloc[-1])],
            "cagr": round(cagr, 4),
            "totalReturn": round(last_close / first_close - 1.0, 4),
            "maxDrawdown": round(max_dd, 4),
            "maxDrawdownDate": str(hmm.loc[max_dd_idx, "date"]),
            "allTimeHigh": round(float(hmm["close"].max()), 2),
            "allTimeHighDate": str(hmm.loc[hmm["close"].idxmax(), "date"]),
            "avgAnnualizedVol": round(float(hmm["volatility_20"].mean()), 4),
            "currentProbabilities": {
                state_labels[i]: round(float(p0[i]), 6) for i in range(4)
            },
        },
        "models": {
            "hmm": {
                "labels": state_labels,
                "profiles": build_profile_stats(hmm, "hmm_regime", None),
                "runLengths": compute_run_lengths(hmm["hmm_regime"]),
                "expectedDurations": expected_durations,
                "stationaryDistribution": {
                    state_labels[i]: round(float(stationary[i]), 4) for i in range(4)
                },
                "transitionMatrix": [[round(float(v), 6) for v in row] for row in transmat],
                "observedTransitionCounts": obs_counts.tolist(),
            },
            "gmm": {
                "labels": [GMM_NAMES[i] for i in range(4)],
                "profiles": build_profile_stats(gmm, "gmm_regime", GMM_NAMES),
                "runLengths": compute_run_lengths(gmm["gmm_regime"].map(GMM_NAMES)),
            },
            "kmeans": {
                "labels": [KMEANS_NAMES[i] for i in range(4)],
                "profiles": build_profile_stats(km, "regime", KMEANS_NAMES),
                "runLengths": compute_run_lengths(km["regime"].map(KMEANS_NAMES)),
            },
        },
        "forecast": {
            "horizons": [
                {
                    "label": str(h_name),
                    "days": int(days),
                    "probabilities": {
                        str(r["regime"]): round(float(r["probability"]), 6)
                        for _, r in grp.iterrows()
                    },
                }
                for (h_name, days), grp in tf.groupby(["forecast_horizon", "trading_days"], sort=False)
            ],
            "curve": horizon_curve,
        },
        "evaluation": {
            "comparison": eval_models,
            "agreement": agreement,
            "testDistribution": test_dist,
            "correlation": correlation,
        },
        "events": events,
    }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, separators=(",", ":")), encoding="utf-8")

    # Compact columnar timeseries JSON (much smaller than array of objects!)
    timeseries = {
        "dates": hmm["date"].tolist(),
        "close": [round(float(v), 2) for v in hmm["close"]],
        "open": [round(float(v), 2) for v in hmm["open"]],
        "high": [round(float(v), 2) for v in hmm["high"]],
        "low": [round(float(v), 2) for v in hmm["low"]],
        "sma20": [round(float(v), 2) for v in hmm["sma_20"]],
        "sma50": [round(float(v), 2) for v in hmm["sma_50"]],
        "dailyReturn": [round(float(v), 5) for v in hmm["daily_return"]],
        "volatility20": [round(float(v), 4) for v in hmm["volatility_20"]],
        "momentum20": [round(float(v), 4) for v in hmm["momentum_20"]],
        "priceSma20Ratio": [round(float(v), 4) for v in hmm["price_sma20_ratio"]],
        "rsi14": [round(float(v), 2) for v in hmm["rsi_14"]],
        "drawdown": [round(float(v), 4) for v in dd_series],
        "hmmState": [int(v) for v in hmm["hmm_state"]],
        "hmmProb": [
            [round(float(v), 4) for v in hmm[f"hmm_probability_{i}"]]
            for i in range(4)
        ],
        "gmmState": [int(v) for v in gmm["gmm_regime"]],
        "gmmProb": [
            [round(float(v), 4) for v in gmm[f"gmm_probability_{i}"]]
            for i in range(4)
        ],
        "kmeansState": [int(v) for v in km["regime"]],
    }

    ts_path = OUT_DIR / "timeseries.json"
    ts_path.write_text(json.dumps(timeseries, separators=(",", ":")), encoding="utf-8")

    # Compute annual returns table for summary insights
    hmm_y = hmm.copy()
    hmm_y["year"] = hmm_y["date"].str.slice(0, 4)
    annual = []
    for year, grp in hmm_y.groupby("year"):
        ret = float(grp["close"].iloc[-1] / grp["close"].iloc[0] - 1.0)
        dom = str(grp["hmm_regime"].value_counts().idxmax())
        vol = float(grp["volatility_20"].mean())
        counts = {lbl: int((grp["hmm_regime"] == lbl).sum()) for lbl in state_labels}
        annual.append(
            {
                "year": year,
                "return": round(ret, 4),
                "avgVolatility": round(vol, 4),
                "dominantRegime": dom,
                "days": int(len(grp)),
                "regimeCounts": counts,
            }
        )

    annual_path = OUT_DIR / "annual.json"
    annual_path.write_text(json.dumps(annual, separators=(",", ":")), encoding="utf-8")

    print(
        f"Exported summary.json ({os.path.getsize(summary_path)/1024:.1f} KB), "
        f"timeseries.json ({os.path.getsize(ts_path)/1024:.1f} KB), "
        f"annual.json ({os.path.getsize(annual_path)/1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
