import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.metrics import silhouette_score
from scipy.special import logsumexp

# ==========================================
# 1. LOAD DATA
# ==========================================

DATA_PATH = "data/processed/processed_data.csv"

FEATURES = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14"
]

df = pd.read_csv(DATA_PATH)

date_column = next(
    (c for c in ["date", "datetime", "Date", "Datetime"] if c in df.columns),
    None
)

if date_column:
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)

df = df.dropna(subset=FEATURES).reset_index(drop=True)

X = df[FEATURES].values

# Same chronological split as our training scripts
split_index = int(len(X) * 0.80)

X_train = X[:split_index]
X_test = X[split_index:]

print("Total observations:", len(X))
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

kmeans = joblib.load("saved_models/kmeans_model.pkl")
kmeans_scaler = joblib.load("saved_models/kmeans_scaler.pkl")

gmm = joblib.load("saved_models/gmm_model.pkl")
gmm_scaler = joblib.load("saved_models/gmm_scaler.pkl")

hmm_saved = joblib.load("saved_models/hmm_model.pkl")

hmm = hmm_saved["model"]
hmm_scaler = hmm_saved["scaler"]

# Transform test observations using each model's
# own scaler, fitted on training data only.

X_test_kmeans = kmeans_scaler.transform(X_test)
X_test_gmm = gmm_scaler.transform(X_test)

X_train_hmm = hmm_scaler.transform(X_train)
X_test_hmm = hmm_scaler.transform(X_test)

# ==========================================
# 3. EVALUATE K-MEANS
# ==========================================

print("\nEvaluating K-Means...")

kmeans_test_labels = kmeans.predict(X_test_kmeans)

kmeans_silhouette = silhouette_score(
    X_test_kmeans,
    kmeans_test_labels
)

# Average squared distance from each test point
# to its assigned cluster centre.
kmeans_distances = kmeans.transform(X_test_kmeans)

kmeans_inertia = np.sum(
    np.min(kmeans_distances, axis=1) ** 2
)

print("Test silhouette score:", round(kmeans_silhouette, 4))
print("Test inertia:", round(kmeans_inertia, 4))

# ==========================================
# 4. EVALUATE GMM
# ==========================================

print("\nEvaluating GMM...")

gmm_test_labels = gmm.predict(X_test_gmm)

gmm_silhouette = silhouette_score(
    X_test_gmm,
    gmm_test_labels
)

# Average log-likelihood of unseen observations
gmm_avg_log_likelihood = np.mean(
    gmm.score_samples(X_test_gmm)
)

print("Test silhouette score:", round(gmm_silhouette, 4))
print(
    "Average test log-likelihood:",
    round(gmm_avg_log_likelihood, 4)
)

# ==========================================
# 5. EVALUATE HMM
# ==========================================

print("\nEvaluating HMM...")

# Calculate the filtered state distribution at the
# end of training, then carry it into the test period.

log_A = np.log(np.maximum(hmm.transmat_, 1e-300))

train_emissions = hmm._compute_log_likelihood(X_train_hmm)
test_emissions = hmm._compute_log_likelihood(X_test_hmm)

log_alpha = (
    np.log(np.maximum(hmm.startprob_, 1e-300))
    + train_emissions[0]
)

log_alpha -= logsumexp(log_alpha)

for t in range(1, len(train_emissions)):

    log_alpha = (
        logsumexp(
            log_alpha[:, np.newaxis] + log_A,
            axis=0
        )
        + train_emissions[t]
    )

    log_alpha -= logsumexp(log_alpha)

# Predict each test observation from the previous
# filtered state distribution and transition matrix.

hmm_predictive_log_scores = []
hmm_test_states = []

for t in range(len(test_emissions)):

    predicted_log_state = logsumexp(
        log_alpha[:, np.newaxis] + log_A,
        axis=0
    )

    log_joint = predicted_log_state + test_emissions[t]

    log_probability = logsumexp(log_joint)

    hmm_predictive_log_scores.append(log_probability)

    # Update the filtered state probabilities after
    # observing this day's features.
    log_alpha = log_joint - log_probability

    hmm_test_states.append(int(np.argmax(log_alpha)))

hmm_avg_predictive_log_score = np.mean(
    hmm_predictive_log_scores
)

print(
    "Average one-step predictive log score:",
    round(hmm_avg_predictive_log_score, 4)
)

print("Test state distribution:")

print(
    pd.Series(hmm_test_states)
    .value_counts()
    .sort_index()
)

# ==========================================
# 6. CREATE MODEL COMPARISON TABLE
# ==========================================

results = pd.DataFrame({
    "Model": ["K-Means", "GMM", "HMM"],

    "Test Silhouette": [
        kmeans_silhouette,
        gmm_silhouette,
        np.nan
    ],

    "Test Log Score": [
        np.nan,
        gmm_avg_log_likelihood,
        hmm_avg_predictive_log_score
    ]
})

print("\nMODEL EVALUATION SUMMARY")
print(results.round(4).to_string(index=False))

# ==========================================
# 7. SAVE EVALUATION RESULTS
# ==========================================

os.makedirs("evaluation", exist_ok=True)

results.to_csv(
    "evaluation/model_comparison.csv",
    index=False
)

# Save test-period regime predictions too.
test_results = pd.DataFrame({
    "actual_date": (
        df[date_column].iloc[split_index:].values
        if date_column else np.arange(len(X_test))
    ),
    "kmeans_regime": kmeans_test_labels,
    "gmm_regime": gmm_test_labels,
    "hmm_state": hmm_test_states
})

test_results.to_csv(
    "evaluation/test_regime_predictions.csv",
    index=False
)

# ==========================================
# 8. VISUALISE SILHOUETTE COMPARISON
# ==========================================

silhouette_data = results.dropna(
    subset=["Test Silhouette"]
)

fig = px.bar(
    silhouette_data,
    x="Model",
    y="Test Silhouette",
    text="Test Silhouette",
    title="K-Means vs GMM - Test Silhouette Score",
    labels={"Test Silhouette": "Silhouette Score"},
    range_y=[-1, 1]
)

fig.update_traces(
    texttemplate="%{text:.4f}",
    textposition="outside"
)

fig.update_layout(
    template="plotly_dark"
)

fig.write_html(
    "evaluation/model_comparison.html"
)

print("\nEvaluation completed successfully!")

print("1. evaluation/model_comparison.csv")
print("2. evaluation/test_regime_predictions.csv")
print("3. evaluation/model_comparison.html")