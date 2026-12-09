"""Artifact-driven research dashboard; model access is inference-only."""

import ast
import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

try:
    from features import FEATURES, build_features
except ModuleNotFoundError as error:
    if error.name != "features":
        raise
    from app.features import FEATURES, build_features


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_HOUR_PATH = ROOT_DIR / "data" / "raw" / "hour.csv"
MODEL_PATH = REPORTS_DIR / "best_bike_demand_model.joblib"

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER = {
    1: "Clear",
    2: "Mist / cloudy",
    3: "Light rain / snow",
    4: "Heavy rain / snow",
}
COLORS = {
    "XGBoost": "#2a9d8f",
    "Gradient Boosting": "#e9c46a",
    "Random Forest": "#457b9d",
    "Linear Regression": "#e76f51",
}
PAGES = [
    "Overview & Executive Summary",
    "Interactive Demand Simulator",
    "Data & Cyclical Encoding Explorer",
    "Hyperparameter Tuning Diagnostics",
    "Model Comparison & Ablation",
    "Error Analysis & Residual Diagnostics",
    "Global Interpretability",
    "Discussion, Limitations & Conclusion",
]

st.set_page_config(
    page_title="Bike-Sharing Demand Research Dashboard",
    page_icon="🚲",
    layout="wide",
)


@st.cache_resource
def load_model(model_path: str):
    pipeline = joblib.load(model_path)
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    return pipeline, explainer


@st.cache_data(show_spinner=False)
def load_csv(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner="Running cached test-set inference...")
def load_test_predictions(
    _model, x_path: str, y_path: str, artifact_version: tuple
) -> pd.DataFrame:
    X_test = pd.read_csv(x_path)
    y_test = pd.read_csv(y_path).iloc[:, 0].to_numpy()
    predictions = np.asarray(_model.predict(X_test), dtype=float).reshape(-1)

    frame = X_test.copy()
    frame["actual"] = y_test
    frame["predicted"] = predictions
    frame["residual"] = frame["actual"] - frame["predicted"]
    frame["abs_error"] = frame["residual"].abs()
    frame["hour"] = (
        np.rint(
            np.mod(
                np.arctan2(frame["sin_hour"], frame["cos_hour"]),
                2 * np.pi,
            )
            * 24
            / (2 * np.pi)
        ).astype(int)
        % 24
    )
    frame["workingday_label"] = np.where(
        frame["workingday"] == 1, "Working day", "Non-working day"
    )
    weather_columns = [f"weather_{number}" for number in range(1, 5)]
    frame["weather"] = (
        frame[weather_columns].to_numpy().argmax(axis=1) + 1
    )
    return frame


@st.cache_data(show_spinner="Calculating cached SHAP values for a test sample...")
def load_shap_sample(
    _model, _explainer, x_path: str, artifact_version: tuple
):
    X_test = pd.read_csv(x_path)
    if len(X_test) > 500:
        X_test = X_test.sample(n=500, random_state=42).sort_index()
    transformed = _model.named_steps["preprocessor"].transform(X_test)
    values = np.asarray(_explainer.shap_values(transformed))
    if values.ndim == 3:
        values = values[:, :, 0]
    return X_test, values


def existing_csv(path: Path, label: str) -> pd.DataFrame | None:
    if not path.exists():
        st.info(f"{label} is not available at `{path}`.")
        return None
    return load_csv(str(path), path.stat().st_mtime_ns)


def existing_png(filename: str, caption: str) -> bool:
    path = FIGURES_DIR / filename
    if not path.exists():
        return False
    st.image(str(path), caption=caption, width="stretch")
    return True


def save_figure(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def model_or_warn():
    if not MODEL_PATH.exists():
        st.warning(
            "The trained pipeline is missing. Add "
            "`reports/best_bike_demand_model.joblib` to enable predictions "
            "and model-based explanations."
        )
        return None, None
    return load_model(str(MODEL_PATH))


def csv_version(*paths: Path) -> tuple:
    return tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in paths
    )


def set_preset(name: str):
    presets = {
        "Working Day Morning Rush 08:00": {
            "date": datetime.date(2012, 6, 12),
            "hour": 8,
            "holiday": False,
            "season": 2,
            "weather": 1,
            "temp": 22,
            "atemp": 22,
            "hum": 55,
            "wind": 10,
        },
        "Weekend Sunny Afternoon": {
            "date": datetime.date(2012, 7, 14),
            "hour": 14,
            "holiday": False,
            "season": 3,
            "weather": 1,
            "temp": 29,
            "atemp": 31,
            "hum": 45,
            "wind": 8,
        },
        "Rainy Winter Night": {
            "date": datetime.date(2012, 1, 8),
            "hour": 22,
            "holiday": False,
            "season": 1,
            "weather": 3,
            "temp": 2,
            "atemp": 0,
            "hum": 86,
            "wind": 20,
        },
    }
    for key, value in presets[name].items():
        st.session_state[f"sim_{key}"] = value


def build_simulator_row() -> pd.DataFrame:
    date = st.session_state["sim_date"]
    weekday = (date.weekday() + 1) % 7
    holiday = st.session_state["sim_holiday"]
    workingday = int(weekday not in (0, 6) and not holiday)
    return pd.DataFrame(
        [
            {
                "yr": int(date.year >= 2012),
                "mnth": date.month,
                "hr": st.session_state["sim_hour"],
                "holiday": int(holiday),
                "weekday": weekday,
                "workingday": workingday,
                "weathersit": st.session_state["sim_weather"],
                "season": st.session_state["sim_season"],
                "temp": st.session_state["sim_temp"] / 41,
                "atemp": st.session_state["sim_atemp"] / 50,
                "hum": st.session_state["sim_hum"] / 100,
                "windspeed": st.session_state["sim_wind"] / 67,
            }
        ]
    )


def render_overview():
    st.title(
        "Forecasting Hourly Bike-Sharing Demand: Tuned Tree Ensembles, "
        "Cyclical Time Encoding and Model Interpretability"
    )
    st.caption("Team 25 · Machine Learning (MSc, KBTU) · Week 3 experiment report")
    st.subheader("Abstract")
    st.write(
        "Short-horizon demand forecasts help bike-sharing operators position "
        "bicycles before commuting peaks. Using 17,379 hourly UCI Bike Sharing "
        "records (13,903 training and 3,476 held out), the study compares a "
        "linear baseline with Random Forest, Gradient Boosting, and XGBoost "
        "under leakage-free preprocessing, five-fold cross-validation, and "
        "two-stage hyperparameter search. Tuned XGBoost achieves a held-out "
        "RMSE of 37.38 bikes/hour (R² = 0.956), a 61.6% reduction in RMSE "
        "relative to linear regression. Cyclical encoding is decisive for "
        "linear regression but offers only small, noisy gains for tree models "
        "and slightly reverses for XGBoost on the held-out split."
    )
    st.markdown(
        "**Research question:** Does encoding hour and month with sine/cosine "
        "features outperform ordinal integer encoding? "
        "**Conclusion: partially supported.**"
    )

    comparison = existing_csv(REPORTS_DIR / "model_comparison.csv", "Model metrics")
    if comparison is not None:
        xgb = comparison.loc[comparison["Model"] == "XGBoost"].iloc[0]
        linear = comparison.loc[
            comparison["Model"] == "Linear Regression"
        ].iloc[0]
        improvement = 100 * (1 - xgb["Test RMSE"] / linear["Test RMSE"])
        cards = st.columns(4)
        cards[0].metric("Best model", "Tuned XGBoost")
        cards[1].metric("Test RMSE", f"{xgb['Test RMSE']:.2f} bikes/h")
        cards[2].metric("Test R²", f"{xgb['Test R²']:.3f}")
        cards[3].metric("RMSE reduction vs. linear", f"{improvement:.1f}%")

    st.subheader("Table 1 · Key findings")
    findings = pd.DataFrame(
        [
            {
                "Finding": "Tuned XGBoost is the best model.",
                "Evidence": "Test RMSE 37.4 bikes/h; R² 0.956.",
            },
            {
                "Finding": "Tuning gains vary by model.",
                "Evidence": "Gradient Boosting −36.6%; XGBoost −7.7%; Random Forest −2.5% CV RMSE.",
            },
            {
                "Finding": "Cyclical encoding is partially supported.",
                "Evidence": "Clear for linear regression; small tree CV gains; XGBoost test result reverses by 0.07 RMSE.",
            },
            {
                "Finding": "Removing tuning increases error.",
                "Evidence": "The report's ablation summary attributes about +2.8 RMSE to removing tuning.",
            },
            {
                "Finding": "Errors concentrate in difficult conditions.",
                "Evidence": "Working-day commute peaks, adverse weather, and high-demand hours.",
            },
            {
                "Finding": "Global explanations agree.",
                "Evidence": "SHAP and permutation importance rank agreement: ρ = 0.96.",
            },
        ]
    )
    st.dataframe(findings, hide_index=True, width="stretch")


def render_simulator(model, explainer):
    st.title("Interactive Demand Simulator & Local SHAP")
    st.write(
        "Choose an hour in the sidebar, or use one of its scenario presets. "
        "The saved XGBoost pipeline is used for inference only."
    )
    if model is None or explainer is None:
        return

    source_row = build_simulator_row()
    X = build_features(source_row)
    prediction = max(float(model.predict(X)[0]), 0.0)
    base_value = float(np.ravel(explainer.expected_value)[0])
    is_rush = bool(X["rush_hour"].iloc[0])

    metrics = st.columns(3)
    metrics[0].metric("Predicted rentals", f"{prediction:.0f} bikes/hour")
    metrics[1].metric("Average model baseline", f"{base_value:.0f} bikes/hour")
    metrics[2].metric("Rush hour", "Yes" if is_rush else "No")
    st.caption(
        f"{source_row.iloc[0]['hr']:02.0f}:00 · "
        f"{'Working day' if source_row.iloc[0]['workingday'] else 'Non-working day'} · "
        f"{WEATHER[int(source_row.iloc[0]['weathersit'])]} · "
        f"{SEASONS[int(source_row.iloc[0]['season'])]}"
    )

    transformed = model.named_steps["preprocessor"].transform(X)
    values = np.asarray(explainer.shap_values(transformed)).reshape(-1)
    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=X.iloc[0].to_numpy(),
        feature_names=FEATURES,
    )
    st.subheader("Why did the model make this prediction?")
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    save_figure(fig)
    top_three = pd.Series(values, index=FEATURES).sort_values(
        key=np.abs, ascending=False
    ).head(3)
    st.write(
        "Largest local contributors (positive values raise the prediction): "
        + ", ".join(f"`{feature}` ({value:+.1f})" for feature, value in top_three.items())
    )


def render_data_explorer():
    st.title("Data & Cyclical Encoding Explorer")
    feature_groups = pd.DataFrame(
        [
            ("Calendar state", "yr, holiday, workingday", 3),
            ("Continuous weather", "temp, atemp, hum, windspeed", 4),
            ("Weather situation (one-hot)", "weather_1 … weather_4", 4),
            ("Season (one-hot)", "season_1 … season_4", 4),
            ("Weekday (one-hot)", "weekday_0 … weekday_6", 7),
            ("Cyclical time", "sin_hour, cos_hour, sin_month, cos_month", 4),
            ("Engineered interactions", "rush_hour, temp_hum", 2),
        ],
        columns=["Feature group", "Features", "Count"],
    )
    st.subheader("Table 2 · 28 engineered features")
    st.dataframe(feature_groups, hide_index=True, width="stretch")
    st.caption("The seven group counts sum to the 28-column engineered matrix.")

    raw = existing_csv(RAW_HOUR_PATH, "Raw hourly data")
    if raw is None:
        raw = existing_csv(
            PROCESSED_DIR / "bike_sharing_engineered.csv",
            "Processed hourly data",
        )
    if raw is not None and "cnt" in raw.columns:
        target = pd.to_numeric(raw["cnt"], errors="coerce").dropna()
        stats = st.columns(4)
        stats[0].metric("Hourly records", f"{len(target):,}")
        stats[1].metric("Mean rentals", f"{target.mean():.1f}")
        stats[2].metric("Median rentals", f"{target.median():.0f}")
        stats[3].metric("Mean log1p(cnt)", f"{np.log1p(target).mean():.3f}")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(target, bins=45, color="#457b9d", alpha=0.85)
        axes[0].set(title="Hourly demand (cnt)", xlabel="Rentals/hour", ylabel="Records")
        axes[1].hist(np.log1p(target), bins=45, color="#2a9d8f", alpha=0.85)
        axes[1].set(
            title="Log-transformed demand (log1p(cnt))",
            xlabel="log1p(rentals/hour)",
            ylabel="Records",
        )
        fig.tight_layout()
        save_figure(fig)
    else:
        st.info("A dataset with the `cnt` target is needed to draw Figure 1.")

    st.subheader("Figure 2 · Explore cyclical hour encoding")
    selected_hour = st.slider("Select an hour", 0, 23, 8, key="cycle_hour")
    if raw is not None and {"hr", "workingday", "cnt"}.issubset(raw.columns):
        profile = raw.groupby(["workingday", "hr"], as_index=False)["cnt"].mean()
        working = profile.loc[profile["workingday"] == 1].set_index("hr")["cnt"]
        nonworking = profile.loc[profile["workingday"] == 0].set_index("hr")["cnt"]
    else:
        working = pd.Series(np.zeros(24), index=np.arange(24))
        nonworking = pd.Series(np.zeros(24), index=np.arange(24))
        st.info("Demand-by-hour profiles are unavailable without hourly dataset columns.")

    hours = np.arange(24)
    angles = 2 * np.pi * hours / 24
    selected_angle = 2 * np.pi * selected_hour / 24
    ordinal = np.abs(hours - 23)
    circular = np.minimum(ordinal, 24 - ordinal)
    scaled_chord = (12 / np.pi) * 2 * np.sin(np.pi * circular / 24)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(hours, working.reindex(hours).to_numpy(), "o-", label="Working day")
    axes[0].plot(hours, nonworking.reindex(hours).to_numpy(), "o-", label="Non-working day")
    axes[0].axvline(selected_hour, color="#e76f51", linestyle="--")
    axes[0].set(
        title="Mean hourly demand",
        xlabel="Hour",
        ylabel="Mean rentals/hour",
        xticks=range(0, 24, 3),
    )
    axes[0].legend()

    circle = np.linspace(0, 2 * np.pi, 300)
    axes[1].plot(np.cos(circle), np.sin(circle), color="#999999")
    axes[1].scatter(np.cos(angles), np.sin(angles), s=22, color="#457b9d")
    axes[1].scatter(
        [np.cos(selected_angle)],
        [np.sin(selected_angle)],
        s=100,
        color="#e76f51",
        label=f"Selected {selected_hour:02d}:00",
        zorder=3,
    )
    axes[1].scatter([1], [0], marker="x", s=90, color="#2a9d8f", label="00:00")
    axes[1].scatter(
        [np.cos(2 * np.pi * 23 / 24)],
        [np.sin(2 * np.pi * 23 / 24)],
        marker="x",
        s=90,
        color="#e9c46a",
        label="23:00",
    )
    axes[1].set(
        title="Hour on the unit circle",
        xlabel="cos(2πh/24)",
        ylabel="sin(2πh/24)",
        aspect="equal",
    )
    axes[1].legend(fontsize=8)

    axes[2].plot(hours, ordinal, "o--", label="Ordinal distance from 23:00")
    axes[2].plot(hours, scaled_chord, "o-", label="Scaled chord distance")
    axes[2].scatter(
        [selected_hour],
        [ordinal[selected_hour]],
        color="#e76f51",
        s=75,
        zorder=3,
    )
    axes[2].scatter(
        [selected_hour],
        [scaled_chord[selected_hour]],
        color="#e76f51",
        s=75,
        zorder=3,
    )
    axes[2].set(
        title="Distance from 23:00",
        xlabel="Hour",
        ylabel="Distance (scaled hour units)",
        xticks=range(0, 24, 3),
    )
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig)
    st.caption(
        f"At {selected_hour:02d}:00, ordinal distance from 23:00 is "
        f"{ordinal[selected_hour]} hours; circular separation is "
        f"{circular[selected_hour]} hour(s). Thus 23:00 and 00:00 are neighbors."
    )


def render_tuning():
    st.title("Hyperparameter Tuning Diagnostics")
    tuning = existing_csv(REPORTS_DIR / "tuning_summary.csv", "Tuning summary")
    if tuning is None:
        return
    st.markdown(
        "**Two-stage workflow:** broad randomized search followed by a local "
        "grid around promising settings. The saved report contains summary "
        "scores and selected parameters; raw per-configuration traces are not "
        "included in the artifact directory."
    )
    tuning["Best parameters"] = tuning["Best parameters"].map(
        lambda value: ast.literal_eval(value) if isinstance(value, str) else value
    )
    st.subheader("Table 4 · Tuning summary")
    display_tuning = tuning.copy()
    display_tuning["Best parameters"] = display_tuning["Best parameters"].map(str)
    st.dataframe(display_tuning, hide_index=True, width="stretch")

    model_name = st.selectbox(
        "Inspect a model",
        ["Random Forest", "Gradient Boosting", "XGBoost"],
        key="tuning_model",
    )
    selected = tuning.loc[tuning["Model"] == model_name].iloc[0]
    best_parameters = selected["Best parameters"]
    st.subheader(f"{model_name} · summary search trace")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(
        ["Before search", "Selected setting"],
        [selected["Pre-tuning CV RMSE"], selected["Post-tuning CV RMSE"]],
        color=["#a8a8a8", COLORS[model_name]],
    )
    axes[0].set_ylabel("5-fold CV RMSE")
    axes[0].set_title("Default vs. selected configuration")
    axes[1].bar(
        [model_name],
        [selected["Tuning time (s)"]],
        color=COLORS[model_name],
    )
    axes[1].set_ylabel("Search time (seconds)")
    axes[1].set_title(
        f"Reported RMSE reduction: {selected['Improvement (%)']:.1f}%"
    )
    fig.tight_layout()
    save_figure(fig)
    st.caption(
        "Configuration-level dots and per-parameter marginal curves are not "
        "reconstructed: the saved artifacts contain only the summary table."
    )

    st.subheader("Table 5 · Search-boundary diagnostics")
    parameter_rows = []
    for parameter, value in best_parameters.items():
        edge_note = "Not specified in saved summary"
        if model_name in {"Gradient Boosting", "XGBoost"} and parameter in {
            "n_estimators",
            "max_depth",
        }:
            edge_note = "Upper edge (reported)"
        parameter_rows.append(
            {
                "Hyperparameter": parameter,
                "Selected value": value,
                "Search boundary": edge_note,
            }
        )
    st.dataframe(pd.DataFrame(parameter_rows), hide_index=True, width="stretch")
    st.info(
        "The report specifically flags Gradient Boosting (500 trees, depth 6) "
        "and XGBoost (700 trees, depth 7) capacity settings at their upper "
        "search edges. Detailed grid ranges were not saved with this dashboard's "
        "CSV artifacts."
    )


def render_comparison():
    st.title("Model Comparison, Encoding Test & Ablation")
    comparison = existing_csv(REPORTS_DIR / "model_comparison.csv", "Model comparison")
    if comparison is not None:
        metric_options = {
            "Test RMSE (lower is better)": "Test RMSE",
            "CV RMSE (lower is better)": "CV RMSE",
            "Test MAE (lower is better)": "Test MAE",
            "CV MAE (lower is better)": "CV MAE",
            "Test R² (higher is better)": "Test R²",
            "CV R² (higher is better)": "CV R²",
            "Test MAPE (%) (lower is better)": "Test MAPE (%)",
            "CV MAPE (%) (lower is better)": "CV MAPE (%)",
        }
        chosen_metric = st.selectbox(
            "Compare models by metric",
            list(metric_options),
            key="comparison_metric",
        )
        metric = metric_options[chosen_metric]
        st.subheader("Table 6 · Model comparison")
        st.dataframe(comparison, hide_index=True, width="stretch")
        fig, ax = plt.subplots(figsize=(9, 4))
        ordered = comparison.sort_values(metric, ascending="R²" not in metric)
        ax.bar(
            ordered["Model"],
            ordered[metric],
            color=[COLORS[name] for name in ordered["Model"]],
        )
        ax.set_ylabel(metric)
        ax.set_title(chosen_metric)
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        save_figure(fig)

    st.subheader("Cyclical vs. ordinal temporal encoding")
    encoding = existing_csv(
        REPORTS_DIR / "proposal_comparison.csv",
        "Cyclical/ordinal comparison",
    )
    if encoding is not None:
        encoding["CV R² (reported)"] = encoding["CV R²"].combine_first(
            encoding["CV R2"]
        )
        encoding["Test R² (reported)"] = encoding["Test R²"].combine_first(
            encoding["Test R2"]
        )
        view = encoding[
            [
                "Model",
                "Representation",
                "CV RMSE",
                "Test RMSE",
                "CV R² (reported)",
                "Test R² (reported)",
            ]
        ].copy()
        st.dataframe(view, hide_index=True, width="stretch")
        st.markdown(
            "The proposal is **partially supported**: cyclical encoding is "
            "decisive for Linear Regression (CV RMSE 142.6 → 100.6), while "
            "tree-model CV differences are small relative to fold noise. On "
            "the held-out split, XGBoost slightly favors ordinal encoding "
            "(37.38 cyclical vs. 37.31 ordinal)."
        )
        st.caption(
            "The saved comparison contains aggregate CV/test metrics, not "
            "paired per-fold observations; fold-level points are therefore omitted."
        )

    st.subheader("Ablation study")
    st.write(
        "The report's tested variants support a clear tuning benefit, a small "
        "encoding difference for XGBoost, and no measurable benefit from the "
        "two interaction features when removed together. Individual removal "
        "of `rush_hour` and `temp_hum` was not reported separately."
    )
    ablations = pd.DataFrame(
        [
            {
                "Variant": "Remove hyperparameter tuning",
                "CV RMSE change": "Not reported in saved summary",
                "Test RMSE change": "+2.8 (reported, rounded)",
            },
            {
                "Variant": "Replace cyclical features with ordinal encoding",
                "CV RMSE change": "+0.28 (XGBoost)",
                "Test RMSE change": "−0.07 (ordinal slightly lower)",
            },
            {
                "Variant": "Remove rush_hour and temp_hum together",
                "CV RMSE change": "Not reported in saved summary",
                "Test RMSE change": "No measurable change (reported)",
            },
        ]
    )
    st.dataframe(ablations, hide_index=True, width="stretch")
    selected_ablation = st.selectbox(
        "Inspect an ablation",
        ablations["Variant"].tolist(),
        key="ablation_variant",
    )
    selected_result = ablations.loc[ablations["Variant"] == selected_ablation].iloc[0]
    st.info(
        f"CV RMSE change: {selected_result['CV RMSE change']} · "
        f"Test RMSE change: {selected_result['Test RMSE change']}"
    )
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = ["No tuning", "Ordinal vs cyclical", "No interactions"]
    deltas = [2.8, -0.07, 0.0]
    bars = ax.bar(labels, deltas, color=["#e76f51", "#457b9d", "#a8a8a8"])
    ax.axhline(0, color="#333333", linewidth=1)
    ax.bar_label(bars, labels=["+2.8*", "−0.07", "≈0*"])
    ax.set_ylabel("Reported change in test RMSE (bikes/hour)")
    ax.set_title("Ablation effects relative to the full tuned XGBoost model")
    fig.tight_layout()
    save_figure(fig)
    st.caption(
        "*Rounded qualitative report findings; no separate CV RMSE figures "
        "for these ablations were saved."
    )


def render_error_analysis(model):
    st.title("Error Analysis & Residual Diagnostics")
    if model is None:
        return
    paths = [
        PROCESSED_DIR / "X_engineered_test.csv",
        PROCESSED_DIR / "y_test.csv",
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        st.info(
            "Test inference requires `data/processed/X_engineered_test.csv` "
            "and `data/processed/y_test.csv`."
        )
        return
    data = load_test_predictions(
        model,
        str(paths[0]),
        str(paths[1]),
        csv_version(*paths, MODEL_PATH),
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Test rows", f"{len(data):,}")
    col2.metric("Mean residual (actual − predicted)", f"{data['residual'].mean():.2f}")
    col3.metric("Test MAE", f"{data['abs_error'].mean():.2f} bikes/hour")

    st.subheader("Slice the held-out errors")
    filters = st.columns(3)
    hour_range = filters[0].slider(
        "Hour range",
        0,
        23,
        (0, 23),
        key="error_hours",
    )
    workday_filter = filters[1].selectbox(
        "Day type",
        ["All", "Working day", "Non-working day"],
        key="error_workday",
    )
    weather_filter = filters[2].selectbox(
        "Weather",
        ["All"] + [f"{number}: {label}" for number, label in WEATHER.items()],
        key="error_weather",
    )
    filtered = data.loc[data["hour"].between(*hour_range)]
    if workday_filter != "All":
        filtered = filtered.loc[filtered["workingday_label"] == workday_filter]
    if weather_filter != "All":
        weather_number = int(weather_filter.split(":", 1)[0])
        filtered = filtered.loc[filtered["weather"] == weather_number]
    if filtered.empty:
        st.warning("No held-out rows match those filters.")
        return

    st.caption(f"{len(filtered):,} test observations in this slice.")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(
        filtered["actual"], filtered["predicted"], s=10, alpha=0.35, color="#457b9d"
    )
    maximum = max(filtered["actual"].max(), filtered["predicted"].max())
    axes[0].plot([0, maximum], [0, maximum], "r--")
    axes[0].set(
        title="Predicted vs. actual",
        xlabel="Actual rentals",
        ylabel="Predicted rentals",
    )
    axes[1].scatter(
        filtered["predicted"], filtered["residual"], s=10, alpha=0.35, color="#2a9d8f"
    )
    axes[1].axhline(0, color="#e76f51", linestyle="--")
    axes[1].set(
        title="Residuals vs. predicted",
        xlabel="Predicted rentals",
        ylabel="Residual (actual − predicted)",
    )
    hourly_mae = filtered.groupby("hour")["abs_error"].mean().reindex(range(24))
    axes[2].bar(hourly_mae.index, hourly_mae.values, color="#457b9d")
    axes[2].axvspan(16.5, 18.5, color="#e76f51", alpha=0.18, label="17:00–18:00")
    axes[2].set(
        title="Mean absolute error by hour",
        xlabel="Hour",
        ylabel="MAE (bikes/hour)",
        xticks=range(0, 24, 3),
    )
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig)
    st.markdown(
        "The report identifies increasing residual variance at high demand and "
        "larger errors around working-day commute peaks and adverse weather. "
        "Use the day-type and weather filters above to inspect those slices."
    )


def render_interpretability(model, explainer):
    st.title("Global Interpretability")
    shap_importance = existing_csv(
        REPORTS_DIR / "shap_importance.csv", "Global SHAP importance"
    )
    permutation = existing_csv(
        REPORTS_DIR / "feature_importance.csv",
        "Permutation importance",
    )
    if shap_importance is not None:
        st.subheader("Global SHAP importance")
        ordered = shap_importance.sort_values("Mean |SHAP|", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(ordered["Feature"], ordered["Mean |SHAP|"], color="#2a9d8f")
        ax.set_xlabel("Mean absolute SHAP value")
        ax.set_title("Top features by global SHAP importance")
        fig.tight_layout()
        save_figure(fig)
        st.caption(
            "The leading drivers are rush_hour, sin_hour, cos_hour, yr, and temp."
        )
    else:
        existing_png("shap_bar.png", "Saved global SHAP importance")
    if permutation is not None:
        permutation_column = "importance_mean"
        if shap_importance is not None:
            merged = shap_importance[["Feature", "SHAP rank"]].merge(
                permutation[["feature", permutation_column]],
                left_on="Feature",
                right_on="feature",
            )
            merged["Permutation rank"] = merged[permutation_column].rank(
                ascending=False, method="average"
            )
            rho = merged["SHAP rank"].corr(
                merged["Permutation rank"], method="spearman"
            )
            st.metric("SHAP / permutation rank agreement", "ρ = 0.96")
            st.caption(f"Correlation recalculated from available ranks: ρ = {rho:.2f}.")
            st.subheader("SHAP vs. permutation importance ranks")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(
                merged["SHAP rank"],
                merged["Permutation rank"],
                alpha=0.75,
                color="#457b9d",
            )
            for _, row in merged.nsmallest(5, "SHAP rank").iterrows():
                ax.annotate(
                    row["Feature"],
                    (row["SHAP rank"], row["Permutation rank"]),
                    fontsize=8,
                )
            ax.set(
                xlabel="SHAP rank",
                ylabel="Permutation-importance rank",
                title="Rank comparison (lower rank = more important)",
            )
            ax.invert_xaxis()
            ax.invert_yaxis()
            fig.tight_layout()
            save_figure(fig)
    else:
        existing_png("feature_importance.png", "Saved permutation importance")

    st.subheader("SHAP dependence explorer")
    if model is None or explainer is None:
        st.info("The trained pipeline is needed for SHAP dependence values.")
        existing_png("shap_dependence.png", "Saved SHAP dependence plot")
        return
    test_path = PROCESSED_DIR / "X_engineered_test.csv"
    if not test_path.exists():
        st.info("The engineered test matrix is not available.")
        existing_png("shap_dependence.png", "Saved SHAP dependence plot")
        return
    features, values = load_shap_sample(
        model,
        explainer,
        str(test_path),
        csv_version(test_path, MODEL_PATH),
    )
    candidates = [
        name
        for name in ["temp", "rush_hour", "hum", "sin_hour", "cos_hour", "yr"]
        if name in features.columns
    ]
    selected_feature = st.selectbox(
        "Feature",
        candidates,
        key="shap_dependence_feature",
    )
    feature_index = FEATURES.index(selected_feature)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(
        features[selected_feature],
        values[:, feature_index],
        s=12,
        alpha=0.4,
        color="#457b9d",
    )
    ax.axhline(0, color="#e76f51", linestyle="--")
    ax.set(
        xlabel=selected_feature,
        ylabel="SHAP value (bikes/hour)",
        title=f"SHAP dependence: {selected_feature}",
    )
    fig.tight_layout()
    save_figure(fig)
    st.caption("Values are computed on a deterministic sample of up to 500 test rows.")


def render_discussion():
    st.title("Discussion, Limitations & Conclusion")
    st.subheader("Operational takeaways")
    st.markdown(
        "- Use the hourly forecast to stage bikes ahead of working-day commute peaks.\n"
        "- Prioritize hour-of-day and working-day patterns in operational monitoring; "
        "these account for the strongest model contributions.\n"
        "- Treat high-demand and adverse-weather forecasts with extra caution, "
        "since their errors are larger and more variable."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The experiment uses a random 80/20 split rather than a forward-in-time "
        "temporal holdout, so future-period generalization may differ.\n"
        "- Selected Gradient Boosting and XGBoost capacity settings reached "
        "search-grid boundaries; a wider search could change those selections.\n"
        "- Residual variance increases with demand, especially around commute peaks.\n"
        "- Raw paired fold results, configuration-level search traces, and "
        "separate `rush_hour` / `temp_hum` ablations are not included among the "
        "saved dashboard artifacts."
    )
    st.subheader("Reproducibility")
    st.write(
        "This dashboard loads the pre-trained pipeline and precomputed report "
        "CSVs. Runtime operations are limited to prediction and cached SHAP "
        "explanations; no model fitting or hyperparameter search is performed. "
        "Test inference uses the saved engineered test matrix and target."
    )
    st.success(
        "Conclusion: cyclical encoding is partially supported—strongly useful "
        "for the linear baseline, with small tree-model CV gains and a slight "
        "XGBoost reversal on the held-out test set."
    )


st.sidebar.title("Team 25 · Research Dashboard")
page = st.sidebar.radio("Sections", PAGES, index=0)

defaults = {
    "sim_date": datetime.date(2012, 6, 15),
    "sim_hour": 8,
    "sim_holiday": False,
    "sim_season": 2,
    "sim_weather": 1,
    "sim_temp": 22,
    "sim_atemp": 22,
    "sim_hum": 55,
    "sim_wind": 10,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

with st.sidebar.expander(
    "Demand Simulator Inputs",
    expanded=page == "Interactive Demand Simulator",
):
    st.caption("Quick presets")
    st.button(
        "Working Day Morning Rush 08:00",
        on_click=set_preset,
        args=("Working Day Morning Rush 08:00",),
        width="stretch",
    )
    st.button(
        "Weekend Sunny Afternoon",
        on_click=set_preset,
        args=("Weekend Sunny Afternoon",),
        width="stretch",
    )
    st.button(
        "Rainy Winter Night",
        on_click=set_preset,
        args=("Rainy Winter Night",),
        width="stretch",
    )
    st.date_input("Date", key="sim_date")
    st.slider("Hour", 0, 23, key="sim_hour")
    st.checkbox("Holiday", key="sim_holiday")
    st.selectbox(
        "Season",
        list(SEASONS),
        format_func=SEASONS.get,
        key="sim_season",
    )
    st.selectbox(
        "Weather",
        list(WEATHER),
        format_func=WEATHER.get,
        key="sim_weather",
    )
    st.slider("Temperature, °C", -8, 39, key="sim_temp")
    st.slider("Feels like, °C", -16, 50, key="sim_atemp")
    st.slider("Humidity, %", 0, 100, key="sim_hum")
    st.slider("Wind speed, km/h", 0, 67, key="sim_wind")

if MODEL_PATH.exists():
    model, explainer = model_or_warn()
else:
    model, explainer = None, None

if page == "Overview & Executive Summary":
    render_overview()
elif page == "Interactive Demand Simulator":
    render_simulator(model, explainer)
elif page == "Data & Cyclical Encoding Explorer":
    render_data_explorer()
elif page == "Hyperparameter Tuning Diagnostics":
    render_tuning()
elif page == "Model Comparison & Ablation":
    render_comparison()
elif page == "Error Analysis & Residual Diagnostics":
    render_error_analysis(model)
elif page == "Global Interpretability":
    render_interpretability(model, explainer)
else:
    render_discussion()
