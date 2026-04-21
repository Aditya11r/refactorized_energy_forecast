import sys
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import mlflow
import mlflow.keras

from src.logger import get_logger
from src.exception import CustomException
from src.data_ingestion import DataIngestion, DataIngestionConfig
from src.data_transformation import DataTransformation, DataTransformationConfig

logger = get_logger(__name__)

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "AEP_Energy_Forecasting"
WINDOW_SIZE = 30


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def forecast_future(model, last_window: np.ndarray,
                    steps: int, target_scaler) -> np.ndarray:
    """Auto-regressive multi-step forecast."""
    preds = []
    current_window = last_window.copy()

    for _ in range(steps):
        pred = model.predict(current_window, verbose=0)[0][0]
        preds.append(pred)

        next_row = current_window[0, -1, :].copy()
        next_row[0] = pred
        current_window = np.append(
            current_window[:, 1:, :], [[next_row]], axis=1
        )

    return target_scaler.inverse_transform(np.array(preds).reshape(-1, 1))


@st.cache_resource(show_spinner="Loading model from MLflow…")
def load_best_model():
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if exp is None:
            return None, None
        runs = mlflow.search_runs([exp.experiment_id])
        if runs.empty:
            return None, None
        best_run = runs.sort_values("metrics.test_mae").iloc[0]
        model = mlflow.keras.load_model(f"runs:/{best_run.run_id}/model")
        logger.info(f"Loaded model: {best_run['tags.mlflow.runName']}")
        return model, best_run
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None, None


@st.cache_data(show_spinner="Processing data…")
def prepare_data():
    try:
        ingestion = DataIngestion()
        processed_path = ingestion.run()

        transform_cfg = DataTransformationConfig(window_size=WINDOW_SIZE)
        transformation = DataTransformation(config=transform_cfg)
        data = transformation.run(processed_path)
        return data, processed_path
    except Exception as e:
        raise CustomException(e, sys)


# -----------------------------------------------------------------------
# App
# -----------------------------------------------------------------------

def main():
    st.set_page_config(page_title="⚡ Energy Forecast", layout="wide")
    st.title("⚡ Energy Forecast Dashboard")

    # ---- Load data -------------------------------------------------------
    try:
        data, processed_path = prepare_data()
    except Exception as e:
        st.error(f"Data pipeline failed: {e}")
        st.stop()

    df = pd.read_csv(processed_path, index_col=0, parse_dates=True)
    st.write("### Dataset Preview", df.tail())

    split_idx = int(len(df) * 0.80)

    # ---- Load model ------------------------------------------------------
    model, best_run = load_best_model()

    if model is None:
        st.error("No MLflow runs found. Please run `python main.py` first.")
        st.stop()

    st.success(f"✅ Best Model Loaded: **{best_run['tags.mlflow.runName']}** "
               f"| MAE: {best_run['metrics.test_mae']:.2f} MW")

    # ---- Predictions on test set -----------------------------------------
    target_scaler = data["target_scaler"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    pred_scaled = model.predict(X_test, verbose=0)
    pred   = target_scaler.inverse_transform(pred_scaled).flatten()
    actual = target_scaler.inverse_transform(y_test).flatten()

    # ---- Metrics ---------------------------------------------------------
    residuals = pred - actual
    mae   = np.mean(np.abs(residuals))
    rmse  = np.sqrt(np.mean(residuals ** 2))
    mape  = np.mean(np.abs((actual - pred) / np.clip(actual, 1, None))) * 100
    smape = 100 * np.mean(2 * np.abs(pred - actual) /
                          (np.abs(actual) + np.abs(pred) + 1e-8))
    dir_acc = np.mean(
        (actual[1:] > actual[:-1]).astype(int) ==
        (pred[1:]   > pred[:-1]).astype(int)
    )
    bias = np.mean(residuals)

    # ---- Next day --------------------------------------------------------
    last_window = data["last_window"]
    next_day_scaled = model.predict(last_window, verbose=0)
    next_day = target_scaler.inverse_transform(next_day_scaled)
    next_date = df.index[-1] + pd.Timedelta(days=1)

    st.subheader("📅 Next Day Prediction")
    st.metric(
        label=f"Predicted Energy for {next_date.date()}",
        value=f"{next_day[0][0]:,.2f} MW"
    )

    # ---- Future forecast -------------------------------------------------
    st.subheader("🔮 Future Forecast")
    future_days = st.slider("Forecast future days", 1, 120, 6)
    future_preds = forecast_future(model, last_window, future_days, target_scaler)
    future_dates = pd.date_range(start=df.index[-1], periods=future_days + 1, freq="D")[1:]
    future_df = pd.DataFrame(future_preds, index=future_dates, columns=["Forecast"])
    st.line_chart(future_df)

    # ---- Actual vs Predicted ---------------------------------------------
    st.subheader("📈 Model Performance")
    days = st.slider("Days to view", 30, 200, 100)
    dates = df.index[split_idx + WINDOW_SIZE:]
    plot_dates = dates[-days:]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plot_dates, y=actual[-days:], mode="lines", name="Actual"))
    fig.add_trace(go.Scatter(x=plot_dates, y=pred[-days:],   mode="lines", name="Predicted"))
    fig.update_layout(
        template="plotly_dark",
        title="Actual vs Predicted (Test Set)",
        xaxis_title="Date", yaxis_title="Energy (MW)"
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---- Metrics display -------------------------------------------------
    st.subheader("📊 Model Evaluation (Test Set)")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE",  f"{mae:.2f} MW")
    c2.metric("RMSE", f"{rmse:.2f} MW")
    c3.metric("MAPE", f"{mape:.2f} %")

    c4, c5, c6 = st.columns(3)
    c4.metric("SMAPE",              f"{smape:.2f} %")
    c5.metric("Direction Accuracy", f"{dir_acc:.2%}")
    c6.metric("Bias",               f"{bias:.2f} MW")


if __name__ == "__main__":
    main()