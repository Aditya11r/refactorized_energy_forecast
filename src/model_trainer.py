import sys
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, field
from typing import List, Dict

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from tensorflow.keras.losses import Huber

from sklearn.metrics import mean_absolute_error, mean_squared_error

import mlflow
import mlflow.keras

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------

@dataclass
class ModelTrainerConfig:
    window_size: int = 30
    experiment_name: str = "AEP_Energy_Forecasting"
    mlflow_uri: str = "http://127.0.0.1:5000"
    checkpoint_dir: str = "artifacts/checkpoints"

    configs: List[Dict] = field(default_factory=lambda: [
        {"run_name": "GRU_LSTM_64_baseline",     "units": 64,  "dropout_rate": 0.2, "learning_rate": 0.001,  "batch_size": 32, "epochs": 50},
        {"run_name": "GRU_LSTM_128_standard",    "units": 128, "dropout_rate": 0.2, "learning_rate": 0.001,  "batch_size": 64, "epochs": 50},
        {"run_name": "GRU_LSTM_128_low_lr",      "units": 128, "dropout_rate": 0.3, "learning_rate": 0.0015, "batch_size": 32, "epochs": 80},
        {"run_name": "GRU_LSTM_256_low_dropout", "units": 256, "dropout_rate": 0.1, "learning_rate": 0.0018, "batch_size": 64, "epochs": 80},
        {"run_name": "GRU_LSTM_256_large",       "units": 256, "dropout_rate": 0.3, "learning_rate": 0.0015, "batch_size": 32, "epochs": 80},
    ])


# -----------------------------------------------------------------------
# Trainer class
# -----------------------------------------------------------------------

class ModelTrainer:
    """
    Builds, trains, evaluates, and logs GRU-LSTM models via MLflow.
    Call .run() with the transformation output dict.
    """

    def __init__(self, config: ModelTrainerConfig = ModelTrainerConfig()):
        self.config = config
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------
    def _build_model(self, units: int, dropout_rate: float,
                     learning_rate: float, n_features: int) -> Model:
        inputs = Input(shape=(self.config.window_size, n_features))

        x = GRU(units, return_sequences=True)(inputs)
        x = Dropout(dropout_rate)(x)
        x = LSTM(units // 2, return_sequences=True, kernel_regularizer=l2(1e-4))(x)
        x = GRU(units // 4, return_sequences=False)(x)
        x = Dense(64, activation="relu")(x)
        x = Dense(32, activation="relu")(x)
        output = Dense(1)(x)

        model = Model(inputs, output)
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=Huber(delta=1.0),
            metrics=["mae"],
        )
        return model

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _evaluate(self, model, X, y, target_scaler):
        y_pred_scaled = model.predict(X, verbose=0)
        y_pred = target_scaler.inverse_transform(y_pred_scaled)
        y_true = target_scaler.inverse_transform(y.reshape(-1, 1))

        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100
        return mae, rmse, mape

    # ------------------------------------------------------------------
    # Train loop
    # ------------------------------------------------------------------
    def run(self, data: dict) -> None:
        """
        data: dict returned by DataTransformation.run()
        """
        logger.info("=== ModelTrainer started ===")
        try:
            mlflow.set_tracking_uri(self.config.mlflow_uri)
            mlflow.set_experiment(self.config.experiment_name)

            X_tr       = data["X_train"]
            y_tr       = data["y_train"]
            X_val      = data["X_val"]
            y_val      = data["y_val"]
            X_test     = data["X_test"]
            y_test     = data["y_test"]
            n_features = data["n_features"]
            target_scaler = data["target_scaler"]

            early_stop = EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )
            lr_scheduler = ReduceLROnPlateau(
                monitor="val_mae", factor=0.5, patience=4, min_lr=1e-6, verbose=0
            )

            for cfg in self.config.configs:
                ckpt_path = os.path.join(
                    self.config.checkpoint_dir, f"{cfg['run_name']}_best.keras"
                )
                checkpoint = ModelCheckpoint(
                    filepath=ckpt_path, monitor="val_loss", save_best_only=True
                )

                logger.info(f"Training run: {cfg['run_name']}")

                with mlflow.start_run(run_name=cfg["run_name"]):
                    mlflow.log_params(cfg)
                    mlflow.log_param("window_size", self.config.window_size)

                    model = self._build_model(
                        cfg["units"], cfg["dropout_rate"],
                        cfg["learning_rate"], n_features
                    )

                    model.fit(
                        X_tr, y_tr,
                        validation_data=(X_val, y_val),
                        epochs=cfg["epochs"],
                        batch_size=cfg["batch_size"],
                        callbacks=[early_stop, lr_scheduler, checkpoint],
                        verbose=1,
                    )

                    # load best checkpoint
                    model = tf.keras.models.load_model(ckpt_path)

                    mae, rmse, mape = self._evaluate(model, X_test, y_test, target_scaler)

                    mlflow.log_metric("test_mae", mae)
                    mlflow.log_metric("test_rmse", rmse)
                    mlflow.log_metric("test_mape", mape)
                    mlflow.keras.log_model(model, "model")

                    logger.info(
                        f"{cfg['run_name']} → MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%"
                    )

            logger.info("=== ModelTrainer completed — all runs logged to MLflow ===")

        except Exception as e:
            raise CustomException(e, sys)