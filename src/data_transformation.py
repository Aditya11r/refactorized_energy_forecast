import sys
import os
import numpy as np
import pandas as pd
import pickle
from dataclasses import dataclass, field
from typing import Tuple

from sklearn.preprocessing import MinMaxScaler

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


@dataclass
class DataTransformationConfig:
    window_size: int = 30
    train_split: float = 0.80
    val_split: float = 0.90          # fraction of train used for training (rest = val)
    feature_scaler_path: str = os.path.join("artifacts", "feature_scaler.pkl")
    target_scaler_path: str = os.path.join("artifacts", "target_scaler.pkl")


class DataTransformation:
    """
    Splits data → fits scalers → builds (X, y) sliding-window sequences.
    Scalers are persisted to artifacts/ so the app can reuse them.
    """

    def __init__(self, config: DataTransformationConfig = DataTransformationConfig()):
        self.config = config
        os.makedirs("artifacts", exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _create_sequences(
        X: np.ndarray, y: np.ndarray, window: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for i in range(len(X) - window):
            Xs.append(X[i : i + window])
            ys.append(y[i + window])
        return np.array(Xs), np.array(ys)

    def _save_scaler(self, scaler, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(scaler, f)
        logger.info(f"Scaler saved → {path}")

    @staticmethod
    def load_scaler(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, processed_csv_path: str) -> dict:
        """
        Returns a dict with keys:
            X_train, y_train, X_val, y_val,
            X_test,  y_test,
            last_window   (shape 1 × W × F, ready for inference)
        """
        logger.info("=== DataTransformation started ===")
        try:
            df = pd.read_csv(processed_csv_path, index_col=0, parse_dates=True)
            values = df.values
            logger.info(f"Loaded processed data — shape: {values.shape}")

            # ---- split ---------------------------------------------------
            split_idx = int(len(values) * self.config.train_split)
            train_raw, test_raw = values[:split_idx], values[split_idx:]
            logger.info(
                f"Train rows: {len(train_raw)}, Test rows: {len(test_raw)}"
            )

            # ---- fit scalers on TRAIN only --------------------------------
            feature_scaler = MinMaxScaler()
            target_scaler = MinMaxScaler()

            X_train_scaled = feature_scaler.fit_transform(train_raw)
            X_test_scaled = feature_scaler.transform(test_raw)

            y_train_scaled = target_scaler.fit_transform(
                train_raw[:, 0].reshape(-1, 1)
            )
            y_test_scaled = target_scaler.transform(
                test_raw[:, 0].reshape(-1, 1)
            )

            self._save_scaler(feature_scaler, self.config.feature_scaler_path)
            self._save_scaler(target_scaler, self.config.target_scaler_path)

            # ---- sequences -----------------------------------------------
            W = self.config.window_size
            X_train_seq, y_train_seq = self._create_sequences(
                X_train_scaled, y_train_scaled, W
            )
            X_test_seq, y_test_seq = self._create_sequences(
                X_test_scaled, y_test_scaled, W
            )

            val_split = int(len(X_train_seq) * self.config.val_split)
            X_tr, X_val = X_train_seq[:val_split], X_train_seq[val_split:]
            y_tr, y_val = y_train_seq[:val_split], y_train_seq[val_split:]

            logger.info(
                f"Sequences — Train: {X_tr.shape}, Val: {X_val.shape}, Test: {X_test_seq.shape}"
            )

            # ---- last window for future forecast --------------------------
            last_window = X_test_scaled[-W:].reshape(1, W, -1)

            logger.info("=== DataTransformation completed ===")
            return {
                "X_train": X_tr,
                "y_train": y_tr,
                "X_val": X_val,
                "y_val": y_val,
                "X_test": X_test_seq,
                "y_test": y_test_seq,
                "last_window": last_window,
                "n_features": values.shape[1],
                "feature_scaler": feature_scaler,
                "target_scaler": target_scaler,
            }

        except Exception as e:
            raise CustomException(e, sys)