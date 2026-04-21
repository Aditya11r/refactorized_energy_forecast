import sys
import os
import pandas as pd
import numpy as np
from dataclasses import dataclass

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("data", "AEP_hourly.csv")
    processed_data_path: str = os.path.join("artifacts", "daily_processed.csv")


class DataIngestion:
    """
    Reads raw hourly CSV, resamples to daily, adds cyclical & rolling features,
    and saves the processed DataFrame to artifacts/.
    """

    def __init__(self, config: DataIngestionConfig = DataIngestionConfig()):
        self.config = config
        os.makedirs("artifacts", exist_ok=True)

    def load_raw(self) -> pd.DataFrame:
        logger.info(f"Loading raw data from: {self.config.raw_data_path}")
        try:
            df = pd.read_csv(self.config.raw_data_path)
            df.columns = df.columns.str.strip()
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.set_index("Datetime").sort_index().dropna()
            logger.info(f"Raw data loaded — shape: {df.shape}")
            return df
        except Exception as e:
            raise CustomException(e, sys)

    def resample_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Resampling to daily frequency")
        try:
            daily = df["AEP_MW"].resample("D").mean().dropna()
            return daily.to_frame(name="AEP_MW")
        except Exception as e:
            raise CustomException(e, sys)

    def add_features(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Adding cyclical and rolling features")
        try:
            daily_df["dow_sin"] = np.sin(2 * np.pi * daily_df.index.dayofweek / 7)
            daily_df["dow_cos"] = np.cos(2 * np.pi * daily_df.index.dayofweek / 7)
            daily_df["month_sin"] = np.sin(2 * np.pi * daily_df.index.month / 12)
            daily_df["month_cos"] = np.cos(2 * np.pi * daily_df.index.month / 12)
            daily_df["rolling_mean_7"] = daily_df["AEP_MW"].rolling(7).mean().shift(1)
            daily_df["rolling_std_7"] = daily_df["AEP_MW"].rolling(7).std().shift(1)
            daily_df.dropna(inplace=True)
            logger.info(f"Feature engineering done — shape: {daily_df.shape}")
            return daily_df
        except Exception as e:
            raise CustomException(e, sys)

    def save(self, df: pd.DataFrame) -> str:
        path = self.config.processed_data_path
        df.to_csv(path)
        logger.info(f"Processed data saved to: {path}")
        return path

    def run(self) -> str:
        """Full ingestion pipeline. Returns path to processed CSV."""
        logger.info("=== DataIngestion started ===")
        raw = self.load_raw()
        daily = self.resample_daily(raw)
        featured = self.add_features(daily)
        path = self.save(featured)
        logger.info("=== DataIngestion completed ===")
        return path