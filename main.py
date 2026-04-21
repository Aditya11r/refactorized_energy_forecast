"""
main.py — full pipeline entry point
Run:  python main.py
"""
import sys
from src.logger import get_logger
from src.exception import CustomException
from src.data_ingestion import DataIngestion, DataIngestionConfig
from src.data_transformation import DataTransformation, DataTransformationConfig
from src.model_trainer import ModelTrainer, ModelTrainerConfig

logger = get_logger("main")


def run_pipeline():
    logger.info("╔══════════════════════════════════════╗")
    logger.info("║   AEP Energy Forecast — Pipeline     ║")
    logger.info("╚══════════════════════════════════════╝")

    try:
        # ── Step 1: Data Ingestion ──────────────────────────────────────
        logger.info("STEP 1 › Data Ingestion")
        ingestion = DataIngestion(DataIngestionConfig())
        processed_path = ingestion.run()

        # ── Step 2: Data Transformation ────────────────────────────────
        logger.info("STEP 2 › Data Transformation")
        transformation = DataTransformation(DataTransformationConfig())
        data = transformation.run(processed_path)

        # ── Step 3: Model Training ─────────────────────────────────────
        logger.info("STEP 3 › Model Training")
        trainer = ModelTrainer(ModelTrainerConfig())
        trainer.run(data)

        logger.info("Pipeline finished successfully ✔")
        logger.info("Start the dashboard:  streamlit run src/app.py")

    except CustomException as ce:
        logger.error(f"Pipeline failed: {ce}")
        sys.exit(1)
    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    run_pipeline()