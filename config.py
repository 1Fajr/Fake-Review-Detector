import copy
import json
import logging
import sys
from pathlib import Path

# 1. Base project directory
BASE_DIR = Path(__file__).resolve().parent

# 2. Standardized paths matching data_processing.py
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "fake_reviews_dataset.csv"
PROCESSED_DATA_PATH = DATA_DIR / "reviews_clean.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"

FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

LOGS_DIR = BASE_DIR / "logs"
LOG_FILE_PATH = LOGS_DIR / "pipeline.log"

# 3. Standardized column names across the team
RAW_TEXT_COLUMN = "text_"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"        # "CG" (Fake) or "OR" (Real)
TARGET_COLUMN = "is_fake"     # 1: Fake, 0: Real
RATING_COLUMN = "rating"
CATEGORY_COLUMN = "category"

# 4. Training and TF-IDF parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000

# 5. Dictionary config compatible with JSON overrides
DEFAULT_CONFIG = {
    "paths": {
        "raw_data": str(RAW_DATA_PATH),
        "processed_data": str(PROCESSED_DATA_PATH),
        "model_path": str(MODEL_PATH),
        "vectorizer_path": str(VECTORIZER_PATH),
        "figures_dir": str(FIGURES_DIR),
        "reports_dir": str(REPORTS_DIR),
        "log_file": str(LOG_FILE_PATH),
    },
    "data": {
        "required_columns": ["category", "rating", "label", "text_"],
        "raw_text_column": RAW_TEXT_COLUMN,
        "text_column": TEXT_COLUMN,
        "label_column": LABEL_COLUMN,
        "target_column": TARGET_COLUMN,
        "rating_column": RATING_COLUMN,
        "category_column": CATEGORY_COLUMN,
        "valid_labels": {"CG": "Fake", "OR": "Real"},
        "fake_label": "CG",
        "rating_range": [1, 5],
    },
    "model": {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "max_features": MAX_FEATURES,
    },
    "logging": {"level": "INFO"},
}


def get_config(config_path=None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path:
        path = Path(config_path)
        if path.is_file():
            updates = json.loads(path.read_text(encoding="utf-8"))
            for section, values in updates.items():
                if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                    cfg[section].update(values)
                else:
                    cfg[section] = values
    return cfg


def setup_logger(name: str = "fake_reviews_project", level: str = "INFO") -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


if __name__ == "__main__":
    log = setup_logger()
    log.info("Configuration and logger initialized successfully.")