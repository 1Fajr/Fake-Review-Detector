import copy
import json
import logging
import sys
from pathlib import Path

# 1. Base project directory
BASE_DIR = Path(__file__).resolve().parent

# 2. Standardized paths matching pipeline modules
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "fake_reviews_dataset.csv"
PROCESSED_DATA_PATH = DATA_DIR / "reviews_clean.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_PATH

MODELS_DIR = BASE_DIR / "models"
MODEL_DIR = MODELS_DIR
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"

EVALUATION_OUTPUT_DIR = BASE_DIR / "reports" / "evaluation"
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

# 5. Dictionary config compatible with JSON overrides and pipeline modules
DEFAULT_CONFIG = {
    "paths": {
        "raw_data": str(RAW_DATA_PATH),
        "processed_data": str(PROCESSED_DATA_PATH),
        "model_path": str(MODEL_PATH),
        "vectorizer_path": str(VECTORIZER_PATH),
        "evaluation_dir": str(EVALUATION_OUTPUT_DIR),
        "figures_dir": str(FIGURES_DIR),
        "reports_dir": str(REPORTS_DIR),
        "log_file": str(LOG_FILE_PATH),
    },
    "data": {
        "required_columns": ["category", "rating", "label", "text_"],
        "raw_text_column": RAW_TEXT_COLUMN,
        "text_column": RAW_TEXT_COLUMN,
        "clean_text_column": TEXT_COLUMN,
        "label_column": LABEL_COLUMN,
        "target_column": TARGET_COLUMN,
        "rating_column": RATING_COLUMN,
        "category_column": CATEGORY_COLUMN,
        "valid_labels": {"CG": "Fake", "OR": "Real"},
        "fake_label": "CG",
        "rating_range": [1, 5],
    },
    "cleaning": {
        "strip_html": True,
        "normalize_whitespace": True,
        "min_text_chars": 10,
        "drop_duplicate_texts": True,
    },
    "model": {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "max_features": MAX_FEATURES,
        "ngram_range": [1, 2],
    },
    "eda": {
        "top_words": 15,
    },
    "logging": {
        "level": "INFO",
    },
    "source": {
        "name": "Fake Reviews Dataset",
        "author": "mexwell (Kaggle)",
        "url": "https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset",
        "license": "Attribution 4.0 International (CC BY 4.0)",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "description": (
            "Generated fake reviews dataset containing about 20k computer-generated (CG) "
            "reviews and 20k original (OR) real product reviews across 10 product categories."
        ),
    },
}


def _deep_update(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def get_config(config=None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config is not None:
        if isinstance(config, (str, Path)):
            path = Path(config)
            if path.is_file():
                updates = json.loads(path.read_text(encoding="utf-8"))
                _deep_update(cfg, updates)
        elif isinstance(config, dict):
            _deep_update(cfg, config)

    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else BASE_DIR / p

    cfg["resolved"] = True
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

