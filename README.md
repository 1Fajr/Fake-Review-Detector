# 🔍 Fake Review Detector (ARTI303 Final Project)

An AI-powered web application for detecting computer-generated (fake) product reviews versus original (real) reviews using Natural Language Processing (NLP), classical Machine Learning, and Streamlit. | ARTI303 ,AI2 Final Project

---

## 📋 Overview

Online product reviews heavily influence consumer purchasing decisions, making fake and computer-generated reviews a major trust issue on e-commerce platforms. This project implements a complete, reproducible machine learning pipeline that validates, cleans, explores, vectorizes, trains, evaluates, and serves fake review detection models through an interactive Streamlit interface.

### Dataset
- **Source:** [Fake Reviews Dataset by mexwell (Kaggle)](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Size & Classes:** ~40,400 product reviews across 10 product categories, balanced between:
  - `CG` (**Fake**): Computer-generated reviews
  - `OR` (**Real**): Original human-written reviews

---

## 🗂️ Project Structure

```text
Fake-Review-Detector/
├── data/
│   ├── samples/                 # Sample review CSV files for quick testing
│   └── fake_reviews_dataset.csv # Raw dataset (placed locally before running)
├── logs/                        # Pipeline execution logs
├── models/                      # Saved trained models, TF-IDF vectorizer, and test split
├── outputs/
│   ├── figures/                 # Exploratory Data Analysis (EDA) visualizations
│   └── reports/                 # Data processing summaries (JSON & Markdown)
├── reports/
│   └── evaluation/              # Model comparison metrics, confusion matrices, and plots
├── tests/                       # Automated unit and pipeline tests (pytest)
├── app.py                       # Interactive Streamlit web application
├── config.py                    # Centralized project configuration and paths
├── config.example.json          # Example JSON configuration overrides
├── data_processing.py           # Data loading, validation, cleaning, EDA, and transformation
├── train_model.py               # TF-IDF vectorization and Logistic Regression / LinearSVC training
├── evaluation.py                # Model evaluation, metrics export, and confusion matrix plots
├── requirements.txt             # Python package dependencies
└── README.md                    # Project documentation
```

---

## ⚙️ Installation & Setup

### Clone the repository
```bash
//[github.com/1Fajr/Fake-Review-Detector.git](https://github.com/1Fajr/Fake-Review-Detector.git)
cd Fake-Review-Detector
```

### Create and activate a virtual environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### Install required dependencies
```bash
pip install -r requirements.txt
```

### Download the dataset
Download `fake_reviews_dataset.csv` from Kaggle and place it inside the `data/` directory.

---

## 🚀 Usage & Web Application

### Data Processing & EDA
Validates schema, cleans HTML/whitespace, removes duplicates/conflicting labels, generates EDA figures, and exports the cleaned dataset (`data/reviews_clean.csv`).
```bash
python data_processing.py
```

### Model Training & Selection
Splits data (80/20 stratified), extracts TF-IDF features (unigrams & bigrams, max 5,000 features), trains Logistic Regression and Linear SVM (`LinearSVC`), selects the best classifier by weighted F1-score, and saves artifacts to `models/`.
```bash
python train_model.py
```

### Model Evaluation
Evaluates the saved classifiers on the shared test split and exports classification reports, confusion matrices, and comparison charts to `reports/evaluation/`.
```bash
python evaluation.py
```

## Model Performance

| Model | Accuracy |
| :--- | :--- |
| Logistic Regression | 87.50% |
| SVM (LinearSVC) | 87.98% |

SVM achieved the highest accuracy.

### Launch the Web Application
Starts the interactive Streamlit app for real-time review prediction and batch inspection:
```bash
python -m streamlit run app.py --theme.base dark --theme.primaryColor "#16A34A"
```

### Application Features
- Single review classification.
- Batch review analysis using CSV files.
- Genuine and suspicious review detection.
- Pie chart visualization.
- Download prediction results as CSV.

The application supports English reviews. Predictions are estimates, not definitive proof of fake reviews.

### Run Automated Tests
```bash
pytest
```

---

## 👥 Team Roles & Responsibilities

| Role | Responsibilities | Key Deliverables |
| :--- | :--- | :--- |
| **Data Processing Lead** | Data loading, schema validation, cleaning, EDA, and feature transformation | `data_processing.py`, EDA figures |
| **Model Training Lead** | Text normalization, TF-IDF vectorization, Logistic Regression & SVM training | `train_model.py`, saved `.pkl` models |
| **Evaluation Lead** | Performance metrics, confusion matrices, comparison plots, and reproducibility metadata | `evaluation.py`, evaluation reports |
| **Frontend / App Lead** | Interactive user interface and model inference integration | `app.py` |
| **Integration & Documentation Lead** | Configuration management, dependency control, repository integration, and technical documentation | `config.py`, `requirements.txt`, `README.md`, Final Report |

## Team Members
- Fajr Fahad Aldakheel — 2250000116
- Raneem Abdulhah Alharthi — 2250005846
- Jana Abdullah Almulhim — 2250002171
- Mayar Abdulrahman Almogbil — 2250002220
- Rana Khaled Almaimany — 2250000431
- Jana Abdullah Almulhim — 2250002171
- Mayar Abdulrahman Almogbil — 2250002220
- Rana Khaled Almaimany — 2250000431
