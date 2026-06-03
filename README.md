# Heart Disease Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)

A supervised machine learning project that predicts the presence of heart disease in patients using clinical features. Implements and compares **Linear Regression**, **Decision Tree**, and **Random Forest** classifiers with full model evaluation including confusion matrices and ROC curves.

---

## Problem Statement

Heart disease is the leading cause of death globally. Early prediction using patient clinical data can significantly improve survival rates. This project builds a predictive model using the **UCI Heart Disease Dataset** to classify whether a patient is likely to have heart disease based on 13 clinical attributes.

---

## Dataset

**Source:** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)

| Feature | Description |
|---|---|
| `age` | Age of the patient |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels colored by fluoroscopy |
| `thal` | Thalassemia type |
| `target` | **1 = Heart disease present, 0 = Absent** |

- **Rows:** 303 patients
- **Classes:** Binary (0 / 1)
- **Missing values:** Handled via median imputation

---

## Project Structure

```
heart-disease-prediction/
│
├── data/
│   ├── heart.csv                  # Raw dataset
│   └── heart_cleaned.csv          # Preprocessed dataset
│
├── notebooks/
│   └── Heart_Disease_EDA.ipynb    # Exploratory Data Analysis
│
├── src/
│   ├── preprocess.py              # Data cleaning & feature engineering
│   ├── train.py                   # Model training pipeline
│   ├── evaluate.py                # Metrics, confusion matrix, ROC
│   └── predict.py                 # Inference on new data
│
├── models/
│   ├── logistic_regression.pkl    # Saved LR model
│   ├── decision_tree.pkl          # Saved DT model
│   └── random_forest.pkl          # Saved RF model
│
├── reports/
│   └── figures/
│       ├── confusion_matrix_rf.png
│       ├── roc_curve_comparison.png
│       └── feature_importance.png
│
├── tests/
│   └── test_pipeline.py           # Unit tests
│
├── requirements.txt
├── README.md
└── main.py                        # Entry point — run full pipeline
```

---

## Algorithms Implemented

| Algorithm | Type | Key Hyperparameters |
|---|---|---|
| Logistic Regression | Linear | C=1.0, max_iter=200 |
| Decision Tree | Non-linear | max_depth=5, min_samples_leaf=5 |
| Random Forest | Ensemble | n_estimators=100, max_depth=8 |

---

## Results

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|---|---|---|---|---|---|
| Logistic Regression | 85.2% | 0.86 | 0.84 | 0.85 | 0.91 |
| Decision Tree | 81.9% | 0.82 | 0.82 | 0.82 | 0.82 |
| **Random Forest** | **88.5%** | **0.89** | **0.88** | **0.88** | **0.94** |

**Random Forest achieved the best performance** with 88.5% accuracy and AUC of 0.94.

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline
```bash
python main.py
```

---

## Usage

### Train a specific model
```bash
python src/train.py --model random_forest --test_size 0.2 --seed 42
```

### Predict on new data
```bash
python src/predict.py --input data/new_patients.csv --model models/random_forest.pkl
```

### Run the Jupyter notebook
```bash
jupyter notebook notebooks/Heart_Disease_EDA.ipynb
```

---

## Key Visualizations

- **Correlation heatmap** — identifies relationships between features
- **Confusion matrix** — shows true/false positives and negatives per model
- **ROC curves** — compares all three models on one plot with AUC scores
- **Feature importance** — which features the Random Forest relies on most

---

## Concepts Covered

- Supervised learning (binary classification)
- Data preprocessing — imputation, encoding, standardization
- Train/test splitting with stratification
- Hyperparameter tuning
- Model evaluation — accuracy, precision, recall, F1, AUC
- Confusion matrix interpretation
- ROC/AUC curve analysis
- Feature importance from ensemble models
- Model serialization with `joblib`

---

## License

MIT License — free to use for academic and commercial purposes.

---

## Author

**Your Name**  
Internship Project — Machine Learning  
*[Your College / University]*
