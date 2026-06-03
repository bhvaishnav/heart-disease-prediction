"""
preprocess.py
-------------
Data loading, cleaning, and feature engineering for the Heart Disease dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV dataset."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print basic dataset statistics."""
    print("\n--- Dataset Info ---")
    print(df.info())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Class Distribution ---")
    print(df['target'].value_counts(normalize=True).round(3))
    print("\n--- Statistical Summary ---")
    print(df.describe().round(2))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and remove duplicates.
    Numeric columns: fill with median.
    Categorical columns: fill with mode.
    """
    df = df.copy()

    # Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Removed {before - len(df)} duplicate rows")

    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[INFO] Imputed '{col}' with median={median_val:.2f}")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional features to improve model performance.
    """
    df = df.copy()

    # Age group buckets
    df['age_group'] = pd.cut(
        df['age'],
        bins=[0, 40, 55, 65, 100],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Cholesterol risk flag (>240 mg/dl is high risk)
    df['high_chol'] = (df['chol'] > 240).astype(int)

    # Heart rate reserve (proxy for cardiac fitness)
    df['hr_reserve'] = df['thalach'] - df['age']

    print("[INFO] Feature engineering complete — added age_group, high_chol, hr_reserve")
    return df


def split_features_target(df: pd.DataFrame, target_col: str = 'target'):
    """Separate features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_features(X_train, X_test):
    """
    Standardize features using StandardScaler fitted on training data only.
    Returns scaled arrays and the fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def get_train_test_split(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split to preserve class balance.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    print(f"[INFO] Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    return X_train, X_test, y_train, y_test


def run_preprocessing(filepath: str, test_size: float = 0.2, seed: int = 42):
    """
    Full preprocessing pipeline. Returns train/test splits ready for modeling.
    """
    df = load_data(filepath)
    inspect_data(df)
    df = clean_data(df)
    df = engineer_features(df)

    # Save cleaned version
    cleaned_path = filepath.replace('.csv', '_cleaned.csv')
    df.to_csv(cleaned_path, index=False)
    print(f"[INFO] Cleaned data saved to {cleaned_path}")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = get_train_test_split(X, y, test_size, seed)
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    return X_train_sc, X_test_sc, y_train, y_test, scaler


if __name__ == "__main__":
    run_preprocessing("../data/heart.csv")
