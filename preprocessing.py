"""
preprocessing.py
-----------------
Data cleaning, feature engineering, and encoding pipeline for the
AI Military Intelligence Threat Analysis Dashboard.

This module is shared between train_model.py (offline training) and
app.py (live single-record inference), so the exact same transformation
logic is guaranteed to be applied in both places.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ----------------------------------------------------------------------
# Column groups
# ----------------------------------------------------------------------
CATEGORICAL_COLUMNS = [
    "Country", "Region", "Attack_Type", "Target_Type", "Weapon_Type",
    "Intel_Reliability", "Threat_Source", "Weather",
]

NUMERIC_COLUMNS = [
    "Latitude", "Longitude", "Casualties", "Civilian_Casualties",
    "Military_Casualties", "Infrastructure_Damage", "Previous_Attacks",
    "Border_Activity", "Cyber_Involvement", "Response_Time",
    "Population_Density", "Economic_Importance", "Strategic_Value",
]

ENGINEERED_COLUMNS = [
    "Total_Casualty_Ratio", "Threat_Density_Index", "Danger_Composite",
    "Month", "DayOfWeek", "Is_Weekend",
]

TARGET_COLUMN = "Threat_Level"

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + ENGINEERED_COLUMNS


class IncidentPreprocessor:
    """
    Encapsulates the full preprocessing pipeline:
      1. Missing value imputation
      2. Feature engineering
      3. Categorical encoding (LabelEncoder per column)
      4. Numeric standardization (StandardScaler)

    Fit once on training data, then reused for both evaluation and
    single-record live predictions from the Streamlit UI.
    """

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.target_encoder = LabelEncoder()
        self.numeric_fill_values: dict[str, float] = {}
        self.categorical_fill_values: dict[str, str] = {}
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Missing value handling
    # ------------------------------------------------------------------
    def _handle_missing(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()

        for col in NUMERIC_COLUMNS:
            if col not in df.columns:
                continue
            if fit:
                fill_val = df[col].median()
                self.numeric_fill_values[col] = fill_val
            fill_val = self.numeric_fill_values.get(col, 0)
            df[col] = df[col].fillna(fill_val)

        for col in CATEGORICAL_COLUMNS:
            if col not in df.columns:
                continue
            if fit:
                fill_val = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
                self.categorical_fill_values[col] = fill_val
            fill_val = self.categorical_fill_values.get(col, "Unknown")
            df[col] = df[col].fillna(fill_val)

        return df

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    @staticmethod
    def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        total_cas = df["Casualties"].replace(0, np.nan)
        df["Total_Casualty_Ratio"] = (
            df["Civilian_Casualties"] / total_cas
        ).fillna(0).clip(0, 1)

        df["Threat_Density_Index"] = (
            (df["Population_Density"] / 1000.0)
            * (df["Strategic_Value"] / 100.0)
        )

        df["Danger_Composite"] = (
            df["Casualties"] * 0.4
            + df["Infrastructure_Damage"] * 0.25
            + df["Previous_Attacks"] * 0.2
            + df["Border_Activity"] * 10
            + df["Cyber_Involvement"] * 8
        )

        if "Date" in df.columns:
            date_parsed = pd.to_datetime(df["Date"], errors="coerce")
            df["Month"] = date_parsed.dt.month.fillna(1).astype(int)
            df["DayOfWeek"] = date_parsed.dt.dayofweek.fillna(0).astype(int)
            df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)
        else:
            df["Month"] = 1
            df["DayOfWeek"] = 0
            df["Is_Weekend"] = 0

        return df

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def _encode_categorical(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        for col in CATEGORICAL_COLUMNS:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                # handle unseen categories gracefully at inference time
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in le.classes_ else le.classes_[0]
                )
                df[col] = le.transform(df[col])
        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame):
        df = self._handle_missing(df, fit=True)
        df = self._engineer_features(df)
        df = self._encode_categorical(df, fit=True)

        X = df[FEATURE_COLUMNS].copy()
        X[NUMERIC_COLUMNS + ENGINEERED_COLUMNS] = self.scaler.fit_transform(
            X[NUMERIC_COLUMNS + ENGINEERED_COLUMNS]
        )

        y = self.target_encoder.fit_transform(df[TARGET_COLUMN].astype(str))
        self.is_fitted = True
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fit before calling transform().")

        df = self._handle_missing(df, fit=False)
        df = self._engineer_features(df)
        df = self._encode_categorical(df, fit=False)

        X = df[FEATURE_COLUMNS].copy()
        X[NUMERIC_COLUMNS + ENGINEERED_COLUMNS] = self.scaler.transform(
            X[NUMERIC_COLUMNS + ENGINEERED_COLUMNS]
        )
        return X

    def decode_target(self, encoded_labels):
        return self.target_encoder.inverse_transform(encoded_labels)

    def target_classes(self):
        return list(self.target_encoder.classes_)
