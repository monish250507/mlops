"""
preprocessor.py  (v2)
---------------------
Modular preprocessing pipeline for all three XENOS datasets.
v2 adds domain-specific feature engineering for Insurance and Loan datasets
to improve model discriminative power.

Classes
-------
BasePreprocessor       - abstract interface: fit(), transform(), fit_transform()
CreditCardPreprocessor - handles creditcard.csv
InsurancePreprocessor  - handles insurance_claims.csv  (+ engineered features)
LoanPreprocessor       - handles credit_risk_dataset.csv (+ engineered features)
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod

from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from pipeline.feature_configs import CREDIT_CARD_CONFIG, INSURANCE_CONFIG, CHEQUE_CONFIG


# ===========================================================================
# Base class
# ===========================================================================
class BasePreprocessor(ABC):
    """Abstract base class -- all preprocessors must implement fit/transform."""

    def __init__(self, config: dict):
        self.config = config
        self._fitted = False

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BasePreprocessor":
        ...

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> tuple:
        """Returns (X, y) as numpy arrays."""
        ...

    def fit_transform(self, df: pd.DataFrame) -> tuple:
        return self.fit(df).transform(df)

    def _split_target(self, df: pd.DataFrame):
        target = self.config["target"]
        X = df.drop(columns=[target])
        y = df[target].copy()
        return X, y


# ===========================================================================
# 1. Credit Card
# ===========================================================================
class CreditCardPreprocessor(BasePreprocessor):
    """
    Preprocessing for creditcard.csv.
    Steps:
      - Drop Time column
      - Scale 'Amount' with StandardScaler (V1-V28 already PCA-scaled)
    """

    def __init__(self):
        super().__init__(CREDIT_CARD_CONFIG)
        self._scaler = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "CreditCardPreprocessor":
        X, _ = self._split_target(df)
        X = X.drop(columns=self.config["drop_cols"], errors="ignore")
        self._scaler.fit(X[["Amount"]])
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple:
        assert self._fitted, "Call fit() before transform()"
        X, y = self._split_target(df)
        X = X.drop(columns=self.config["drop_cols"], errors="ignore").copy()
        X["Amount"] = self._scaler.transform(X[["Amount"]])
        return X.values.astype(np.float32), y.values


# ===========================================================================
# 2. Insurance Claims
# ===========================================================================
class InsurancePreprocessor(BasePreprocessor):
    """
    Preprocessing for insurance_claims.csv.
    Steps:
      - Drop junk / ID / date columns
      - Impute missing categoricals with mode
      - OrdinalEncoder on all categorical columns
      - SimpleImputer (median) + domain feature engineering + StandardScaler
      - Encode target Y/N to 1/0
    
    Engineered features (added after imputation, before scaling):
      - claim_to_premium  : total_claim_amount / policy_annual_premium
      - injury_fraction   : injury_claim / total_claim_amount
      - property_fraction : property_claim / total_claim_amount
      - vehicle_fraction  : vehicle_claim / total_claim_amount
      - net_capital       : capital-gains - capital-loss
    """

    def __init__(self):
        super().__init__(INSURANCE_CONFIG)
        self._cat_imputer = SimpleImputer(strategy="most_frequent")
        self._num_imputer = SimpleImputer(strategy="median")
        self._encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        self._scaler = StandardScaler()
        self._cat_cols_present: list = []
        self._num_cols_present: list = []

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=self.config["drop_cols"], errors="ignore").copy()

    def _engineer_features(self, X_num_df: pd.DataFrame) -> pd.DataFrame:
        """Add domain-specific ratio features. No leakage -- pure arithmetic."""
        df = X_num_df.copy()
        total   = df.get("total_claim_amount",   pd.Series(0, index=df.index)).abs() + 1
        premium = df.get("policy_annual_premium", pd.Series(1, index=df.index)).abs() + 1
        df["claim_to_premium"]  = df.get("total_claim_amount", pd.Series(0, index=df.index)) / premium
        df["injury_fraction"]   = df.get("injury_claim",       pd.Series(0, index=df.index)) / total
        df["property_fraction"] = df.get("property_claim",     pd.Series(0, index=df.index)) / total
        df["vehicle_fraction"]  = df.get("vehicle_claim",      pd.Series(0, index=df.index)) / total
        cap_g = df.get("capital-gains", pd.Series(0, index=df.index))
        cap_l = df.get("capital-loss",  pd.Series(0, index=df.index))
        df["net_capital"] = cap_g - cap_l
        return df

    def fit(self, df: pd.DataFrame) -> "InsurancePreprocessor":
        df = self._prepare(df)
        X, _ = self._split_target(df)

        self._cat_cols_present = [c for c in self.config["cat_cols"] if c in X.columns]
        self._num_cols_present = [c for c in self.config["num_cols"] if c in X.columns]

        # Categorical pipeline
        self._cat_imputer.fit(X[self._cat_cols_present])
        X_cat_imp = pd.DataFrame(
            self._cat_imputer.transform(X[self._cat_cols_present]),
            columns=self._cat_cols_present,
        )
        self._encoder.fit(X_cat_imp)

        # Numeric pipeline (impute -> engineer -> scale)
        self._num_imputer.fit(X[self._num_cols_present])
        X_num_imp = pd.DataFrame(
            self._num_imputer.transform(X[self._num_cols_present]),
            columns=self._num_cols_present,
        )
        X_num_eng = self._engineer_features(X_num_imp)
        self._scaler.fit(X_num_eng)

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple:
        assert self._fitted, "Call fit() before transform()"
        df = self._prepare(df)
        X, y = self._split_target(df)

        # Categorical
        X_cat = pd.DataFrame(
            self._cat_imputer.transform(X[self._cat_cols_present]),
            columns=self._cat_cols_present, index=X.index,
        )
        X_cat_enc = pd.DataFrame(
            self._encoder.transform(X_cat),
            columns=self._cat_cols_present, index=X.index,
        )

        # Numeric: impute -> engineer -> scale
        X_num = pd.DataFrame(
            self._num_imputer.transform(X[self._num_cols_present]),
            columns=self._num_cols_present, index=X.index,
        )
        X_num_eng = self._engineer_features(X_num)
        X_num_scaled = pd.DataFrame(
            self._scaler.transform(X_num_eng),
            columns=X_num_eng.columns, index=X.index,
        )

        X_final = pd.concat([X_cat_enc, X_num_scaled], axis=1).values.astype(np.float32)
        y_enc = (y == "Y").astype(int).values
        return X_final, y_enc


# ===========================================================================
# 3. Loan / Credit Risk
# ===========================================================================
class LoanPreprocessor(BasePreprocessor):
    """
    Preprocessing for credit_risk_dataset.csv.
    Steps:
      - LabelEncode categorical columns
      - Median-impute numeric columns
      - Domain feature engineering
      - StandardScaler on all numeric+engineered features

    Engineered features:
      - debt_to_income  : loan_amnt / person_income
      - interest_load   : loan_amnt * loan_int_rate / person_income (annual cost ratio)
    """

    def __init__(self):
        super().__init__(LOAN_CONFIG)
        self._label_encoders: dict = {}
        self._num_imputer = SimpleImputer(strategy="median")
        self._scaler = StandardScaler()
        self._cat_cols_present: list = []
        self._num_cols_present: list = []

    def _engineer_features(self, X_num_df: pd.DataFrame) -> pd.DataFrame:
        """Add credit-risk domain ratio features. No leakage -- pure arithmetic."""
        df = X_num_df.copy()
        income   = df.get("person_income", pd.Series(1, index=df.index)).abs() + 1
        loan_amnt = df.get("loan_amnt", pd.Series(0, index=df.index))
        int_rate  = df.get("loan_int_rate", pd.Series(0, index=df.index)).fillna(0)
        df["debt_to_income"]  = loan_amnt / income
        df["interest_load"]   = (loan_amnt * int_rate / 100) / income
        return df

    def fit(self, df: pd.DataFrame) -> "LoanPreprocessor":
        X, _ = self._split_target(df)

        self._cat_cols_present = [c for c in self.config["cat_cols"] if c in X.columns]
        self._num_cols_present = [c for c in self.config["num_cols"] if c in X.columns]

        # Label encoders
        for col in self._cat_cols_present:
            le = LabelEncoder()
            le.fit(X[col].astype(str))
            self._label_encoders[col] = le

        # Numeric: impute -> engineer -> scale
        self._num_imputer.fit(X[self._num_cols_present])
        X_num_imp = pd.DataFrame(
            self._num_imputer.transform(X[self._num_cols_present]),
            columns=self._num_cols_present,
        )
        X_num_eng = self._engineer_features(X_num_imp)
        self._scaler.fit(X_num_eng)

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple:
        assert self._fitted, "Call fit() before transform()"
        X, y = self._split_target(df)

        # Categorical
        X_cat = pd.DataFrame(index=X.index)
        for col in self._cat_cols_present:
            le = self._label_encoders[col]
            X_cat[col] = le.transform(X[col].astype(str))

        # Numeric: impute -> engineer -> scale
        X_num = pd.DataFrame(
            self._num_imputer.transform(X[self._num_cols_present]),
            columns=self._num_cols_present, index=X.index,
        )
        X_num_eng = self._engineer_features(X_num)
        X_num_scaled = pd.DataFrame(
            self._scaler.transform(X_num_eng),
            columns=X_num_eng.columns, index=X.index,
        )

        X_final = pd.concat([X_cat, X_num_scaled], axis=1).values.astype(np.float32)
        return X_final, y.values


# ===========================================================================
# 4. Cheque / Signature Fraud  (image pipeline)
# ===========================================================================
class ChequePreprocessor(BasePreprocessor):
    """
    Image preprocessing for the cheque/signature CNN.

    The shared pipeline operates on a MANIFEST dataframe whose rows are
    {path, label}. transform() loads each PNG, converts it to grayscale,
    resizes it to 128x128, normalizes pixels to [0,1] and returns
    X with shape (n, 128, 128, 1).

    fit() additionally records the training-set image statistics
    (mean / std intensity) used as the drift-detection baseline.
    """

    IMG_SIZE = 128

    def __init__(self):
        super().__init__(CHEQUE_CONFIG)
        self._cat_cols_present: list = []
        self._num_cols_present: list = []
        self._baseline_mean_intensity: float = 0.0
        self._baseline_std_intensity: float = 0.0

    def _load_images(self, paths) -> np.ndarray:
        from PIL import Image
        images = []
        for p in paths:
            with Image.open(p).convert("L") as img:
                img = img.resize((self.IMG_SIZE, self.IMG_SIZE), Image.BILINEAR)
                images.append(np.asarray(img, dtype=np.float32) / 255.0)
        if not images:
            return np.zeros((0, self.IMG_SIZE, self.IMG_SIZE, 1), dtype=np.float32)
        arr = np.stack(images).astype(np.float32)
        return arr.reshape(-1, self.IMG_SIZE, self.IMG_SIZE, 1)

    def fit(self, df: pd.DataFrame) -> "ChequePreprocessor":
        X, _ = self.transform(df)
        if len(X):
            self._baseline_mean_intensity = float(X.mean())
            self._baseline_std_intensity = float(X.std())
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple:
        df = df.copy()
        if "path" not in df.columns:
            raise ValueError("ChequePreprocessor expects a 'path' column of image paths")
        paths = [str(p) for p in df["path"].tolist()]
        X = self._load_images(paths)
        y = df["label"].to_numpy(dtype=int) if "label" in df.columns else np.zeros(len(df), dtype=int)
        return X, y
