"""
feature_configs.py
------------------
Central column-schema registry for all three datasets.
Each config dict holds:
  - target         : name of the label column
  - drop_cols      : columns to remove before processing
  - cat_cols       : categorical columns to encode
  - num_cols       : numeric columns to scale / impute
  - datetime_cols  : date strings that need parsing (dropped after extraction)
"""

# ---------------------------------------------------------------------------
# 1. Credit Card Fraud  (creditcard.csv)
# ---------------------------------------------------------------------------
CREDIT_CARD_CONFIG = {
    "target": "Class",
    "drop_cols": ["Time"],          # Time has high cardinality; not useful as-is
    "cat_cols": [],                 # V1-V28 are already PCA-transformed floats
    "num_cols": ["Amount"] + [f"V{i}" for i in range(1, 29)],
    "datetime_cols": [],
    "pos_label": 1,
}

# ---------------------------------------------------------------------------
# 2. Insurance Claim Fraud  (insurance_claims.csv)
# ---------------------------------------------------------------------------
INSURANCE_CONFIG = {
    "target": "fraud_reported",
    "drop_cols": [
        "_c39",              # completely empty junk column
        "policy_number",     # high-cardinality ID
        "policy_bind_date",  # date string – drop (we won't derive features)
        "incident_date",     # date string – drop
        "incident_location", # free-text high-cardinality
        "insured_zip",       # high-cardinality zip
        "auto_model",        # very high cardinality
    ],
    "cat_cols": [
        "policy_state",
        "policy_csl",
        "insured_sex",
        "insured_education_level",
        "insured_occupation",
        "insured_hobbies",
        "insured_relationship",
        "incident_type",
        "collision_type",
        "incident_severity",
        "authorities_contacted",
        "incident_state",
        "incident_city",
        "property_damage",
        "police_report_available",
        "auto_make",
        "bodily_injuries",      # ordinal int but treated as cat for safety
    ],
    "num_cols": [
        "months_as_customer",
        "age",
        "policy_deductable",
        "policy_annual_premium",
        "umbrella_limit",
        "capital-gains",
        "capital-loss",
        "incident_hour_of_the_day",
        "number_of_vehicles_involved",
        "witnesses",
        "total_claim_amount",
        "injury_claim",
        "property_claim",
        "vehicle_claim",
        "auto_year",
    ],
    "datetime_cols": [],
    "pos_label": "Y",
}

# ---------------------------------------------------------------------------
# 3. Loan Default  (credit_risk_dataset.csv) — retired from the UI, kept for
#    ops continuity (MLflow registry, Grafana, drift/alerts). Hidden from the
#    frontend but still monitored so the platform reports on all four models.
# ---------------------------------------------------------------------------
LOAN_CONFIG = {
    "target": "loan_status",
    "drop_cols": [],
    "cat_cols": [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ],
    "num_cols": [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ],
    "datetime_cols": [],
    "pos_label": 1,
}

# ---------------------------------------------------------------------------
# 4. Cheque / Signature Fraud  (data/cnn/manifest.csv + data/cnn/{genuine,forged}/*.png)
# ---------------------------------------------------------------------------
# The "features" of an image model are the normalized pixels of a 128x128
# grayscale signature scan (16384 = 128 * 128). The manifest CSV maps every
# image path to its label (0 = genuine, 1 = forged) so the shared pipeline
# (representative_sample / evaluate / registry) works unchanged.
CHEQUE_CONFIG = {
    "target": "label",
    "drop_cols": [],
    "cat_cols": [],
    "num_cols": [f"p{i}" for i in range(128 * 128)],
    "datetime_cols": [],
    "pos_label": 1,
}
