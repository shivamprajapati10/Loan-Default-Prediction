"""Project-wide configuration, paths, constants, and UCI German Credit mappings."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
DATA_PATH = DATA_DIR / "credit_risk_loan_default_german_credit (1).csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = BASE_DIR / "assets"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Target configuration
TARGET_COL = "credit_risk"
TARGET_MAPPING = {"Good": 0, "Bad": 1}
CLASS_NAMES = ["Good Credit", "Bad Credit"]

# UCI German Credit cost matrix:
# Predicting Good (0) when actual is Bad (1) costs 5 units (False Negative).
# Predicting Bad (1) when actual is Good (0) costs 1 unit (False Positive).
COST_FN = 5
COST_FP = 1

# Human-readable labels for UCI German Credit categorical codes
CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "checking_account_status": {
        "A11": "< 0 DM",
        "A12": "0 - 200 DM",
        "A13": ">= 200 DM / salary assignment",
        "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No credits taken / all paid back duly",
        "A31": "All credits at this bank paid back duly",
        "A32": "Existing credits paid back duly till now",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / other credits existing",
    },
    "purpose": {
        "A40": "Car (new)",
        "A41": "Car (used)",
        "A42": "Furniture / equipment",
        "A43": "Radio / television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_account_bonds": {
        "A61": "< 100 DM",
        "A62": "100 - 500 DM",
        "A63": "500 - 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / no savings account",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "< 1 year",
        "A73": "1 - 4 years",
        "A74": "4 - 7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "Male: divorced / separated",
        "A92": "Female: divorced / separated / married",
        "A93": "Male: single",
        "A94": "Male: married / widowed",
        "A95": "Female: single",
    },
    "other_debtors_guarantors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor",
    },
    "property": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other",
        "A124": "Unknown / no property",
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For free",
    },
    "job": {
        "A171": "Unemployed / unskilled - non-resident",
        "A172": "Unskilled - resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified",
    },
    "telephone": {
        "A191": "None",
        "A192": "Yes, registered",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "checking_account_status": "Checking Account Status",
    "duration_months": "Loan Duration (Months)",
    "credit_history": "Credit History",
    "purpose": "Loan Purpose",
    "credit_amount": "Credit Amount (DM)",
    "savings_account_bonds": "Savings Account / Bonds",
    "employment_since": "Employment Duration",
    "installment_rate_percent": "Installment Rate (% of Income)",
    "personal_status_sex": "Personal Status & Sex",
    "other_debtors_guarantors": "Other Debtors / Guarantors",
    "residence_since": "Years at Current Residence",
    "property": "Property Ownership",
    "age_years": "Age (Years)",
    "other_installment_plans": "Other Installment Plans",
    "housing": "Housing",
    "existing_credits": "Existing Credits at Bank",
    "job": "Job Category",
    "dependents": "Number of Dependents",
    "telephone": "Telephone Registered",
    "foreign_worker": "Foreign Worker",
}
