"""
Week 2: Data Cleaning and Pre-Processing
Project: Retail Banking Customer Churn & Retention Analysis
Author: Jatin Gupta
Internship: YuvaIntern Virtual Data Analysis Apprentice Internship
Date: December 17, 2026

Description:
    Loads all 10 retail banking CSV tables (2,970,525 records), performs data
    quality auditing, standardizes date formats, handles semantic anomalies
    and outliers, engineers domain-specific features, generates before/after
    visualizations, and exports cleaned datasets ready for Week 3 EDA/modeling.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Plot styling
sns.set_theme(style="whitegrid", palette="muted")

# Configuration
DATA_DIR = "."  # Folder containing the 10 raw CSV files
OUTPUT_DIR = "cleaned_data"
PLOTS_DIR = "plots"
REF_DATE = pd.Timestamp("2026-12-17")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_datasets(data_dir: str) -> dict:
    """Load all 10 banking CSV files into a dictionary of DataFrames."""
    files = {
        "accounts": "accounts.csv",
        "branches": "branches.csv",
        "card_txns": "card_transactions.csv",
        "cards": "cards.csv",
        "customers": "customers.csv",
        "employees": "employees.csv",
        "loan_payments": "loan_payments.csv",
        "loans": "loans.csv",
        "support_tickets": "support_tickets.csv",
        "transactions": "transactions.csv",
    }
    dfs = {}
    for name, filename in files.items():
        path = os.path.join(data_dir, filename)
        dfs[name] = pd.read_csv(path)
        print(f"Loaded {filename:22s} | Shape: {dfs[name].shape}")
    return dfs


def audit_quality(dfs: dict) -> None:
    """Print summary of nulls and exact duplicate rows across all tables."""
    print("\n--- Initial Data Quality Audit ---")
    for name, df in dfs.items():
        nulls = df.isnull().sum().sum()
        dupes = df.duplicated().sum()
        print(f"{name:16s} | Nulls: {nulls:3d} | Exact Duplicates: {dupes:3d}")


def standardize_dates(dfs: dict) -> None:
    """Convert all DD-MM-YYYY object date columns to datetime64[ns]."""
    date_cols_map = {
        "accounts": ["open_date"],
        "branches": ["opened_date"],
        "card_txns": ["txn_date"],
        "cards": ["issue_date", "expiry_date"],
        "customers": ["date_of_birth", "join_date"],
        "employees": ["hire_date"],
        "loan_payments": ["payment_date"],
        "loans": ["start_date"],
        "support_tickets": ["date_opened", "date_resolved"],
        "transactions": ["txn_date"],
    }
    print("\n--- Standardizing Date Columns ---")
    for name, cols in date_cols_map.items():
        for col in cols:
            dfs[name][col] = pd.to_datetime(
                dfs[name][col], format="%d-%m-%Y", errors="coerce"
            )
            invalid_count = dfs[name][col].isna().sum()
            print(f"{name}.{col:15s} -> datetime64[ns] (invalid: {invalid_count})")


def plot_zero_credit_limits(cards: pd.DataFrame, save_path: str) -> None:
    """Save bar chart showing credit_limit == 0 anomalies before imputation."""
    credit_cards = cards[cards["card_type"].str.startswith("Credit")].copy()
    zero_counts = credit_cards.groupby("card_type")["credit_limit"].apply(
        lambda s: (s == 0).sum()
    )
    valid_counts = credit_cards.groupby("card_type")["credit_limit"].apply(
        lambda s: (s > 0).sum()
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(zero_counts.index))
    width = 0.35

    b1 = ax.bar(
        x - width / 2, zero_counts.values, width, label="Zero Limit (Anomaly)", color="#d9534f"
    )
    b2 = ax.bar(
        x + width / 2, valid_counts.values, width, label="Valid Limit (> 0)", color="#5cb85c"
    )
    ax.set_title("Credit Card Limit Anomalies by Card Type (Before Imputation)", fontweight="bold")
    ax.set_ylabel("Number of Cards")
    ax.set_xticks(x)
    ax.set_xticklabels(zero_counts.index)
    ax.legend()

    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 200,
            f"{int(bar.get_height()):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_balance_boxplots(accounts: pd.DataFrame, upper_cap: float, save_path: str) -> None:
    """Save before vs. after boxplots for accounts.balance IQR capping."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    sns.boxplot(y=accounts["balance"], ax=axes[0], color="#4e79a7")
    axes[0].set_title("Account Balance (Raw)", fontweight="bold")
    axes[0].set_ylabel("Balance (INR)")

    sns.boxplot(y=accounts["balance_capped"], ax=axes[1], color="#59a14f")
    axes[1].set_title(f"Account Balance (IQR Capped at ₹{upper_cap:,.0f})", fontweight="bold")
    axes[1].set_ylabel("Balance (INR)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def clean_and_engineer(dfs: dict) -> pd.DataFrame:
    """Apply anomaly treatment, outlier capping, and feature engineering."""
    cards = dfs["cards"]
    customers = dfs["customers"]
    accounts = dfs["accounts"]
    support_tickets = dfs["support_tickets"]
    loans = dfs["loans"]
    loan_payments = dfs["loan_payments"]

    # 1. Verify loan payment arithmetic integrity
    max_diff = (
        loan_payments["amount_paid"]
        - (loan_payments["principal_component"] + loan_payments["interest_component"])
    ).abs().max()
    print(f"\nLoan payments max arithmetic diff: {max_diff:.6f}")

    # 2. Plot credit card zero-limit anomalies BEFORE imputation
    plot_zero_credit_limits(cards, os.path.join(PLOTS_DIR, "chart_zero_credit_limit.png"))

    # 3. Flag and impute Credit Cards with credit_limit == 0 using group median
    credit_mask = cards["card_type"].str.startswith("Credit")
    cards["zero_limit_flag"] = (credit_mask & (cards["credit_limit"] == 0)).astype(int)
    valid_medians = (
        cards.loc[credit_mask & (cards["credit_limit"] > 0)]
        .groupby("card_type")["credit_limit"]
        .median()
    )
    for ctype, med_val in valid_medians.items():
        mask = (cards["card_type"] == ctype) & (cards["credit_limit"] == 0)
        cards.loc[mask, "credit_limit"] = med_val
    print(f"Imputed {cards['zero_limit_flag'].sum():,} credit cards with zero limit.")

    # 4. Flag duplicate phone numbers in customers (preserve customer_id integrity)
    customers["is_dup_phone"] = customers["phone"].duplicated(keep=False).astype(int)
    print(f"Flagged duplicate phone rows in customers: {customers['is_dup_phone'].sum()}")

    # 5. Outlier treatment on accounts.balance (IQR capping + log1p transform)
    q1 = accounts["balance"].quantile(0.25)
    q3 = accounts["balance"].quantile(0.75)
    iqr = q3 - q1
    upper_cap = q3 + 1.5 * iqr
    accounts["balance_capped"] = accounts["balance"].clip(upper=upper_cap)
    accounts["balance_log"] = np.log1p(accounts["balance"])
    print(f"Applied IQR cap to accounts.balance at ₹{upper_cap:,.2f}")

    # Plot before vs. after boxplots
    plot_balance_boxplots(
        accounts, upper_cap, os.path.join(PLOTS_DIR, "chart_balance_boxplot.png")
    )

    # 6. Feature engineering
    customers["age"] = ((REF_DATE - customers["date_of_birth"]).dt.days / 365.25).astype(int)
    customers["tenure_years"] = ((REF_DATE - customers["join_date"]).dt.days / 365.25).round(2)

    support_tickets["resolution_days"] = (
        support_tickets["date_resolved"] - support_tickets["date_opened"]
    ).dt.days

    cards["card_validity_years"] = (
        (cards["expiry_date"] - cards["issue_date"]).dt.days / 365.25
    ).round(1)
    cards["is_expired_by_date"] = (cards["expiry_date"] < REF_DATE).astype(int)

    loans["is_bad_loan"] = loans["status"].isin(["Defaulted", "Written Off"]).astype(int)

    # 7. One-hot encoding example (ML-ready customer table)
    customers_encoded = pd.get_dummies(
        customers[
            [
                "customer_id",
                "gender",
                "occupation",
                "credit_score",
                "annual_income",
                "age",
                "tenure_years",
                "is_dup_phone",
            ]
        ],
        columns=["gender", "occupation"],
        drop_first=True,
    )
    print(f"Created customers_encoded table with shape: {customers_encoded.shape}")
    return customers_encoded


def save_outputs(dfs: dict, customers_encoded: pd.DataFrame) -> None:
    """Save cleaned tables and ML-ready encoded dataset."""
    print("\n--- Saving Cleaned Outputs ---")
    for name in ["accounts", "cards", "customers", "loans", "support_tickets"]:
        out_path = os.path.join(OUTPUT_DIR, f"{name}_cleaned.csv")
        dfs[name].to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    enc_path = os.path.join(OUTPUT_DIR, "customers_encoded.csv")
    customers_encoded.to_csv(enc_path, index=False)
    print(f"Saved: {enc_path}")


if __name__ == "__main__":
    datasets = load_datasets(DATA_DIR)
    audit_quality(datasets)
    standardize_dates(datasets)
    encoded_customers = clean_and_engineer(datasets)
    save_outputs(datasets, encoded_customers)
    print("\nWeek 2 data cleaning & pre-processing pipeline completed successfully.")

    
