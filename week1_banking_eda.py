"""
Week 1 Capstone Deliverable: Exploratory Data Analysis & Problem Definition
Customer Churn & Retention Analytics — Multi-Table Retail Banking Warehouse

Author: Data Analysis Apprentice
Stack: Python (pandas, numpy, matplotlib, seaborn)
Scope: 10 Relational Tables (2,970,525 Total Records)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Configure visual styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


# ==============================================================================
# 1. RELATIONAL SCHEMA & DATA QUALITY AUDIT
# ==============================================================================
TABLE_FILES = {
    "customers": "customers.csv",
    "accounts": "accounts.csv",
    "transactions": "transactions.csv",
    "cards": "cards.csv",
    "card_transactions": "card_transactions.csv",
    "loans": "loans.csv",
    "loan_payments": "loan_payments.csv",
    "support_tickets": "support_tickets.csv",
    "branches": "branches.csv",
    "employees": "employees.csv",
}

DATE_COLUMNS = {
    "customers": ["dob", "join_date"],
    "accounts": ["open_date"],
    "transactions": ["txn_date"],
    "cards": ["issue_date", "expiry_date"],
    "card_transactions": ["txn_date"],
    "loans": ["start_date"],
    "loan_payments": ["payment_date"],
    "support_tickets": ["date_opened", "date_resolved"],
    "branches": ["opened_date"],
    "employees": ["hire_date"],
}


def load_banking_warehouse(data_dir: str = "./data") -> dict[str, pd.DataFrame]:
    """Load all 10 relational CSV tables and parse DD-MM-YYYY date columns."""
    tables = {}
    for name, filename in TABLE_FILES.items():
        filepath = os.path.join(data_dir, filename)
        df = pd.read_csv(filepath)
        for col in DATE_COLUMNS.get(name, []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format="%d-%m-%Y", errors="coerce")
        tables[name] = df
    return tables


def run_schema_audit(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Audit row counts, column counts, nulls, duplicates, and primary keys."""
    audit_rows = []
    for name, df in tables.items():
        audit_rows.append(
            {
                "Table": TABLE_FILES[name],
                "Rows": len(df),
                "Cols": df.shape[1],
                "Nulls": int(df.isna().sum().sum()),
                "Duplicates": int(df.duplicated().sum()),
                "Primary_Key": df.columns[0],
            }
        )
    audit_df = pd.DataFrame(audit_rows)
    print("=== RELATIONAL SCHEMA AUDIT ===")
    print(audit_df.to_string(index=False))
    print(f"Total Relational Records: {audit_df['Rows'].sum():,}\n")
    return audit_df


# ==============================================================================
# 2. DATA QUALITY ANOMALY DETECTION (FOR WEEK 2 CLEANING)
# ==============================================================================
def detect_data_anomalies(tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Identify structural anomalies documented for Week 2 preprocessing."""
    customers = tables["customers"]
    accounts = tables["accounts"]
    cards = tables["cards"]
    tickets = tables["support_tickets"]

    # 1. Customers with zero deposit accounts
    deposit_holders = set(accounts["customer_id"].unique())
    non_deposit_customers = (~customers["customer_id"].isin(deposit_holders)).sum()

    # 2. Credit cards reporting credit_limit == 0
    credit_cards = cards[cards["card_type"] != "Debit"]
    zero_limit_credit_cards = (credit_cards["credit_limit"] == 0).sum()

    # 3. Open or Escalated support tickets with populated date_resolved
    premature_resolved = tickets[
        tickets["status"].isin(["Open", "Escalated"]) & tickets["date_resolved"].notna()
    ].shape[0]

    # 4. Account open_date earlier than customers.join_date
    merged_dates = accounts.merge(
        customers[["customer_id", "join_date"]], on="customer_id", how="left"
    )
    early_open_accounts = (merged_dates["open_date"] < merged_dates["join_date"]).sum()

    anomalies = {
        "non_deposit_customers": int(non_deposit_customers),
        "zero_limit_credit_cards": int(zero_limit_credit_cards),
        "premature_resolved_tickets": int(premature_resolved),
        "early_open_accounts": int(early_open_accounts),
    }

    print("=== KEY DATA QUALITY ANOMALIES ===")
    for k, v in anomalies.items():
        print(f"  - {k}: {v:,}")
    print()
    return anomalies


# ==============================================================================
# 3. DESCRIPTIVE STATISTICS & CUSTOMER RETENTION SEGMENTATION
# ==============================================================================
def compute_descriptive_stats(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute Count, Mean, SD, Min, Median, IQR, and Max across key numeric fields."""
    targets = [
        ("customers", "annual_income"),
        ("customers", "credit_score"),
        ("accounts", "balance"),
        ("transactions", "amount"),
        ("cards", "credit_limit"),
        ("card_transactions", "amount"),
        ("loans", "loan_amount"),
        ("loans", "interest_rate"),
        ("loan_payments", "amount_paid"),
        ("support_tickets", "csat"),
    ]
    rows = []
    for tbl, col in targets:
        s = tables[tbl][col].dropna()
        q25, q75 = np.percentile(s, [25, 75])
        rows.append(
            {
                "Table.Column": f"{tbl}.{col}",
                "Count": len(s),
                "Mean": round(s.mean(), 2),
                "SD": round(s.std(), 2),
                "Min": round(s.min(), 2),
                "Median": round(s.median(), 2),
                "IQR": round(q75 - q25, 2),
                "Max": round(s.max(), 2),
            }
        )
    stats_df = pd.DataFrame(rows)
    print("=== CONTINUOUS VARIABLE DESCRIPTIVE STATISTICS ===")
    print(stats_df.to_string(index=False))
    print()
    return stats_df


def build_customer_retention_cohorts(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Consolidate account statuses to customer_id grain into 5 retention segments."""
    customers = tables["customers"].copy()
    accounts = tables["accounts"].copy()
    tickets = tables["support_tickets"].copy()

    acc_agg = (
        accounts.groupby("customer_id")
        .agg(
            total_accounts=("account_id", "count"),
            active_accounts=("status", lambda x: (x == "Active").sum()),
            dormant_accounts=("status", lambda x: (x == "Dormant").sum()),
            closed_accounts=("status", lambda x: (x == "Closed").sum()),
            total_balance=("balance", "sum"),
        )
        .reset_index()
    )

    csat_agg = (
        tickets.groupby("customer_id")["csat"].mean().rename("mean_csat").reset_index()
    )

    cust_df = customers.merge(acc_agg, on="customer_id", how="left").merge(
        csat_agg, on="customer_id", how="left"
    )
    for col in ["total_accounts", "active_accounts", "dormant_accounts", "closed_accounts", "total_balance"]:
        cust_df[col] = cust_df[col].fillna(0)

    def classify_segment(row: pd.Series) -> str:
        if row["total_accounts"] == 0:
            return "No Deposit Account"
        if row["active_accounts"] == row["total_accounts"]:
            return "Fully Retained (All Active)"
        if row["closed_accounts"] == row["total_accounts"]:
            return "Hard Churned (All Closed)"
        if row["active_accounts"] == 0:
            return "Soft Churned (All Dormant/Closed)"
        return "Partial Attrition (Mixed)"

    cust_df["retention_segment"] = cust_df.apply(classify_segment, axis=1)

    summary = (
        cust_df.groupby("retention_segment")
        .agg(
            Customers=("customer_id", "count"),
            Median_Balance=("total_balance", "median"),
            Mean_Income=("annual_income", "mean"),
            Mean_Credit_Score=("credit_score", "mean"),
            Mean_CSAT=("mean_csat", "mean"),
        )
        .sort_values("Customers", ascending=False)
        .reset_index()
    )
    summary["Share_%"] = (summary["Customers"] / len(cust_df) * 100).round(2)

    print("=== CUSTOMER-LEVEL RETENTION COHORT BREAKDOWN (N = 60,000) ===")
    print(summary.to_string(index=False))
    print()
    return cust_df


# ==============================================================================
# 4. WEEK 1 EXPLORATORY VISUALIZATION DASHBOARD (FIGURE 1)
# ==============================================================================
def plot_week1_eda_dashboard(
    tables: dict[str, pd.DataFrame],
    cust_df: pd.DataFrame,
    output_path: str = "week1_banking_eda_dashboard.png",
) -> None:
    """Generate the 6-panel Week 1 Banking EDA summary chart."""
    accounts = tables["accounts"]
    cards = tables["cards"]
    tickets = tables["support_tickets"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Week 1 Banking EDA: Account Status, Product Mix & Core Financial Distributions",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Account Status Breakdown
    status_order = ["Active", "Dormant", "Closed"]
    status_counts = accounts["status"].value_counts().reindex(status_order)
    axes[0, 0].bar(status_counts.index, status_counts.values, color=["#24476E", "#C47D1A", "#A61C1C"])
    axes[0, 0].set_title("Account Status Breakdown (N = 95,000)", fontweight="bold")
    axes[0, 0].set_ylabel("Accounts")
    axes[0, 0].set_ylim(0, status_counts.max() * 1.18)
    for idx, val in enumerate(status_counts.values):
        axes[0, 0].text(
            idx, val + 1500, f"{val:,}\n({val / len(accounts) * 100:.1f}%)", ha="center", fontsize=9
        )

    # Panel 2: Account Status Share by Account Type (%)
    ct = pd.crosstab(accounts["account_type"], accounts["status"], normalize="index") * 100
    ct = ct[status_order]
    ct.plot(
        kind="bar",
        stacked=True,
        ax=axes[0, 1],
        color=["#24476E", "#C47D1A", "#A61C1C"],
        legend=True,
    )
    axes[0, 1].set_title("Account Status Share by Account Type (%)", fontweight="bold")
    axes[0, 1].set_ylabel("Share (%)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=25)

    # Panel 3: Deposit Balance Distribution
    sns.histplot(accounts["balance"], bins=45, kde=True, ax=axes[0, 2], color="#24476E")
    med_bal = accounts["balance"].median()
    mean_bal = accounts["balance"].mean()
    axes[0, 2].axvline(med_bal, color="#B91C1C", linestyle="--", label=f"Median: {med_bal:,.0f}")
    axes[0, 2].axvline(mean_bal, color="#D97706", linestyle="-.", label=f"Mean: {mean_bal:,.0f}")
    axes[0, 2].set_title("Deposit Balance Distribution (Right-Skewed)", fontweight="bold")
    axes[0, 2].set_xlabel("Balance")
    axes[0, 2].legend(fontsize=8.5)

    # Panel 4: Customer Retention Segments
    seg_order = [
        "Fully Retained (All Active)",
        "No Deposit Account",
        "Partial Attrition (Mixed)",
        "Soft Churned (All Dormant/Closed)",
        "Hard Churned (All Closed)",
    ]
    seg_counts = cust_df["retention_segment"].value_counts().reindex(seg_order)
    axes[1, 0].barh(
        seg_counts.index[::-1],
        seg_counts.values[::-1],
        color=["#A61C1C", "#C47D1A", "#3B7A57", "#64748B", "#24476E"],
    )
    axes[1, 0].set_title("Customer Retention Segments (N = 60,000)", fontweight="bold")
    axes[1, 0].set_xlabel("Customers")
    axes[1, 0].set_xlim(0, seg_counts.max() * 1.28)
    for idx, val in enumerate(seg_counts.values[::-1]):
        axes[1, 0].text(
            val + 600, idx, f"{val:,} ({val / len(cust_df) * 100:.1f}%)", va="center", fontsize=8.5
        )

    # Panel 5: Card Portfolio Status
    card_order = ["Active", "Blocked", "Expired"]
    card_counts = cards["status"].value_counts().reindex(card_order)
    axes[1, 1].bar(card_counts.index, card_counts.values, color=["#3B7A57", "#C47D1A", "#7C72A0"])
    axes[1, 1].set_title("Card Portfolio Status (N = 65,000)", fontweight="bold")
    axes[1, 1].set_ylabel("Cards")
    axes[1, 1].set_ylim(0, card_counts.max() * 1.18)
    for idx, val in enumerate(card_counts.values):
        axes[1, 1].text(
            idx, val + 1000, f"{val:,}\n({val / len(cards) * 100:.1f}%)", ha="center", fontsize=9
        )

    # Panel 6: Support Ticket Resolution Status
    ticket_order = ["Resolved", "Open", "Escalated"]
    ticket_counts = tickets["status"].value_counts().reindex(ticket_order)
    axes[1, 2].bar(ticket_counts.index, ticket_counts.values, color=["#3B7A57", "#C47D1A", "#A61C1C"])
    axes[1, 2].set_title("Support Ticket Resolution Status (N = 25,000)", fontweight="bold")
    axes[1, 2].set_ylabel("Tickets")
    axes[1, 2].set_ylim(0, ticket_counts.max() * 1.18)
    for idx, val in enumerate(ticket_counts.values):
        axes[1, 2].text(
            idx, val + 400, f"{val:,}\n({val / len(tickets) * 100:.1f}%)", ha="center", fontsize=9
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path)
    plt.close()
    print(f"Saved EDA visualization dashboard to: {output_path}")


if __name__ == "__main__":
    # Set DATA_DIR to the folder containing your 10 CSV files
    DATA_DIR = "./data"
    warehouse = load_banking_warehouse(DATA_DIR)
    run_schema_audit(warehouse)
    detect_data_anomalies(warehouse)
    compute_descriptive_stats(warehouse)
    customer_cohorts = build_customer_retention_cohorts(warehouse)
    plot_week1_eda_dashboard(warehouse, customer_cohorts)
