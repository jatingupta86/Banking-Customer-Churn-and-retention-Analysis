# Retail Banking Customer Churn & Retention Analysis

**Week 2: Data Cleaning and Pre-Processing**  
**Author:** Jatin Gupta  
**Internship:** YuvaIntern Virtual Data Analysis Apprentice Internship  
**Date:** December 17, 2026  

---

## Project Overview

This repository contains the **Week 2** data cleaning and pre-processing pipeline for the **Retail Banking Customer Churn & Retention Analysis** project. The script (`week2-code-.py`) loads **10 raw retail banking CSV tables** totaling **2,970,525 records**, performs comprehensive data quality auditing, standardizes date formats, handles semantic anomalies and outliers, engineers domain-specific features, generates before/after visualizations, and exports cleaned, analysis-ready datasets for Week 3 EDA and modeling.

---

## Dataset Structure

Place the following 10 raw CSV files in the project root directory (`DATA_DIR = "."`) before running the script:

| Key | Filename | Description |
| :--- | :--- | :--- |
| `accounts` | `accounts.csv` | Customer bank account details and balances |
| `branches` | `branches.csv` | Bank branch metadata and opening dates |
| `card_txns` | `card_transactions.csv` | Individual card transaction records |
| `cards` | `cards.csv` | Issued debit/credit cards, limits, and expiry dates |
| `customers` | `customers.csv` | Customer demographics, credit score, income, and join dates |
| `employees` | `employees.csv` | Bank employee records and hire dates |
| `loan_payments` | `loan_payments.csv` | Loan repayment transactions (principal & interest) |
| `loans` | `loans.csv` | Customer loan details and repayment statuses |
| `support_tickets` | `support_tickets.csv` | Customer support tickets and resolution timestamps |
| `transactions` | `transactions.csv` | General account transaction logs |

---

## Pipeline Steps

The `week2-code-.py` script executes the following automated workflow:

1. **Data Loading (`load_datasets`)**  
   Loads all 10 CSV files into a dictionary of pandas DataFrames and prints their shapes.

2. **Initial Data Quality Audit (`audit_quality`)**  
   Scans every table to report total missing values (`nulls`) and exact duplicate rows.

3. **Date Standardization (`standardize_dates`)**  
   Converts all `DD-MM-YYYY` object date columns across all 10 tables into `datetime64[ns]` format using `errors="coerce"` and logs any invalid dates.
   - `accounts`: `open_date`
   - `branches`: `opened_date`
   - `card_txns`: `txn_date`
   - `cards`: `issue_date`, `expiry_date`
   - `customers`: `date_of_birth`, `join_date`
   - `employees`: `hire_date`
   - `loan_payments`: `payment_date`
   - `loans`: `start_date`
   - `support_tickets`: `date_opened`, `date_resolved`
   - `transactions`: `txn_date`

4. **Anomaly & Integrity Handling (`clean_and_engineer`)**
   - **Loan Payment Arithmetic Check:** Verifies that `amount_paid` equals `principal_component + interest_component` across all loan payments and reports the maximum absolute difference.
   - **Zero Credit Limit Imputation:** Identifies Credit Cards where `credit_limit == 0`, flags them in `zero_limit_flag`, visualizes the before-imputation counts, and imputes missing limits using the median valid limit grouped by `card_type`.
   - **Duplicate Phone Flagging:** Flags duplicate phone numbers in `customers` via `is_dup_phone` while preserving `customer_id` integrity.
   - **Outlier Treatment:** Applies IQR capping (`Q3 + 1.5 * IQR`) to `accounts.balance` to create `balance_capped`, adds a log-transformed column `balance_log` (`np.log1p`), and plots before vs. after boxplots.

5. **Feature Engineering**
   - `customers`: `age` (years as of `2026-12-17`), `tenure_years`
   - `support_tickets`: `resolution_days` (`date_resolved - date_opened`)
   - `cards`: `card_validity_years`, `is_expired_by_date`
   - `loans`: `is_bad_loan` (binary flag for `Defaulted` or `Written Off` statuses)
   - **One-Hot Encoding:** Creates an ML-ready `customers_encoded` table by one-hot encoding `gender` and `occupation` (`drop_first=True`).

6. **Export Outputs (`save_outputs`)**  
   Saves all cleaned tables and visualizations into dedicated output directories.

---

## Generated Outputs

### Cleaned Data (`cleaned_data/`)
- `accounts_cleaned.csv`
- `cards_cleaned.csv`
- `customers_cleaned.csv`
- `loans_cleaned.csv`
- `support_tickets_cleaned.csv`
- `customers_encoded.csv` (ML-ready encoded customer features)

### Visualizations (`plots/`)
- `chart_zero_credit_limit.png` — Bar chart comparing valid vs. zero-limit credit cards by card type before imputation.
- `chart_balance_boxplot.png` — Side-by-side boxplot comparing raw vs. IQR-capped account balances.

---

## Getting Started

### Prerequisites
- Python 3.8+
- Required libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`

### Installation
```bash
pip install pandas numpy matplotlib seaborn
```

### Usage
Ensure the 10 raw CSV files are in the same directory as `week2-code-.py`, then run:

```bash
python week2-code-.py
```

The script will automatically create the `cleaned_data/` and `plots/` directories if they do not already exist.
