# Customer Churn & Retention Analytics — Retail Banking Warehouse

## Project Overview
This repository contains the Week 1 Exploratory Data Analysis (EDA), relational schema audit, problem definition, and six-week analytical strategy for a retail banking **Customer Churn & Retention** capstone project. Using Python (`pandas`, `numpy`, `matplotlib`, `seaborn`), the analysis integrates a 10-table relational banking warehouse totaling **2,970,525 records** across 60,000 customers, 95,000 deposit accounts, over two million account and card transactions, 22,000 loans, 600,000 loan repayments, 25,000 customer support tickets, 150 branches, and 1,800 employees.

## Repository Contents
* `week1_banking_eda.py` — End-to-end Python script for multi-table ingestion, relational integrity auditing, data anomaly detection, descriptive statistics, customer retention segmentation, and 6-panel EDA dashboard visualization.
* `Week1_Banking_Report_1.docx` — Comprehensive Week 1 Capstone Report documenting schema findings, customer cohort metrics, problem statement, testable hypotheses (H1–H5), and the 6-week roadmap.
* `README.md` — Project documentation and setup instructions.

## Key Week 1 Findings
* **Account-Level Attrition Baseline (N = 95,000):** 84.95% (`80,707`) of deposit accounts are Active, 10.03% (`9,526`) are Dormant, and 5.02% (`4,767`) are Closed.
* **Customer-Level Retention Segments (N = 60,000):**
  * **Fully Retained (All Active):** 34,899 customers (58.16%) — Median Balance: `62,305.98`
  * **No Deposit Account:** 12,360 customers (20.60%) — Card/loan-only relationships
  * **Partial Attrition (Mixed Statuses):** 9,478 customers (15.80%) — Highest Median Balance: `114,592.96`
  * **Soft Churned (All Dormant/Closed):** 2,303 customers (3.84%) — Median Balance: `36,104.34`
  * **Hard Churned (All Closed):** 960 customers (1.60%) — Median Balance: `31,822.60`
* **Structural Anomalies Flagged for Week 2 Preprocessing:**
  1. `12,360` customers hold zero deposit accounts in `accounts.csv`.
  2. `16,025` of `29,300` credit cards report a `credit_limit` of `0`.
  3. `4,949` Open/Escalated support tickets contain a populated `date_resolved` field.
  4. `46,435` deposit accounts have an `open_date` preceding the customer's `join_date`.

## Tech Stack & How to Run
* **Language:** Python 3.9+
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn

# Place the 10 relational CSV files inside a ./data directory and run:
python week1_banking_eda.py
