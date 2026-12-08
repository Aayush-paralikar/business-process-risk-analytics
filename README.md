# Business Process Risk and Internal Controls Analytics

An analytics-driven application designed to identify potential operational risks, transaction anomalies, and internal control gaps in the Procure-to-Pay (P2P) / Accounts Payable (AP) process.

The application uses Python, SQL, and data analytics to examine financial transaction records, identify unusual patterns, and generate risk indicators that can support internal audit and risk assessment activities.

## Project Overview

Organizations process large volumes of financial transactions every day. Inadequate approval workflows, duplicate invoices, incomplete vendor information, and unusual payment patterns can create operational and financial risks.

This project addresses these challenges by analyzing transaction-level data and applying rule-based risk detection techniques to highlight potentially problematic records.

The application provides an interactive dashboard to explore transactions, review risk indicators, monitor data quality, and understand potential internal control weaknesses.

## Key Features

### 1. Transaction Data Analysis
- Generate and analyze synthetic Accounts Payable transaction data.
- Store transaction records in an SQLite database.
- Explore transaction details, vendor information, and approval records.
- Filter transactions based on different attributes.

### 2. Risk Identification
Identify potential risk indicators, including:
- Duplicate invoice numbers.
- Payments without recorded approval.
- High-value transactions.
- Missing vendor information.
- Invalid or inconsistent transaction dates.
- Overdue invoices.
- Unusual transaction patterns.

### 3. Internal Controls Analytics
- Evaluate transaction records against predefined control rules.
- Identify potential approval workflow gaps.
- Highlight transactions requiring further review.
- Maintain a structured risk register.

### 4. Data Quality Assessment
- Identify missing values.
- Detect duplicate records.
- Validate transaction fields.
- Highlight inconsistent or invalid data.

### 5. Interactive Dashboard
- View transaction summaries.
- Monitor risk categories.
- Explore flagged transactions.
- Review risk distribution.
- Export analytical results.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development and analytics |
| SQL | Data querying and analysis |
| SQLite | Database management |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |
| Pytest | Application testing |

## Application Workflow

1. Load synthetic transaction data.
2. Validate and clean the records.
3. Store structured data in SQLite.
4. Execute SQL queries to analyze transactions.
5. Apply predefined risk detection rules.
6. Calculate risk indicators and categorize findings.
7. Display results through an interactive dashboard.
8. Export risk and analytical reports.

## SQL Concepts Demonstrated

- SELECT, WHERE, ORDER BY
- GROUP BY and aggregate functions
- INNER JOIN and LEFT JOIN
- CASE statements
- Subqueries
- Common Table Expressions (CTEs)
- Window functions, where implemented

## Project Structure

```text
business-process-risk-analytics/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sample_transactions.csv
│
├── database/
│   └── database.py
│
├── modules/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── risk_detection.py
│   ├── sql_queries.py
│   └── reporting.py
│
├── pages/
│   ├── dashboard.py
│   ├── transactions.py
│   ├── risk_register.py
│   ├── data_quality.py
│   └── internal_controls.py
│
├── tests/
│   └── test_risk_detection.py
│
└── docs/
    └── methodology.md
```

*The structure above is illustrative; update it to match the actual repository.*

## Installation and Setup

### Prerequisites
- Python 3.10 or later
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/business-process-risk-analytics.git
cd business-process-risk-analytics
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application should open in your browser.

## Sample Use Cases

- Identifying potentially duplicate supplier invoices.
- Reviewing payments with missing approval records.
- Highlighting high-value transactions for additional review.
- Monitoring vendor and transaction data quality.
- Supporting preliminary internal control assessments.

## Business and Risk Consulting Relevance

This project demonstrates practical applications of:
- Data analytics in business processes.
- Risk identification and assessment.
- Internal controls monitoring.
- Financial transaction analysis.
- SQL-based data extraction.
- Data quality management.
- Analytical reporting and visualization.

## Limitations

- The application uses synthetic transaction data.
- Risk indicators are based on predefined rules.
- Flagged transactions are not confirmed cases of fraud.
- Results require human review and business context.
- The application is a learning prototype, not an enterprise audit platform.

## Future Enhancements

- Integrate machine learning for anomaly detection.
- Add configurable risk scoring.
- Support additional business processes.
- Integrate Power BI reporting.
- Add user authentication and role-based access.
- Connect to external databases.

## Disclaimer

This project is developed for educational and demonstration purposes. All sample transaction records are synthetic and do not represent actual financial or organizational data.
