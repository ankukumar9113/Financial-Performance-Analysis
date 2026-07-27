# Financial Performance Dashboard & Predictive Analytics: Ashok Leyland

An interactive data analytics dashboard and machine learning project for analyzing **Ashok Leyland's** quarterly financial performance from **Q4 FY23 (Mar 2023)** to **Q4 FY26 (Mar 2026)**.

---

## Project Overview

This repository provides an end-to-end analytics workflow:
1. **Data Preprocessing & Cleaning**: Cleans raw financial metrics, handles missing values, and creates derived metric features (e.g., Sales Growth, Net Profit Growth, Profit Trend).
2. **Exploratory Data Analysis (EDA)**: Analyzes financial trajectories, margin performance, and quarterly seasonality.
3. **Machine Learning Modeling**: Compares classification models (Logistic Regression, Decision Tree) to predict profit growth trends.
4. **Interactive Dashboard**: A **Streamlit** web application to visualize Key Performance Indicators (KPIs), charts, and predictive model comparisons.

---

## Technology Stack

- **Python 3.x**
- **Streamlit**: Web dashboard framework
- **Pandas**: Data manipulation and feature engineering
- **Matplotlib & Seaborn**: Static data visualization
- **Scikit-Learn**: Machine learning classification modeling
- **Jupyter Notebook**: Data exploration and experimentation

---

## Repository Structure

```text
anku_proj/
│
├── Ashok_Leyland.csv             # Raw quarterly financial dataset
├── company_financials_clean.csv # Processed and cleaned dataset with derived features
├── Untitled3.ipynb              # Notebook for data cleaning, EDA & ML training
├── app.py                       # Streamlit web application
├── report.md                    # Detailed financial analysis and technical report
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Getting Started

### 1. Prerequisites & Installation

Clone or download this repository, then install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard

Launch the interactive web dashboard locally:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

---

## Dashboard Features

- **Latest Quarter Metrics**: View real-time KPI cards for Sales, Net Profit, and OPM %.
- **Financial Trends**: Interactive visualization of Sales vs. Net Profit over quarterly periods.
- **Margin Analysis**: Bar chart highlighting Operating Profit Margin (OPM %) performance.
- **Profit Distribution**: Segmented boxplot analysis based on quarter-over-quarter profit growth.
- **Model Evaluation**: Benchmark table for predictive machine learning models.

---

## Documentation & Report

For a deep dive into the financial statistical analysis, data schema, modeling insights, and business recommendations, refer to [`report.md`](./report.md).
