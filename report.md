# Financial Performance Analysis & ML Predictive Modeling Report
## Project: Ashok Leyland Quarterly Financial Dashboard & Analytics

---

## 1. Executive Summary

This report delivers a comprehensive evaluation of **Ashok Leyland's** quarterly financial performance from **Q4 FY23 (Mar-2023)** to **Q4 FY26 (Mar-2026)**. The project integrates data cleaning, exploratory financial analysis, machine learning classification for profit trend prediction, and an interactive **Streamlit web application** for real-time visualization.

### Key Financial Takeaways
* **Peak Revenue & Profitability:** In March 2026, Ashok Leyland achieved its highest quarterly **Sales of ₹17,246 Cr** and **Net Profit of ₹1,381 Cr** with an **EPS of ₹2.20**.
* **Operational Efficiency:** Operating Profit Margin (OPM %) expanded from **15% in Mar-2023** to a peak of **20% in Mar-2025**, remaining stable at **19%** through FY26.
* **Profit Volatility:** While overall trajectory is positive, quarterly net profits exhibited cyclicality, with dips observed in June quarters (e.g., Jun-2023 ₹584 Cr, Jun-2024 ₹551 Cr, Jun-2025 ₹658 Cr).

```mermaid
flowchart LR
    A[Raw Data: Ashok_Leyland.csv] --> B[Data Cleaning & Feature Engineering]
    B --> C[Clean Data: company_financials_clean.csv]
    C --> D[Exploratory Data Analysis & Visualizations]
    C --> E[Machine Learning Models: Logistic Regression & Decision Tree]
    C --> F[Streamlit Financial Dashboard: app.py]
```

---

## 2. Dataset Overview & Data Engineering

### 2.1 Raw Dataset Schema (`Ashok_Leyland.csv`)
The raw dataset contains 13 quarterly observations capturing key financial metrics:

| Field Name | Description | Unit |
| :--- | :--- | :--- |
| `Period` | Financial quarter end date | `MMM-YYYY` |
| `Sales` | Total revenue from operations | ₹ Crores |
| `Operating_Profit`| Earnings before interest, tax, depreciation & amortization | ₹ Crores |
| `OPM_Percent` | Operating profit margin | Percentage (%) |
| `Other_Income` | Non-operational revenue | ₹ Crores |
| `Interest` | Total finance costs / interest expense | ₹ Crores |
| `Depreciation` | Depreciation and amortization charges | ₹ Crores |
| `Profit_Before_Tax`| Profit prior to tax deduction | ₹ Crores |
| `Net_Profit` | Net income after tax | ₹ Crores |
| `EPS` | Earnings Per Share | ₹ per share |

### 2.2 Preprocessing & Feature Derivation
In `Untitled3.ipynb`, the raw data was processed as follows:
1. **Chronological Sorting:** The string field `Period` was converted to `datetime` objects (`%b-%Y`) for accurate time-series sorting.
2. **Missing Value Treatment:** Applied linear interpolation (`df.interpolate(method='linear')`) to ensure data continuity.
3. **Derived Metrics:**
   * **Sales Growth ($Sales\_Growth$):** Quarter-over-quarter percentage change in sales:
     $$\text{Sales\_Growth}_t = \frac{\text{Sales}_t - \text{Sales}_{t-1}}{\text{Sales}_{t-1}}$$
   * **Net Profit Growth ($Net\_Profit\_Growth$):** Quarter-over-quarter percentage change in net profit:
     $$\text{Net\_Profit\_Growth}_t = \frac{\text{Net\_Profit}_t - \text{Net\_Profit}_{t-1}}{\text{Net\_Profit}_{t-1}}$$
   * **Profit Trend ($Profit\_Trend$):** Categorical target label derived as:
     $$\text{Profit\_Trend}_t = \begin{cases} \text{"Profit Grew"}, & \text{if } \Delta\text{Net\_Profit}_t > 0 \\ \text{"Profit Declined"}, & \text{if } \Delta\text{Net\_Profit}_t \le 0 \end{cases}$$

---

## 3. Financial Performance Analysis

### 3.1 Key Statistical Summary
Below is the descriptive statistical summary computed across the 13 quarterly periods:

| Financial Metric | Mean | Median | Std Dev | Min (Quarter) | Max (Quarter) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sales (₹ Cr)** | 12,606.38 | 11,995.00 | 2,063.46 | 9,691 (Jun-2023) | 17,246 (Mar-2026) |
| **Net Profit (₹ Cr)** | 815.69 | 803.00 | 254.24 | 551 (Jun-2024) | 1,381 (Mar-2026) |
| **OPM %** | 18.00% | 19.00% | 1.53% | 15% (Mar-2023) | 20% (Mar-2025) |
| **Operating Profit (₹ Cr)**| 2,274.62 | 2,173.00 | 506.78 | 1,509 (Jun-2023) | 3,308 (Mar-2026) |
| **Interest Expense (₹ Cr)**| 922.77 | 962.00 | 228.32 | 582 (Mar-2023) | 1,241 (Mar-2026) |

### 3.2 Quarter-by-Quarter Financial Breakdown

| Period | Sales (₹ Cr) | OPM % | Net Profit (₹ Cr) | EPS (₹) | Sales Growth | Net Profit Growth | Profit Trend |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mar-2023** | 13,203 | 15% | 803 | 1.28 | — | — | Baseline |
| **Jun-2023** | 9,691 | 16% | 584 | 0.93 | -26.60% | -27.27% | Profit Declined |
| **Sep-2023** | 11,429 | 16% | 569 | 0.90 | +17.93% | -2.57% | Profit Declined |
| **Dec-2023** | 11,093 | 18% | 609 | 0.95 | -2.94% | +7.03% | Profit Grew |
| **Mar-2024** | 13,542 | 19% | 934 | 1.45 | +22.08% | +53.37% | Profit Grew |
| **Jun-2024** | 10,724 | 17% | 551 | 0.87 | -20.81% | -41.01% | Profit Declined |
| **Sep-2024** | 11,148 | 18% | 767 | 1.20 | +3.95% | +39.20% | Profit Grew |
| **Dec-2024** | 11,995 | 19% | 820 | 1.30 | +7.60% | +6.91% | Profit Grew |
| **Mar-2025** | 14,696 | 20% | 1,246 | 1.92 | +22.52% | +51.95% | Profit Grew |
| **Jun-2025** | 11,709 | 19% | 658 | 1.04 | -20.33% | -47.19% | Profit Declined |
| **Sep-2025** | 12,577 | 19% | 820 | 1.29 | +7.41% | +24.62% | Profit Grew |
| **Dec-2025** | 14,830 | 19% | 862 | 1.38 | +17.91% | +5.12% | Profit Grew |
| **Mar-2026** | 17,246 | 19% | 1,381 | 2.20 | +16.29% | +60.21% | Profit Grew |

### 3.3 Financial Trends & Insights
1. **Seasonality in Automotive Sales:** Sales consistently surge in **Q4 (March quarters)** due to fiscal year-end commercial vehicle fleet buying, hitting peak sales of ₹13,542 Cr (Mar-24), ₹14,696 Cr (Mar-25), and ₹17,246 Cr (Mar-26).
2. **Sequential Q1 Drop:** Q1 (June quarters) historically records lower sales volume and profitability contraction (-26.6% in Jun-23, -20.8% in Jun-24, -20.3% in Jun-25).
3. **Interest Burden Rise:** Interest expense grew steadily from **₹582 Cr in Mar-2023 to ₹1,241 Cr in Mar-2026**, reflecting increased borrowing or higher rate environment.

---

## 4. Machine Learning Predictive Modeling

### 4.1 Problem Definition & Setup
* **Objective:** Predict whether the quarterly profit will grow (`Profit Grew`) or drop (`Profit Declined`) relative to the previous quarter.
* **Features Used:**
  * `Sales_Growth`
  * `OPM_Percent`
  * `Interest`
  * `Other_Income`
* **Target Variable:** `Profit_Trend` (Binary Classification)
* **Dataset Size:** 12 usable rows (after 1 baseline row removed due to `pct_change()`).

### 4.2 Model Performance Comparison

| Model | Accuracy Range | Observations & Behavior |
| :--- | :---: | :--- |
| **Logistic Regression** | **~50% - 75%** | Provides a balanced linear boundary; sensitive to small sample noise. |
| **Decision Tree Classifier** | **~50% - 75%** | Prone to overfitting due to shallow tree splits on tiny datasets. |

> [!WARNING]
> **Data Limitations Warning:**
> With only 12 training/testing samples, standard cross-validation accuracy metrics exhibit high variance. The ML model in this project serves as a conceptual proof-of-concept for trend prediction rather than a production-grade forecasting tool.

---

## 5. Interactive Streamlit Web Application

The project includes an interactive dashboard implementation (`app.py`) built with **Streamlit**, **Pandas**, **Matplotlib**, and **Seaborn**.

### 5.1 App Architecture & Components
* **Page Config:** Wide layout title *"Ashok Leyland Dashboard"*.
* **Data Caching:** `@st.cache_data` on `company_financials_clean.csv` load for optimized performance.
* **KPI Header Cards:** Displays key metrics from the latest available quarter (Mar-2026):
  * **Latest Sales:** ₹17,246
  * **Latest Net Profit:** ₹1,381
  * **Latest OPM %:** 19%
* **Interactive Charts Grid:**
  1. *Sales & Net Profit Trend:* Dual line plot comparing revenue and profit trajectory over time.
  2. *Operating Profit Margin (OPM %):* Seaborn bar plot highlighting margin progression per period.
  3. *Profit Distribution:* Box plot displaying Net Profit distribution segmented by `Profit_Trend` ('Profit Grew' vs 'Profit Declined').
* **ML Benchmark Table:** Displays model comparisons and sample-size caveats.

```
+-----------------------------------------------------------------------------------+
|                        Financial Dashboard: Ashok Leyland                         |
+-----------------------------------------------------------------------------------+
|  [ Latest Sales: ₹17,246 ]  |  [ Net Profit: ₹1,381 ]  |  [ OPM %: 19% ]         |
+-----------------------------------------------------------------------------------+
| [ Trend Line: Sales vs Net Profit ]       | [ Bar Chart: OPM % per Period ]       |
+-----------------------------------------------------------------------------------+
| [ BoxPlot: Net Profit by Profit Trend ]                                          |
+-----------------------------------------------------------------------------------+
| [ Predictive Model Accuracy Table ]                                               |
+-----------------------------------------------------------------------------------+
```

---

## 6. Project Setup & Execution Guide

### 6.1 Requirements & Prerequisites
The project relies on standard Python data science libraries specified in `requirements.txt`:
```text
streamlit
pandas
matplotlib
seaborn
scikit-learn
```

### 6.2 Step-by-Step Execution

#### Step 1: Environment Setup
```bash
# Create virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Step 2: Data Preprocessing & Model Execution
Run `Untitled3.ipynb` in Jupyter Notebook or Google Colab to process `Ashok_Leyland.csv` and output `company_financials_clean.csv`.

#### Step 3: Launch Streamlit Dashboard
```bash
streamlit run app.py
```
Access the application in your browser at `http://localhost:8501`.

---

## 7. Recommendations & Strategic Next Steps

1. **Expand Dataset Scope:** Incorporate multi-year historical data (e.g., 5-10 years of quarterly data) to increase sample size from 12 to 40+ rows for robust ML training.
2. **Feature Enhancement:** Include external macroeconomic indicators such as commercial vehicle sales volume index, diesel prices, and commodity steel cost indices.
3. **Advanced Time Series Models:** Transition from static classification (Logistic Regression/Decision Tree) to sequential forecasting models like **ARIMA**, **Prophet**, or **LSTM** to forecast actual revenue values.

---
