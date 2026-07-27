import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Ashok Leyland Dashboard", layout="wide")

# Title
st.title("Financial Dashboard: Ashok Leyland")

# Load cleaned data
@st.cache_data
def load_data():
    return pd.read_csv("company_financials_clean.csv")

df = load_data()

# KPI Cards
st.subheader("Latest Quarter Performance")
c1, c2, c3 = st.columns(3)
c1.metric("Sales", f"₹{df['Sales'].iloc[-1]:,.0f}")
c2.metric("Net Profit", f"₹{df['Net_Profit'].iloc[-1]:,.0f}")
c3.metric("OPM %", f"{df['OPM_Percent'].iloc[-1]:.0f}%")

st.divider()

# Charts
st.subheader("Financial Trends")
col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(df['Period'], df['Sales'], marker='o', label='Sales')
    ax1.plot(df['Period'], df['Net_Profit'], marker='s', label='Net Profit')
    ax1.set_title('Sales and Net Profit Trend')
    plt.xticks(rotation=45)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df, x='Period', y='OPM_Percent', color='orange', ax=ax2)
    ax2.set_title('Operating Profit Margin (OPM %)')
    plt.xticks(rotation=45)
    st.pyplot(fig2)

st.subheader("Profit Distribution")
fig3, ax3 = plt.subplots(figsize=(8, 4))
sns.boxplot(data=df[df['Profit_Trend'] != 'No Change'], x='Profit_Trend', y='Net_Profit', ax=ax3, palette='Set2')
ax3.set_title('Net Profit Distribution by Profit Trend')
st.pyplot(fig3)

st.divider()

# ML Model Table
st.subheader("Predictive Model Comparison")
st.write("Predicting 'Profit Trend' based on Sales Growth, OPM%, Interest, and Other Income.")

# Hardcoding the table logic from the Colab notebook for the dashboard
model_data = pd.DataFrame({
    'Model': ['Logistic Regression', 'Decision Tree'],
    'Accuracy': ['~50-75%*', '~50-75%*'], 
    'Note': ['*Highly volatile due to extreme small-sample limitation', '*Prone to overfitting on 12 rows of data']
})
st.table(model_data)