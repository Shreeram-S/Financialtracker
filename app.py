import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from joblib import load
import os
from sqlalchemy import create_engine

# ---------------- Database Setup ----------------
DB_PATH = "sqlite:///data.db"
engine = create_engine(DB_PATH)

# Initialize or load existing table
def load_transactions():
    try:
        df = pd.read_sql("transactions", con=engine)
    except:
        df = pd.DataFrame(columns=["date", "type", "category", "amount", "note"])
    return df

def save_transaction(date, type_, category, amount, note):
    df = load_transactions()
    new_row = pd.DataFrame({
        "date": [date],
        "type": [type_],
        "category": [category],
        "amount": [amount],
        "note": [note]
    })
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_sql("transactions", con=engine, if_exists="replace", index=False)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="💰 Financial Tracker", layout="wide")

st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Transactions", "Dashboard", "Predict Future Income"])

# ---------------- Home ----------------
if page == "Home":
    st.title("💰 Financial Tracker System")
    st.write("Manage your income and expenses, visualize insights, and predict future income!")

# ---------------- Transactions ----------------
elif page == "Transactions":
    st.header("📒 Add New Transaction")
    with st.form("tx_form"):
        col1, col2, col3 = st.columns(3)
        date = col1.date_input("Date", datetime.today())
        type_ = col2.selectbox("Type", ["Income", "Expense"])
        category = col3.text_input("Category")
        amount = st.number_input("Amount", min_value=0.0, step=0.1)
        note = st.text_input("Note (optional)")
        submitted = st.form_submit_button("Add Transaction")
        if submitted:
            save_transaction(date, type_, category, amount, note)
            st.success("✅ Transaction added!")

    st.divider()
    st.subheader("📋 Transaction History")
    tx = load_transactions()
    if tx.empty:
        st.info("No transactions yet.")
    else:
        st.dataframe(tx)

        # Export buttons
        if st.button("⬇️ Export All Transactions"):
            file_path = Path("transactions_export.xlsx")
            tx.to_excel(file_path, index=False)
            st.download_button("Download Excel", file_path.read_bytes(), "Financial_Transactions.xlsx")

# ---------------- Dashboard ----------------
elif page == "Dashboard":
    st.header("📈 Financial Dashboard")
    df = load_transactions()
    if df.empty:
        st.warning("⚠️ No transactions to show.")
    else:
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.to_period("M")
        df["type"] = df["type"].str.lower()

        monthly = df.groupby(["month", "type"])["amount"].sum().unstack(fill_value=0).reset_index()
        st.line_chart(monthly.set_index("month"))

        total_income = df[df["type"] == "income"]["amount"].sum()
        total_expense = df[df["type"] == "expense"]["amount"].sum()
        st.metric("💵 Total Income", f"{total_income:,.2f}")
        st.metric("💸 Total Expenses", f"{total_expense:,.2f}")

# ---------------- Prediction ----------------
elif page == "Predict Future Income":
    st.header("🤖 Predict Future Income (using ML model)")
    uploaded_file = st.file_uploader("Upload Excel or CSV file for prediction", type=["xlsx", "csv"])

    if uploaded_file:
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.subheader("📊 Uploaded Data Preview")
            st.dataframe(df.head())

            model = load("model.joblib")

            # Prepare Data
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df["Income"] = pd.to_numeric(df["Income"], errors="coerce").fillna(0)
            df["Expenses"] = pd.to_numeric(df["Expenses"], errors="coerce").fillna(0)
            df["Product_Name"] = df.get("Product_Name", "General").fillna("General").astype(str)
            df = df[df["Income"] > 0].sort_values("Date")

            df["Product_Code"] = df["Product_Name"].astype("category").cat.codes
            df["Month"] = df["Date"].dt.month
            df["Year"] = df["Date"].dt.year
            df["Quarter"] = df["Date"].dt.quarter
            df["Prev_Income"] = df["Income"].shift(1).fillna(df["Income"].mean())
            df["Rolling_Avg_Income"] = df["Income"].rolling(window=3, min_periods=1).mean()
            df["Profit"] = df["Income"] - df["Expenses"]
            df["Profit_Ratio"] = (df["Profit"] / (df["Expenses"] + 1)).clip(-10, 10)

            # Predict next 3 months
            last_year = df["Year"].max()
            last_month = df["Month"].max()
            future_months = []
            for i in range(1, 4):
                month = (last_month + i - 1) % 12 + 1
                year = last_year + ((last_month + i - 1) // 12)
                future_months.append({"Year": year, "Month": month})

            future_df = pd.DataFrame(future_months)
            future_df["Quarter"] = ((future_df["Month"] - 1)//3 + 1)
            future_df["Product_Code"] = df["Product_Code"].mode()[0]
            future_df["Expenses"] = df["Expenses"].mean()
            future_df["Prev_Income"] = df["Income"].iloc[-1]
            future_df["Rolling_Avg_Income"] = df["Income"].tail(3).mean()
            future_df["Profit"] = future_df["Prev_Income"] - future_df["Expenses"]
            future_df["Profit_Ratio"] = (future_df["Profit"] / (future_df["Expenses"] + 1)).clip(-10, 10)

            X_cols = [
                "Product_Code", "Month", "Year", "Quarter", "Expenses",
                "Prev_Income", "Rolling_Avg_Income", "Profit", "Profit_Ratio"
            ]
            preds = model.predict(future_df[X_cols])
            future_df["Predicted_Income"] = preds.round(2)

            st.success("✅ Prediction Completed!")
            st.dataframe(future_df[["Year", "Month", "Predicted_Income"]])

        except Exception as e:
            st.error(f"❌ Error: {e}")
