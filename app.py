# -*- coding: utf-8 -*-
"""
BUS 458: Analytics - Data to Decisions
Final Project: Personal Loan Approval and Lender Matching
Adapted from the course HMEQ Streamlit template.
"""

import streamlit as st
import pickle
import pandas as pd

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval & Lender Matching",
    page_icon="📊",
    layout="wide"
)

# Load our trained model and preprocessing information
with open("my_model.pkl", "rb") as file:
    saved_model = pickle.load(file)

model = saved_model['model']
scaler = saved_model['scaler']
model_columns = saved_model['feature_columns']
numerical_cols = saved_model['numerical_cols']
threshold = saved_model['threshold']

st.title("📊 Personal Loan Approval & Lender Matching")
st.write("An interactive tool for estimating loan approval likelihood and identifying the best lender for each applicant.")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM (3-COLUMN LAYOUT)
# ---------------------------------------------------------
st.subheader("👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("##### 💰 Financial & Loan Information")
    loan = st.number_input("Requested Loan Amount ($)", min_value=5000, max_value=125000, value=40000, step=1000)
    income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=15000, value=5000, step=100)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=300, max_value=3300, value=1500, step=50)
    reason = st.selectbox(
        "Reason for Loan",
        ["cover_an_unexpected_cost", "credit_card_refinancing",
         "debt_conslidation", "home_improvement", "major_purchase", "other"],
        format_func=lambda x: x.replace("debt_conslidation", "debt_consolidation").replace("_", " ").title()
    )

with col2:
    st.markdown("##### 📋 Credit & Employment Information")
    fico = st.slider("FICO Credit Score", min_value=400, max_value=850, value=650, step=1)
    employment = st.radio(
        "Employment Status",
        ["full_time", "part_time", "unemployed"],
        format_func=lambda x: x.replace("_", " ").title()
    )
    sector = st.selectbox(
        "Employment Sector",
        ["communication_services", "consumer_discretionary",
         "consumer_staples", "energy", "financials",
         "health_care", "industrials", "information_technology",
         "materials", "real_estate", "utilities", "Unknown"],
        format_func=lambda x: x.replace("_", " ").title()
    )
    bankruptcy = st.checkbox("Previous Bankruptcy or Foreclosure")

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
# Assemble the live user inputs into a 1-row DataFrame
input_data = pd.DataFrame({
    "Requested_Loan_Amount": [loan],
    "FICO_score": [fico],
    "Monthly_Gross_Income": [income],
    "Monthly_Housing_Payment": [housing],
    "Ever_Bankrupt_or_Foreclose": [int(bankruptcy)],
    "Reason": [reason],
    "Employment_Status": [employment],
    "Employment_Sector": [sector],
    "Lender": ["A"]
})

# One-hot encode categorical variables
input_data_encoded = pd.get_dummies(
    input_data, columns=["Reason", "Employment_Status", "Employment_Sector", "Lender"], dtype=int
)

# Align columns to match the exact schema the model saw during training
for col in model_columns:
    if col not in input_data_encoded.columns:
        input_data_encoded[col] = 0

# Reorder columns to match training order exactly
input_data_encoded = input_data_encoded[model_columns].copy()

# Scale numerical features using the saved scaler
input_data_encoded[numerical_cols] = scaler.transform(
    input_data_encoded[numerical_cols]
)

# ---------------------------------------------------------
# 4. PREDICTION
# ---------------------------------------------------------
st.divider()

# Define lender payouts
payouts = {"A": 250, "B": 350, "C": 150}

# Predict button
if st.button("Analyze Loan Application 📈", type="primary"):

    results = []

    # Evaluate the applicant for each lender
    for lender, payout in payouts.items():
        X_sim = input_data_encoded.copy()

        # Set lender dummy variables
        X_sim["Lender_B"] = 1 if lender == "B" else 0
        X_sim["Lender_C"] = 1 if lender == "C" else 0

        # Predict approval probability and expected payout
        probability = model.predict_proba(X_sim)[0, 1]
        expected_payout = probability * payout

        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Expected Payout": expected_payout
        })

    # Compare lenders by expected payout
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        "Expected Payout", ascending=False
    )

    # Identify the recommended lender
    best_lender = results_df.iloc[0]

    st.subheader("Loan Evaluation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Recommended Lender", best_lender["Lender"])
    col2.metric("Approval Probability", f"{best_lender['Approval Probability']:.2%}")
    col3.metric("Expected Payout", f"${best_lender['Expected Payout']:.2f}")

    # Display predicted approval outcome using selected threshold
    if best_lender["Approval Probability"] >= threshold:
        st.success("Predicted Outcome: Approved")
    else:
        st.warning("Predicted Outcome: Denied")

    # Display lender comparison
    st.subheader("Lender Comparison")
    st.bar_chart(
        results_df,
        x="Lender",
        y="Expected Payout",
        color="#087F71"
    )

    st.dataframe(
        results_df.style.format({
            "Approval Probability": "{:.2%}",
            "Expected Payout": "${:.2f}"
        }),
        hide_index=True
    )

    st.caption("Predictions and expected payouts are estimates, not guarantees of loan approval or revenue.")