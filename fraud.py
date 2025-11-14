import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Function to load data
@st.cache
def load_data(file):
    try:
        # Load the CSV file into a DataFrame
        data = pd.read_csv(file)
        data = data.sample(n=1000, random_state=42)  # Optionally sample data
        return data
    except Exception as e:
        st.error(f"Error loading the file: {e}")
        return None

# Streamlit UI
st.title("Fraud Detection Data Visualization")

# File upload widget
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

# If file is uploaded, process the file
if uploaded_file is not None:
    # Load data
    df = load_data(uploaded_file)
    
    if df is not None:
        # Display first few rows of the dataframe for inspection
        st.write("Data Loaded", df.head())
    
        # Visualizations

        # Button for Missing Data Visualization
        if st.button('Visualize Missing Data'):
            st.subheader("Missing Data Visualization")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.heatmap(df.isnull(), cbar=True, cmap="Blues_r", ax=ax)
            st.pyplot(fig)

        # Button for Univariate Analysis: Transaction Type
        if st.button('Visualize Transaction Type'):
            st.subheader("Transaction Type Distribution")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.countplot(x="type", data=df, ax=ax)
            st.pyplot(fig)

        # Button for Fraudulent Transactions Pie Chart
        if st.button('Visualize Fraudulent Transactions'):
            st.subheader("Fraudulent Transactions")
            
            # Check if the 'isFraud' column exists
            if 'isFraud' in df.columns:
                # If it exists, apply the label transformation
                df['fraud_transaction_label'] = df['isFraud'].apply(
                    lambda x: 'Fraudulent' if x == 1 else 'Not Fraudulent')
                fig, ax = plt.subplots(figsize=(8, 8))
                df['fraud_transaction_label'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
                st.pyplot(fig)
            else:
                # If the column doesn't exist, show a warning message
                st.warning("The 'isFraud' column does not exist in the dataset.")

        # Button to visualize only fraudulent transactions
        if st.button('Show Fraudulent Transactions'):
            st.subheader("Fraudulent Transactions Only")
            
            # Filter the dataset to only include fraudulent transactions (isFraud == 1)
            fraudulent_df = df[df['isFraud'] == 1]
            
            # Display fraudulent transactions
            if len(fraudulent_df) > 0:
                st.write(fraudulent_df)
            else:
                st.write("No fraudulent transactions found.")

        # Button for Bivariate Analysis: Transaction Type vs Amount
        if st.button('Visualize Transaction Type vs Amount'):
            st.subheader("Transaction Type vs Amount")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x='type', y='amount', data=df, ax=ax)
            st.pyplot(fig)

    else:
        st.error("There was an error loading the data. Please upload a valid CSV file.")
else:
    st.info("Please upload a CSV file to begin.")
