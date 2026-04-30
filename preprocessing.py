import pandas as pd
import numpy as np
import streamlit as st

def clean_data(df):
    """
    Clean the dataset: handle missing values, duplicates, data types.
    """
    st.write("### Data Cleaning")

    # Show initial info
    st.write("Initial dataset shape:", df.shape)
    st.write("Columns:", list(df.columns))
    st.write("Data types:")
    st.write(df.dtypes)

    # Handle duplicates
    initial_shape = df.shape
    df = df.drop_duplicates()
    st.write(f"Removed {initial_shape[0] - df.shape[0]} duplicate rows.")

    # Handle missing values
    missing = df.isnull().sum()
    st.write("Missing values per column:")
    st.write(missing[missing > 0])

    # Fill missing numerical values with median
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    # Fill missing categorical with mode
    for col in df.select_dtypes(include=['object']).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)

    # Convert date columns if any
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'year' in col.lower()]
    for col in date_cols:
        try:
            df[col] = pd.to_datetime(df[col], errors='coerce')
        except:
            pass

    # Convert numerical columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='ignore')
            except:
                pass

    st.write("Cleaned dataset shape:", df.shape)
    return df

def get_statistics(df):
    """
    Get basic statistics of the dataset.
    """
    st.write("### Dataset Statistics")
    st.write(df.describe(include='all'))

    # Correlation if numerical
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 1:
        st.write("### Correlation Matrix")
        corr = df[num_cols].corr()
        st.write(corr)