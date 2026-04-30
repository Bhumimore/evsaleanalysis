import os
import pandas as pd
import streamlit as st
import zipfile

def download_kaggle_dataset(dataset_name, download_path='data/'):
    """
    Download a dataset from Kaggle using the API.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:
        st.error(f"Kaggle package unavailable or failed to import: {e}")
        return False

    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset_name, path=download_path, unzip=True)
        st.success(f"Dataset {dataset_name} downloaded successfully.")
        return True
    except Exception as e:
        st.error(f"Failed to download dataset: {e}")
        return False

def load_data(uploaded_file=None):
    """
    Load data from uploaded CSV or Kaggle download.
    """
    data_path = 'data/'
    if not os.path.exists(data_path):
        os.makedirs(data_path)

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("Loaded data from uploaded file")
            return df
        except Exception as e:
            st.error(f"Failed to load uploaded CSV: {e}")
            return None

    # Try to download from Kaggle only when no upload is provided
    dataset_name = 'nukimayasari/global-ev-sales-2010-2024'  # Example dataset
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if not csv_files:
        if not download_kaggle_dataset(dataset_name, data_path):
            st.warning("Kaggle download failed. Please upload a CSV file.")

    # Find CSV file from Kaggle download
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if csv_files:
        file_path = os.path.join(data_path, csv_files[0])
        try:
            df = pd.read_csv(file_path)
            st.success(f"Loaded data from {file_path}")
            return df
        except Exception as e:
            st.error(f"Failed to load CSV from disk: {e}")
            return None

    st.error("No data available. Please upload a CSV file.")
    return None