import streamlit as st
import pandas as pd
from data_loader import load_data
from preprocessing import clean_data, get_statistics
from model import detect_target_column, prepare_data, train_models, predict_future, save_model, load_model
from utils import plot_sales_by_year, plot_brand_sales, plot_country_sales, plot_correlation_heatmap, export_data, generate_pdf_report, download_chart, detect_year_column, detect_brand_column, detect_country_column
import plotly.graph_objects as go
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

# Page config
st.set_page_config(page_title="EV Sales Analytics Dashboard", page_icon="🚗", layout="wide")

# Sidebar
st.sidebar.title("EV Sales Analytics Dashboard")
page = st.sidebar.radio("Navigation", ["Home", "Data Upload & Preview", "Exploratory Analysis", "Machine Learning", "Forecasting", "Reports"])

# Theme toggle (simple)
if st.sidebar.checkbox("Dark Mode"):
    st.markdown("""
    <style>
    body {background-color: #121212; color: white;}
    </style>
    """, unsafe_allow_html=True)

# Home Page
if page == "Home":
    st.title("🚗 EV Sales Analytics Dashboard")
    st.write("""
    Welcome to the Electric Vehicle Sales Analytics Dashboard.
    This app provides comprehensive analysis of EV sales data from 2010-2024.
    Features include data cleaning, visualization, machine learning predictions, and forecasting.
    """)
    st.image("https://via.placeholder.com/800x400?text=EV+Sales+Dashboard", width=800)

# Data Upload & Preview
elif page == "Data Upload & Preview":
    st.title("📊 Data Upload & Preview")
    uploaded_file = st.file_uploader("Upload CSV file (if Kaggle download fails)", type="csv")
    df = load_data(uploaded_file)
    if df is not None:
        df = clean_data(df)
        get_statistics(df)
        st.success("Dataset loaded successfully.")
        st.write("### Data Preview")
        st.dataframe(df.head())
        # Filters
        st.write("### Filters")
        year_col = detect_year_column(df)
        brand_col = detect_brand_column(df)
        country_col = detect_country_column(df)
        col1, col2, col3 = st.columns(3)
        with col1:
            year_filter = st.multiselect(
                "Select Years",
                options=sorted(df[year_col].dropna().unique()) if year_col and year_col in df.columns else [],
            )
        with col2:
            brand_filter = st.multiselect(
                "Select Brands",
                options=sorted(df[brand_col].dropna().unique()) if brand_col and brand_col in df.columns else [],
            )
        with col3:
            country_filter = st.multiselect(
                "Select Countries",
                options=sorted(df[country_col].dropna().unique()) if country_col and country_col in df.columns else [],
            )
        filtered_df = df
        if year_filter and year_col and year_col in df.columns:
            filtered_df = filtered_df[filtered_df[year_col].isin(year_filter)]
        if brand_filter and brand_col and brand_col in df.columns:
            filtered_df = filtered_df[filtered_df[brand_col].isin(brand_filter)]
        if country_filter and country_col and country_col in df.columns:
            filtered_df = filtered_df[filtered_df[country_col].isin(country_filter)]
        st.write("Filtered Data Shape:", filtered_df.shape)
        st.dataframe(filtered_df)
        if st.button("Export Filtered Data"):
            export_data(filtered_df)
        st.session_state['df'] = df
        st.session_state['filtered_df'] = filtered_df
        st.session_state['year_col'] = year_col
        st.session_state['brand_col'] = brand_col
        st.session_state['country_col'] = country_col

# Exploratory Analysis
elif page == "Exploratory Analysis":
    st.title("🔍 Exploratory Data Analysis")
    if 'df' in st.session_state and st.session_state['df'] is not None:
        df = st.session_state['df']
        st.write("### Data Summary")
        st.write(df.head())
        st.write(df.describe(include='all'))
        # Charts
        fig_year = plot_sales_by_year(df)
        fig_brand = plot_brand_sales(df)
        fig_country = plot_country_sales(df)
        plot_correlation_heatmap(df)
        # Download charts
        if fig_year and st.button("Download Sales by Year Chart"):
            download_chart(fig_year, 'sales_by_year.png')
    else:
        st.error("Please load data first. Go to Data Upload & Preview.")

# Machine Learning
elif page == "Machine Learning":
    st.title("🤖 Machine Learning Models")
    if 'df' in st.session_state:
        df = st.session_state['df']
        target_col = detect_target_column(df)
        if target_col:
            st.write(f"Detected target column: {target_col}")
            try:
                X, y = prepare_data(df, target_col)
                models, scores = train_models(X, y)
                st.session_state['models'] = models
                st.write("### Model Performance")
                for model, score in scores.items():
                    st.write(f"**{model}**: MAE={score['MAE']:.2f}, RMSE={score['RMSE']:.2f}, R2={score['R2']:.2f}")
                # Save model
                model_choice = st.selectbox("Select model to save", list(models.keys()))
                if st.button("Save Model"):
                    save_model(models[model_choice], f"{model_choice.lower().replace(' ', '_')}_model.pkl")
                # Load model
                if st.button("Load Saved Model"):
                    loaded_model = load_model(f"{model_choice.lower().replace(' ', '_')}_model.pkl")
                    if loaded_model:
                        st.write("Model loaded successfully.")
            except Exception as e:
                st.error(f"Model training failed: {e}")
        else:
            st.error("No suitable target column found.")
    else:
        st.error("Please load data first.")

# Forecasting
elif page == "Forecasting":
    st.title("🔮 Sales Forecasting")
    if 'df' in st.session_state and 'models' in st.session_state:
        models = st.session_state.get('models', {})
        df = st.session_state['df']
        years, predictions = predict_future(models, prepare_data(df, detect_target_column(df))[0])
        if years and predictions:
            st.write("### Forecast for Next 5 Years")
            for model, preds in predictions.items():
                st.write(f"**{model}**: {dict(zip(years, preds))}")
            # Plot forecast
            fig = go.Figure()
            for model, preds in predictions.items():
                fig.add_trace(go.Scatter(x=years, y=preds, mode='lines+markers', name=model))
            fig.update_layout(title='EV Sales Forecast', xaxis_title='Year', yaxis_title='Sales')
            st.plotly_chart(fig)
        else:
            st.error("Forecasting not available.")
    else:
        st.error("Please train models first.")

# Reports
elif page == "Reports":
    st.title("📄 Reports")
    if 'df' in st.session_state:
        df = st.session_state['df']
        content = f"Dataset shape: {df.shape}\nStatistics: {df.describe().to_string()}"
        pdf_buffer = generate_pdf_report("EV Sales Report", content, [])
        st.download_button("Download PDF Report", pdf_buffer, "report.pdf", "application/pdf")
    else:
        st.error("Please load data first.")

# Footer
st.sidebar.markdown("---")
st.sidebar.write("Built with Streamlit")