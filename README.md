# EV Sales Analytics Dashboard

A comprehensive Python data science project for analyzing Electric Vehicle (EV) sales data from 2010-2024 using Streamlit.

## Features

- Interactive dashboard with modern UI
- Automatic Kaggle dataset download
- Data preprocessing and cleaning
- Exploratory data analysis with various charts
- Machine learning models for sales prediction
- Forecasting future EV sales
- Export functionality
- PDF report generation

## Installation

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Set up Kaggle API (optional for automatic dataset download):
   - Create a Kaggle account
   - Go to Account > API > Create New API Token
   - Place kaggle.json in ~/.kaggle/ or set environment variables

## Usage

Run the Streamlit app:
```
streamlit run app.py
```

## Project Structure

- `app.py`: Main Streamlit application
- `data_loader.py`: Handles data loading from Kaggle or manual upload
- `preprocessing.py`: Data cleaning and preprocessing functions
- `model.py`: Machine learning models and predictions
- `utils.py`: Utility functions for charts, exports, etc.
- `assets/`: Static assets (if any)

## Requirements

- Python 3.8+
- See requirements.txt for dependencies