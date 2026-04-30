import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import streamlit as st
import os

def detect_target_column(df):
    """
    Auto-detect the target column (sales-related).
    """
    sales_cols = [col for col in df.columns if 'sale' in col.lower() or 'unit' in col.lower() or 'volume' in col.lower()]
    if sales_cols:
        return sales_cols[0]
    # Assume the last numerical column
    num_cols = df.select_dtypes(include=[np.number]).columns
    return num_cols[-1] if num_cols else None

def prepare_data(df, target_col):
    """
    Prepare data for ML: select numeric features and encode categoricals if needed.
    """
    df_ml = df.copy()
    y = df_ml[target_col]

    # Always include numeric features except target
    numeric_cols = df_ml.select_dtypes(include=[np.number]).columns.tolist()
    features = [col for col in numeric_cols if col != target_col]

    # If no numeric features are available, try encoding categorical predictors
    if len(features) == 0:
        df_features = df_ml.drop(columns=[target_col])
        if df_features.shape[1] == 0:
            raise ValueError("No predictor columns available for model training.")
        X = pd.get_dummies(df_features, drop_first=True)
    else:
        X = df_ml[features]

    if X.shape[0] == 0 or y.shape[0] == 0:
        raise ValueError("Training data is empty after feature extraction.")

    if X.shape[1] == 0:
        raise ValueError("No valid features found for training. Ensure the dataset has predictor columns.")

    return X, y

def train_models(X, y):
    """
    Train Linear Regression and Random Forest.
    """
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Cannot train models because feature matrix is empty.")
    if y.shape[0] == 0:
        raise ValueError("Cannot train models because target vector is empty.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {}
    scores = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    scores['Linear Regression'] = {
        'MAE': mean_absolute_error(y_test, y_pred_lr),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_lr)),
        'R2': r2_score(y_test, y_pred_lr)
    }
    models['Linear Regression'] = lr

    # Random Forest
    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    scores['Random Forest'] = {
        'MAE': mean_absolute_error(y_test, y_pred_rf),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_rf)),
        'R2': r2_score(y_test, y_pred_rf)
    }
    models['Random Forest'] = rf

    return models, scores

def predict_future(models, X, years_ahead=5):
    """
    Predict future sales for next years.
    Assume year is a feature.
    """
    # Simple assumption: increase year by 1 each time
    if 'year' in X.columns:
        last_year = X['year'].max()
        future_years = [last_year + i for i in range(1, years_ahead + 1)]
        # Use mean of other features
        future_X = X.mean().to_dict()
        predictions = {}
        for model_name, model in models.items():
            preds = []
            for year in future_years:
                future_X['year'] = year
                pred = model.predict(pd.DataFrame([future_X]))[0]
                preds.append(pred)
            predictions[model_name] = preds
        return future_years, predictions
    else:
        st.warning("No 'year' column found for forecasting.")
        return None, None

def save_model(model, filename):
    """
    Save model using pickle.
    """
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    st.success(f"Model saved as {filename}")

def load_model(filename):
    """
    Load model from pickle.
    """
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            model = pickle.load(f)
        st.success(f"Model loaded from {filename}")
        return model
    else:
        st.error("Model file not found.")
        return None