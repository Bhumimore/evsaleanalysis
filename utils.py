import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF
import io
import base64

def find_column(df, patterns, default=None):
    lower_map = {col.lower(): col for col in df.columns}
    for pattern in patterns:
        for lower_name, original_name in lower_map.items():
            if pattern in lower_name:
                return original_name
    return default

def detect_year_column(df):
    return find_column(df, ['year', 'date', 'period', 'year_'])

def detect_sales_column(df):
    return find_column(df, ['sales', 'sale', 'units', 'volume', 'revenue', 'amount', 'total'])

def detect_brand_column(df):
    return find_column(df, ['brand', 'maker', 'manufacturer', 'model', 'make'])

def detect_country_column(df):
    return find_column(df, ['country', 'region', 'state', 'market'])

def detect_type_column(df):
    return find_column(df, ['type', 'vehicle_type', 'segment', 'category'])

def plot_sales_by_year(df, year_col=None, sales_col=None):
    """
    Plot EV sales by year.
    """
    year_col = year_col or detect_year_column(df)
    sales_col = sales_col or detect_sales_column(df)
    if year_col and sales_col and year_col in df.columns and sales_col in df.columns:
        aggregation = df.groupby(year_col)[sales_col].sum().reset_index()
        fig = px.line(aggregation, x=year_col, y=sales_col, title='EV Sales by Year')
        st.plotly_chart(fig, use_container_width=True)
        return fig
    st.warning('Sales by year chart skipped: year or sales column not found.')
    return None

def plot_brand_sales(df, brand_col=None, sales_col=None):
    """
    Bar chart for brand-wise sales.
    """
    brand_col = brand_col or detect_brand_column(df)
    sales_col = sales_col or detect_sales_column(df)
    if brand_col and sales_col and brand_col in df.columns and sales_col in df.columns:
        brand_sales = df.groupby(brand_col)[sales_col].sum().reset_index()
        fig = px.bar(brand_sales, x=brand_col, y=sales_col, title='Brand-wise Sales')
        st.plotly_chart(fig, use_container_width=True)
        return fig
    st.warning('Brand-wise sales chart skipped: brand or sales column not found.')
    return None

def plot_country_sales(df, country_col=None, sales_col=None):
    """
    Pie chart for country-wise sales.
    """
    country_col = country_col or detect_country_column(df)
    sales_col = sales_col or detect_sales_column(df)
    if country_col and sales_col and country_col in df.columns and sales_col in df.columns:
        country_sales = df.groupby(country_col)[sales_col].sum().reset_index()
        fig = px.pie(country_sales, values=sales_col, names=country_col, title='Market Share by Country')
        st.plotly_chart(fig, use_container_width=True)
        return fig
    st.warning('Country market share chart skipped: country or sales column not found.')
    return None

def plot_correlation_heatmap(df):
    """
    Correlation heatmap.
    """
    num_cols = df.select_dtypes(include='number').columns
    if len(num_cols) > 1:
        corr = df[num_cols].corr()
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, ax=ax)
        st.pyplot(fig)
        return fig
    return None

def export_data(df, filename='filtered_data.csv'):
    """
    Export filtered data to CSV.
    """
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download CSV</a>'
    st.markdown(href, unsafe_allow_html=True)

def generate_pdf_report(title, content, charts):
    """
    Generate PDF report with summary and charts.
    """
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=title, ln=True, align='C')
    pdf.multi_cell(0, 10, txt=content)

    # Add charts if possible, but for simplicity, just text
    # In real, save charts as images and add

    buffer = io.BytesIO()
    pdf.output(buffer)
    buffer.seek(0)
    return buffer

def download_chart(fig, filename='chart.png'):
    """
    Download chart as PNG.
    """
    if fig:
        img_bytes = fig.to_image(format='png')
        b64 = base64.b64encode(img_bytes).decode()
        href = f'<a href="data:image/png;base64,{b64}" download="{filename}">Download Chart</a>'
        st.markdown(href, unsafe_allow_html=True)