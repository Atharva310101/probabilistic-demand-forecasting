import streamlit as st
import duckdb
import plotly.graph_objects as go
import pandas as pd
import lightgbm as lgb
import numpy as np

st.set_page_config(page_title="Retail Pulse BI", layout="wide")
st.title("📊 Retail Pulse: Probabilistic BI Dashboard")
st.markdown("Macro-level store intelligence and risk-aware predictive analytics.")

DATA_PATH = "data/processed/training_data.parquet"

# Load Models for on-the-fly inference
@st.cache_resource
def load_models():
    return {
        "p10": lgb.Booster(model_file="data/outputs/lgbm_q10.txt"),
        "p50": lgb.Booster(model_file="data/outputs/lgbm_q50.txt"),
        "p90": lgb.Booster(model_file="data/outputs/lgbm_q90.txt")
    }

models = load_models()

@st.cache_data
def get_store_macro_metrics():
    query = f"""
        SELECT cat_id, day_of_week, snap_CA, SUM(sales) as total_sales, AVG(sales) as avg_sales
        FROM '{DATA_PATH}' WHERE store_id = 'CA_1' GROUP BY cat_id, day_of_week, snap_CA
    """
    return duckdb.sql(query).df()

@st.cache_data
def load_items():
    query = f"SELECT DISTINCT item_id FROM '{DATA_PATH}' WHERE store_id = 'CA_1' LIMIT 100"
    return duckdb.sql(query).df()['item_id'].tolist()

@st.cache_data
def load_item_data(item_id):
    query = f"""
        SELECT * FROM '{DATA_PATH}' WHERE store_id = 'CA_1' AND item_id = '{item_id}' ORDER BY date
    """
    return duckdb.sql(query).df()

macro_df = get_store_macro_metrics()
tab1, tab2 = st.tabs(["🏢 Store Overview (Macro)", "🎯 Risk & Uncertainty (Micro)"])

# --- TAB 1: MACRO OVERVIEW (Unchanged) ---
with tab1:
    import plotly.express as px
    st.subheader("Store CA_1: Aggregate Performance")
    colA, colB, colC = st.columns(3)
    
    cat_sales = macro_df.groupby('cat_id')['total_sales'].sum().reset_index()
    fig_pie = px.pie(cat_sales, values='total_sales', names='cat_id', hole=0.4, title="Revenue by Category")
    colA.plotly_chart(fig_pie, width="stretch")
    
    dow_sales = macro_df.groupby('day_of_week')['avg_sales'].mean().reset_index()
    fig_bar = px.bar(dow_sales, x='day_of_week', y='avg_sales', title="Daily Seasonality", color='avg_sales')
    colB.plotly_chart(fig_bar, width="stretch")

    snap_sales = macro_df.groupby('snap_CA')['avg_sales'].mean().reset_index()
    fig_snap = px.bar(snap_sales, x='snap_CA', y='avg_sales', title="SNAP Impact")
    colC.plotly_chart(fig_snap, width="stretch")

# --- TAB 2: PROBABILISTIC FORECASTING (The Big Upgrade) ---
with tab2:
    st.sidebar.header("Filter Controls")
    items = load_items()
    selected_item = st.sidebar.selectbox("Select SKU / Item:", items)

    with st.spinner(f"Running probabilistic inference for {selected_item}..."):
        df = load_item_data(selected_item)
        
        # Isolate the last 28 days to show the forecast simulation clearly
        df_sim = df.tail(28).copy()
        
        features = ["day_of_week", "month_sin", "month_cos", "lag_7", "lag_28", 
                    "rolling_mean_7", "rolling_mean_28", "rolling_std_28", 
                    "price_discount_ratio", "snap_CA"]
        X_sim = df_sim[features]
        
        # Generate the Cone of Uncertainty
        df_sim['p10'] = np.maximum(0, models['p10'].predict(X_sim))
        df_sim['p50'] = np.maximum(0, models['p50'].predict(X_sim))
        df_sim['p90'] = np.maximum(0, models['p90'].predict(X_sim))

    st.subheader(f"Risk-Aware Simulation (Last 28 Days): {selected_item}")

    # Plotly Graph Objects to draw the shaded confidence interval
    fig = go.Figure()

    # Actual Sales
    fig.add_trace(go.Scatter(x=df_sim['date'], y=df_sim['sales'], mode='lines+markers', name='Actual Sales', line=dict(color='blue', width=2)))
    
    # Expected Forecast (P50)
    fig.add_trace(go.Scatter(x=df_sim['date'], y=df_sim['p50'], mode='lines', name='Expected Forecast (P50)', line=dict(color='orange', dash='dash')))

    # Safety Stock Band (P90) and Conservative Band (P10)
    fig.add_trace(go.Scatter(x=df_sim['date'], y=df_sim['p90'], mode='lines', line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=df_sim['date'], y=df_sim['p10'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(255, 165, 0, 0.2)', name='90% Confidence Interval (Risk Cone)'))

    fig.update_layout(title="Demand Forecast with Safety Stock Boundaries", xaxis_title="Date", yaxis_title="Units Sold")
    st.plotly_chart(fig, width="stretch")