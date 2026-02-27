import polars as pl
import lightgbm as lgb
import numpy as np
from datetime import date

def run_financial_simulation():
    print("🚀 Starting Financial Backtest (Loading Saved Model)...")
    
    data_path = "data/processed/training_data.parquet"
    model_path = "data/outputs/lgbm_ca1_model.txt"
    
    # --- 1. LOAD DATA ---
    df = pl.scan_parquet(data_path).filter(pl.col("store_id") == "CA_1").collect()
    
    split_date = date(2016, 4, 24)
    valid = df.filter(pl.col("date") > split_date) # The last 28 days
    
    features = [
        "day_of_week", "month_sin", "month_cos", 
        "lag_7", "lag_28", "rolling_mean_7", "rolling_mean_28", 
        "rolling_std_28", "price_discount_ratio", "snap_CA"
    ]
    target = "sales"
    
    X_valid = valid.select(features).to_pandas()
    y_valid = valid.select(target).to_pandas().iloc[:, 0]
    
    # --- 2. LOAD THE ACTUAL MODEL ---
    print(f"   ... Loading pre-trained model from {model_path}")
    model = lgb.Booster(model_file=model_path)
    
    # --- 3. THE BUSINESS SIMULATION ---
    print("\n📊 RUNNING FINANCIAL SIMULATION (28 Days)")
    
    actuals = y_valid.values
    
    # AI Predictions using the loaded model
    ai_preds = np.round(model.predict(X_valid)).clip(min=0)
    
    # Naive Baseline (The "Old Way" - just order the 28-day average)
    naive_preds = np.round(valid.select("rolling_mean_28").to_pandas().iloc[:, 0].values).clip(min=0)
    
    # --- 4. CALCULATE COSTS ---
    COST_OVERSTOCK = 1.0  # $1 wasted per extra unit
    COST_STOCKOUT = 5.0   # $5 lost profit per missed sale
    
    def calculate_cost(predictions, actuals):
        errors = predictions - actuals
        overstock_units = errors[errors > 0].sum()
        stockout_units = np.abs(errors[errors < 0]).sum()
        
        total_cost = (overstock_units * COST_OVERSTOCK) + (stockout_units * COST_STOCKOUT)
        return total_cost

    naive_cost = calculate_cost(naive_preds, actuals)
    ai_cost = calculate_cost(ai_preds, actuals)
    
    # --- 5. THE RESULTS ---
    savings = naive_cost - ai_cost
    roi_percent = (savings / naive_cost) * 100
    
    print("\n" + "="*50)
    print("🏆 FINANCIAL BACKTEST RESULTS (Store CA_1 - 28 Days)")
    print("="*50)
    print(f"Old System Total Penalty Cost:  ${naive_cost:,.2f}")
    print(f"AI System Total Penalty Cost:   ${ai_cost:,.2f}")
    print("-" * 50)
    print(f"💰 TOTAL DOLLARS SAVED:         ${savings:,.2f}")
    print(f"📈 REDUCTION IN WASTE/LOSS:     {roi_percent:.1f}%")
    print("="*50)

if __name__ == "__main__":
    run_financial_simulation()