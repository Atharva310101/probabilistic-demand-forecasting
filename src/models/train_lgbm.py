import polars as pl
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np
from datetime import date
import os

def train_model():
    print("🚀 Initializing LightGBM Training Engine...")
    
    data_path = "data/processed/training_data.parquet"
    
    # --- 1. LOCAL DEV MODE (Subsampling) ---
    # We filter for a single store (CA_1) to prevent RAM crashes on local machines.
    # Resume talking point: "Implemented local sub-sampling to accelerate the dev loop before cloud deployment."
    print("   ... Loading data (Dev Mode: Store CA_1 only)")
    df = (
        pl.scan_parquet(data_path)
        .filter(pl.col("store_id") == "CA_1")
        .collect() # Brings the filtered data into RAM
    )
    
    # --- 2. DEFINE FEATURES & TARGET ---
    target = "sales"
    features = [
        "day_of_week", "month_sin", "month_cos", 
        "lag_7", "lag_28", "rolling_mean_7", "rolling_mean_28", 
        "rolling_std_28", "price_discount_ratio", "snap_CA"
    ]
    
    # --- 3. TIME-BASED SPLIT ---
    # The M5 dataset ends on May 22, 2016. 
    # We will use everything before April 24, 2016 for training, and the last 28 days for validation.
    print("   ... Executing Time-Based Split")
    split_date = date(2016, 4, 24)
    
    train = df.filter(pl.col("date") <= split_date)
    valid = df.filter(pl.col("date") > split_date)
    
    print(f"       Training Rows: {len(train):,}")
    print(f"       Validation Rows: {len(valid):,}")
    
    # Convert Polars to Pandas just for the LightGBM feed (safest interoperability)
    X_train, y_train = train.select(features).to_pandas(), train.select(target).to_pandas().iloc[:, 0]
    X_valid, y_valid = valid.select(features).to_pandas(), valid.select(target).to_pandas().iloc[:, 0]
    
    # --- 4. LIGHTGBM DATASETS ---
    print("   ... Constructing LightGBM Datasets")
    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)
    
    # --- 5. MODEL CONFIGURATION ---
    params = {
        'objective': 'regression',
        'metric': 'rmse',       # Root Mean Squared Error
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'verbose': -1           # Suppresses internal LightGBM warnings
    }
    
    # --- 6. TRAINING LOOP ---
    print("   ... Training Model (Watch the validation score drop!)")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, valid_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20), 
            lgb.log_evaluation(period=50)
        ]
    )
    
    # --- 7. EVALUATION & INSIGHTS ---
    print("\n   ... Evaluating Final Model")
    preds = model.predict(X_valid)
    rmse = np.sqrt(mean_squared_error(y_valid, preds))
    
    print("-" * 50)
    print(f"✅ Training Complete! Final Validation RMSE: {rmse:.4f}")
    print("-" * 50)
    
    # Which features were actually useful?
    print("📊 Top 5 Most Important Features:")
    importance = model.feature_importance()
    for idx in np.argsort(importance)[::-1][:5]:
        print(f"    {features[idx]}: {importance[idx]}")

    # ADD THESE THREE LINES:
    os.makedirs("data/outputs", exist_ok=True)
    model_path = "data/outputs/lgbm_ca1_model.txt"
    model.save_model(model_path)
    print(f"\n💾 Model saved successfully to: {model_path}")
    
if __name__ == "__main__":
    train_model()