import polars as pl
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
from datetime import date
import os

def train_probabilistic_model():
    print("🚀 Starting Advanced ML Pipeline (Quantiles + MLflow)...")
    
    # --- 1. SET UP MLFLOW ---
    # This creates a local tracking database
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Retail_Pulse_Probabilistic")
    
    data_path = "data/processed/training_data.parquet"
    df = pl.scan_parquet(data_path).filter(pl.col("store_id") == "CA_1").collect()
    
    split_date = date(2016, 4, 24)
    train = df.filter(pl.col("date") <= split_date)
    valid = df.filter(pl.col("date") > split_date)
    
    features = [
        "day_of_week", "month_sin", "month_cos", 
        "lag_7", "lag_28", "rolling_mean_7", "rolling_mean_28", 
        "rolling_std_28", "price_discount_ratio", "snap_CA"
    ]
    target = "sales"
    
    X_train, y_train = train.select(features).to_pandas(), train.select(target).to_pandas().iloc[:, 0]
    X_valid, y_valid = valid.select(features).to_pandas(), valid.select(target).to_pandas().iloc[:, 0]
    
    train_data = lgb.Dataset(X_train, label=y_train)
    valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)
    
    # --- 2. TRAIN MULTIPLE QUANTILES ---
    # alpha 0.10 = 10% chance sales will be lower than this (Conservative)
    # alpha 0.50 = Median (Standard forecast)
    # alpha 0.90 = 90% chance sales will be lower than this (Safety Stock)
    quantiles = [0.10, 0.50, 0.90]
    os.makedirs("data/outputs", exist_ok=True)

    with mlflow.start_run(run_name="Quantile_Regression_Suite"):
        print("   ... MLflow Run Started")
        
        # Log our features so we remember what we used
        mlflow.log_param("features", ", ".join(features))
        mlflow.log_param("training_rows", len(X_train))
        
        for alpha in quantiles:
            print(f"\n   ... Training Quantile: {alpha}")
            
            # THE MAGIC: Change objective to 'quantile'
            params = {
                'objective': 'quantile',
                'alpha': alpha,  # The specific percentile we are targeting
                'metric': 'quantile',
                'learning_rate': 0.05,
                'num_leaves': 31,
                'verbose': -1
            }
            
            model = lgb.train(
                params,
                train_data,
                num_boost_round=250,
                valid_sets=[valid_data],
                callbacks=[lgb.early_stopping(stopping_rounds=20)]
            )
            
            # Save the specific model
            model_name = f"lgbm_q{int(alpha*100)}"
            model_path = f"data/outputs/{model_name}.txt"
            model.save_model(model_path)
            
            # Log the final loss for this quantile to MLflow
            best_score = model.best_score['valid_0']['quantile']
            mlflow.log_metric(f"quantile_loss_{int(alpha*100)}", best_score)
            
            print(f"       ✅ Model saved: {model_name}")

    print("\n🎉 MLflow tracking complete. All 3 quantile models trained and saved!")

if __name__ == "__main__":
    train_probabilistic_model()