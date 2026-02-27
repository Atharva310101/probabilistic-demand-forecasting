import polars as pl
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import numpy as np
from datetime import date
import os

def generate_explanations():
    print("🚀 Starting SHAP Explainability Engine (DS Layer)...")
    
    data_path = "data/processed/training_data.parquet"
    model_path = "data/outputs/lgbm_ca1_model.txt"
    output_dir = "data/outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. LOAD MODEL & DATA ---
    print("   ... Loading pre-trained model and validation data")
    model = lgb.Booster(model_file=model_path)
    
    features = [
        "day_of_week", "month_sin", "month_cos", 
        "lag_7", "lag_28", "rolling_mean_7", "rolling_mean_28", 
        "rolling_std_28", "price_discount_ratio", "snap_CA"
    ]
    
    # We only need a small sample (e.g., 1000 rows) to calculate SHAP values quickly
    df = (
        pl.scan_parquet(data_path)
        .filter(pl.col("store_id") == "CA_1")
        .filter(pl.col("date") > date(2016, 4, 24))
        .head(1000)
        .collect()
    )
    
    X_sample = df.select(features).to_pandas()
    
    # --- 2. CALCULATE SHAP VALUES ---
    print("   ... Calculating Game-Theoretic SHAP values (This takes a few seconds)")
    # SHAP uses the model's tree structure to dismantle the predictions
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # --- 3. GENERATE GLOBAL EXPLANATION PLOT ---
    print("   ... Generating Feature Impact Visualization")
    plt.figure(figsize=(10, 8))
    
    # The summary plot shows the positive/negative impact of every feature
    shap.summary_plot(shap_values, X_sample, show=False)
    
    # Save the plot for your portfolio/GitHub README
    plot_path = f"{output_dir}/shap_summary_plot.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ SHAP Plot saved successfully to: {plot_path}")
    
    # --- 4. EXPLAIN A SINGLE PREDICTION (Local Explanation) ---
    print("\n🔍 EXAMINING A SINGLE BLACK-BOX PREDICTION:")
    print("-" * 50)
    
    # Let's look at the very first item in our sample
    item_idx = 0
    base_value = explainer.expected_value
    if isinstance(base_value, np.ndarray):
        base_value = base_value[0]
        
    actual_prediction = model.predict(X_sample.iloc[[item_idx]])[0]
    
    print(f"Base Output (Average Sales): {base_value:.2f}")
    
    # Print the top 3 forces pushing this specific prediction up or down
    print("\nTop forces driving this specific prediction:")
    item_shap_values = shap_values[item_idx]
    
    # Sort features by their absolute impact
    impact_indices = np.argsort(np.abs(item_shap_values))[::-1]
    
    for idx in impact_indices[:3]:
        feature_name = features[idx]
        feature_value = X_sample.iloc[item_idx, idx]
        shap_impact = item_shap_values[idx]
        
        direction = "⬆️ Pushed UP by" if shap_impact > 0 else "⬇️ Pushed DOWN by"
        print(f"  {direction} {abs(shap_impact):.2f}  | Feature: {feature_name} (Value: {feature_value:.2f})")
        
    print(f"\n🎯 Final Model Prediction:   {actual_prediction:.2f}")
    print("-" * 50)

if __name__ == "__main__":
    generate_explanations()