import polars as pl
import numpy as np
import os

def create_advanced_features():
    print("🚀 Starting Advanced Feature Engineering (DS Layer)...")
    
    input_path = "data/processed/sales_long.parquet"
    output_path = "data/processed/training_data.parquet"
    
    print("   ... Loading Clean Data")
    q = pl.scan_parquet(input_path)
    
    # Sort chronologically per item/store (CRITICAL)
    q = q.sort(["store_id", "item_id", "date"])

    print("   ... Engineering Advanced Features (Math & Physics)")
    
    # Base Time Features
    q = q.with_columns([
        pl.col("date").dt.weekday().alias("day_of_week"),
        pl.col("date").dt.month().alias("month"),
    ])

    q_features = q.with_columns([
        # ---------------------------------------------------------
        # 1. CYCLICAL TIME ENCODING (Sine/Cosine)
        # Maps the 12 months onto a circle (2 * pi / 12)
        # ---------------------------------------------------------
        (pl.col("month") * (2 * np.pi / 12)).sin().alias("month_sin"),
        (pl.col("month") * (2 * np.pi / 12)).cos().alias("month_cos"),
        
        # ---------------------------------------------------------
        # 2. THE MVP FEATURES (Memory & Momentum)
        # ---------------------------------------------------------
        pl.col("sales").shift(7).over(["store_id", "item_id"]).alias("lag_7"),
        pl.col("sales").shift(28).over(["store_id", "item_id"]).alias("lag_28"),
        
        pl.col("sales").shift(1).rolling_mean(window_size=7).over(["store_id", "item_id"]).alias("rolling_mean_7"),
        pl.col("sales").shift(1).rolling_mean(window_size=28).over(["store_id", "item_id"]).alias("rolling_mean_28"),

        # ---------------------------------------------------------
        # 3. VOLATILITY / RISK (Standard Deviation)
        # How erratic are the sales over the last month?
        # ---------------------------------------------------------
        pl.col("sales").shift(1).rolling_std(window_size=28).over(["store_id", "item_id"]).alias("rolling_std_28"),

        # ---------------------------------------------------------
        # 4. PRICE ELASTICITY (Discounts)
        # Current Price divided by the Max Price of the last 6 months (180 days)
        # If result is < 1.0, the item is on sale!
        # ---------------------------------------------------------
        pl.col("sell_price").shift(1).rolling_max(window_size=180).over(["store_id", "item_id"]).alias("max_price_180"),
    ])

    # Calculate the actual Price Discount Ratio
    q_features = q_features.with_columns([
        (pl.col("sell_price") / pl.col("max_price_180")).alias("price_discount_ratio")
    ])

    # Drop the rows that don't have enough history (the first 28 days)
    print("   ... Dropping Initial NaNs (Burn-in period)")
    q_final = q_features.drop_nulls(subset=["lag_28", "rolling_mean_28", "rolling_std_28"])

    # ADD THIS LINE RIGHT HERE:
    print("   ... Filtering out impossible price anomalies")
    q_final = q_final.filter(pl.col("price_discount_ratio") <= 5.0) # Arbitrary threshold to catch data errors

    print(f"   ... Streaming Features to {output_path}")
    q_final.sink_parquet(output_path)
    
    print("✅ Advanced Feature Engineering Complete! Your DS Layer is ready.")

if __name__ == "__main__":
    create_advanced_features()