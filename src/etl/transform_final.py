import polars as pl
import os

def process_data():
    print("🚀 Starting Adaptive ETL Pipeline...")
    
    # Paths
    raw_dir = "data/raw"
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    sales_path = f"{raw_dir}/sales_train_evaluation.csv"
    calendar_path = f"{raw_dir}/calendar.csv"

    # --- STEP 1: DYNAMIC SCHEMA DETECTION ---
    print("   ... Inspecting Sales Schema")
    columns = pl.read_csv(sales_path, n_rows=0).columns
    
    # Identify value columns (d_1, d_2...) vs index columns
    value_vars = [c for c in columns if c.startswith("d_")]
    index_vars = [c for c in columns if not c.startswith("d_")]
    
    print(f"       Identified {len(index_vars)} index columns.")

    # --- STEP 2: LOAD & UNPIVOT SALES ---
    print("   ... Loading & Unpivoting Sales (Lazy)")
    q_sales = (
        pl.scan_csv(sales_path)
        .unpivot(
            index=index_vars,
            on=value_vars,
            variable_name="d",
            value_name="sales"
        )
    )

    # --- STEP 3: LOAD & FIX CALENDAR ---
    print("   ... Loading Calendar")
    
    # We inspect calendar to see if 'd' exists
    cal_cols = pl.read_csv(calendar_path, n_rows=0).columns
    
    q_cal = pl.scan_csv(calendar_path)

    # FIX: If 'd' is missing, we generate it based on Row Number
    if "d" not in cal_cols:
        print("       ⚠️ Column 'd' missing in calendar. Generating it...")
        q_cal = (
            q_cal
            .sort("date")  # Ensure strict date ordering
            .with_row_index("idx", offset=1) # Create 1, 2, 3...
            .with_columns(
                pl.format("d_{}", pl.col("idx")).alias("d") # Create d_1, d_2...
            )
            .drop("idx")
        )

    # Select only what we need
    q_cal = q_cal.select(
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("d"),
        pl.col("wm_yr_wk"),
        pl.col("event_name_1").fill_null("NoEvent"),
        pl.col("snap_CA"),
        pl.col("snap_TX"),
        pl.col("snap_WI")
    )

    # --- STEP 4: LOAD PRICES ---
    print("   ... Loading Prices")
    q_prices = pl.scan_csv(f"{raw_dir}/sell_prices.csv")

    # --- STEP 5: JOIN EVERYTHING ---
    print("   ... Linking Dataframes")
    q_final = (
        q_sales
        .join(q_cal, on="d", how="left")
        .join(q_prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    )

    # --- STEP 6: STREAM TO PARQUET ---
    output_path = f"{processed_dir}/sales_long.parquet"
    print(f"   ... Streaming to {output_path}")
    
    q_final.filter(
        pl.col("sales").is_not_null()
    ).sink_parquet(output_path)

    print(f"✅ ETL Complete! Data saved to: {output_path}")

if __name__ == "__main__":
    process_data()