import polars as pl
import sys

def validate_pipeline():
    print("🛡️ Starting Automated Data Validation (Great Expectations style)...")
    data_path = "data/processed/training_data.parquet"
    
    try:
        df = pl.scan_parquet(data_path).collect()
    except Exception as e:
        print(f"❌ CRITICAL: Could not read Parquet file. {e}")
        sys.exit(1)

    # Define our Data Contracts (Business Rules)
    tests_passed = True

    # Rule 1: Sales cannot be negative
    negative_sales = df.filter(pl.col("sales") < 0).height
    if negative_sales > 0:
        print(f"❌ FAIL: Found {negative_sales} rows with negative sales.")
        tests_passed = False
    else:
        print("✅ PASS: No negative sales detected.")

    # Rule 2: No missing Target values
    null_sales = df.filter(pl.col("sales").is_null()).height
    if null_sales > 0:
        print(f"❌ FAIL: Found {null_sales} rows with NULL sales.")
        tests_passed = False
    else:
        print("✅ PASS: No missing targets.")

    # Rule 3: Price Discount Ratio makes logical sense (0 to ~2.0)
    # If it's 100, someone entered a price wrong
    weird_prices = df.filter(pl.col("price_discount_ratio") > 5.0).height
    if weird_prices > 0:
        print(f"❌ FAIL: Found {weird_prices} rows with impossible price ratios.")
        tests_passed = False
    else:
        print("✅ PASS: Price logic is sound.")

    if not tests_passed:
        print("\n🚨 VALIDATION FAILED. Halting pipeline to protect model.")
        sys.exit(1)
    
    print("\n✅ ALL DATA CONTRACTS PASSED. Safe to proceed to model training.")

if __name__ == "__main__":
    validate_pipeline()