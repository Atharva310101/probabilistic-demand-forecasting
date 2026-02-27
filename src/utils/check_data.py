import polars as pl
import os

def check_memory():
    # Define paths
    base_path = "data/raw"
    files = {
        "calendar": "calendar.csv",
        "prices": "sell_prices.csv",
        "sales": "sales_train_evaluation.csv"
    }
    
    print(f"{'File':<25} | {'Rows':<10} | {'Columns':<10} | {'Memory (MB)':<10}")
    print("-" * 65)
    
    for name, file_name in files.items():
        path = os.path.join(base_path, file_name)
        if not os.path.exists(path):
            print(f"{name:<25} | MISSING!")
            continue
            
        # Lazy load to check schema without blowing up RAM
        df = pl.scan_csv(path)
        
        # Collect schema and count (efficiently)
        n_rows = df.select(pl.len()).collect().item()
        n_cols = len(df.columns)
        
        # Estimate size (naive estimation for speed)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        
        print(f"{name:<25} | {n_rows:<10} | {n_cols:<10} | {size_mb:,.2f}")

if __name__ == "__main__":
    check_memory()