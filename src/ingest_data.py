import pandas as pd
from ucimlrepo import fetch_ucirepo

def run_data_ingestion():
    print("🔌 Step 1: Connecting to UCI Machine Learning Repository...")
    
    # Fetch the Individual Household Electric Power Consumption dataset (ID: 235)
    try:
        household_energy_data = fetch_ucirepo(id=235)
        print("✅ Success: Dataset metadata retrieved successfully!")
    except Exception as e:
        print(f"❌ Error fetching dataset: {e}")
        return

    print("\n📊 Step 2: Unwrapping features and targets into dataframes...")
    # Extract structural variables as pandas dataframes
    X = household_energy_data.data.features
    y = household_energy_data.data.targets

    # Print out structural dimensions to verify the volume of rows
    print(f"📐 Features Matrix Dimensions: {X.shape[0]} rows, {X.shape[1]} columns.")
    
    print("\n🔍 Step 3: Running structural diagnostic snapshot...")
    print("--- FIRST 5 ROWS OF METADATA METRICS ---")
    print(X.head())
    
    print("\n📋 Column Data Types:")
    print(X.dtypes)

if __name__ == "__main__":
    run_data_ingestion()