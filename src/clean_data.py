import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo

def preprocess_energy_data():
    print("🔌 Step 1: Connecting to UCI Repository and fetching data...")
    try:
        dataset = fetch_ucirepo(id=235)
        X = dataset.data.features
        print("✅ Success: Raw energy dataset loaded.")
    except Exception as e:
        print(f"❌ Connection Error: {e}")
        return None
    
    print("\n🧹 Step 2: Converting text 'object' columns to float numbers...")
    numeric_cols = [
        'Global_active_power', 'Global_reactive_power', 
        'Voltage', 'Global_intensity', 
        'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
    ]
    
    # Coerce errors to convert text string "?" indicators directly into numerical NaN structures
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col].astype(str).str.strip(), errors='coerce')
    
    print("🧩 Step 3: Imputing missing data nodes using column medians...")
    for col in numeric_cols:
        if X[col].isnull().sum() > 0:
            X[col] = X[col].fillna(X[col].median())
            
    print("📅 Step 4: Parsing string timestamps into rich time-series features...")
    X['Datetime'] = pd.to_datetime(X['Date'].astype(str) + ' ' + X['Time'].astype(str), errors='coerce')
    X = X.dropna(subset=['Datetime'])
    
    # Feature engineering temporal attributes for modeling
    X['Year'] = X['Datetime'].dt.year
    X['Month'] = X['Datetime'].dt.month
    X['Day'] = X['Datetime'].dt.day
    X['Hour'] = X['Datetime'].dt.hour
    X['Minute'] = X['Datetime'].dt.minute
    X['DayOfWeek'] = X['Datetime'].dt.dayofweek
    
    # Drop raw unparsed string dimensions
    X = X.drop(columns=['Date', 'Time'])
    
    print("\n🚀 Step 5: Data preprocessing metrics verified successfully!")
    print("==========================================================")
    print(f"📐 Cleaned Matrix Dimensions: {X.shape[0]} rows, {X.shape[1]} columns.")
    print("==========================================================")
    print("\n📋 Cleaned Feature Schema (First 5 Rows):")
    print(X[['Datetime', 'Global_active_power', 'Voltage', 'Hour', 'DayOfWeek']].head())
    print("\n📋 Upgraded Column Data Types:")
    print(X.dtypes.head(6))
    
    return X

if __name__ == "__main__":
    # This explicit line fires off our data pipeline directly when running the file!
    preprocess_energy_data()