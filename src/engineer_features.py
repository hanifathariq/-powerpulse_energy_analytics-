import pandas as pd
import numpy as np
from clean_data import preprocess_energy_data

def build_advanced_features():
    # 1. Pull the cleaned base dataset from our previous script
    df = preprocess_energy_data()
    if df is None:
        print("❌ Preprocessing failed. Aborting feature engineering.")
        return
    
    print("\n⚡ Step 6: Engineering time-lagged and rolling energy features...")
    
    # Sort chronologically to make sure our rolling windows are accurate
    df = df.sort_values(by='Datetime').reset_index(drop=True)
    
    # Feature 1: Identify Peak Consumption Hours (e.g., Evening surge from 17:00 to 22:00)
    df['IsPeakHour'] = df['Hour'].apply(lambda x: 1 if 17 <= x <= 22 else 0)
    
    # Feature 2: Is Weekend flag (DayOfWeek is 5 for Saturday, 6 for Sunday)
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    print("🔄 Step 7: Generating hourly rolling averages to capture consumption momentum...")
    # Because our data is minute-by-minute, a 60-row window equals a 1-hour rolling average
    # We use a smaller subset or downsample to keep training extremely fast on your local machine
    print("📊 Downsampling dataset to hourly entries to ensure fast training speeds...")
    
    # Grouping by hour drastically optimizes memory management
    hourly_df = df.groupby(['Year', 'Month', 'Day', 'Hour']).agg({
        'Global_active_power': 'mean',
        'Global_reactive_power': 'mean',
        'Voltage': 'mean',
        'Global_intensity': 'mean',
        'Sub_metering_1': 'mean',
        'Sub_metering_2': 'mean',
        'Sub_metering_3': 'mean',
        'IsPeakHour': 'first',
        'IsWeekend': 'first'
    }).reset_index()
    
    # Create lag features (What was the power usage 1 hour ago? 2 hours ago?)
    hourly_df['Power_Lag_1h'] = hourly_df['Global_active_power'].shift(1)
    hourly_df['Power_Lag_2h'] = hourly_df['Global_active_power'].shift(2)
    
    # Create a 24-hour rolling average feature to smooth out daily baseline habits
    hourly_df['Rolling_Mean_24h'] = hourly_df['Global_active_power'].rolling(window=24).mean()
    
    # Drop any temporary NaN values created by the shifting/lagging operations
    hourly_df = hourly_df.dropna().reset_index(drop=True)
    
    print("\n💾 Step 8: Exporting optimized training matrix locally...")
    output_path = "src/transformed_energy_data.csv"
    hourly_df.to_csv(output_path, index=False)
    
    print("==========================================================")
    print(f"🏆 Feature Engineering Complete! Processed matrix saved to: {output_path}")
    print(f"📐 Optimized Training Shape: {hourly_df.shape[0]} rows, {hourly_df.shape[1]} features.")
    print("==========================================================")
    print("\n📋 Engineered Sample Vectors (First 3 Rows):")
    print(hourly_df[['Year', 'Month', 'Day', 'Hour', 'Global_active_power', 'Power_Lag_1h', 'Rolling_Mean_24h']].head(3))

if __name__ == "__main__":
    build_advanced_features()