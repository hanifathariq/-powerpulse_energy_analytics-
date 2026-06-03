import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def run_final_tuned_pipeline():
    print("📈 Step 1: Loading engineered dataset...")
    df = pd.read_csv("src/transformed_energy_data.csv")
    
    # Target variable to forecast
    target_col = 'Global_active_power'
    
    # DROP DATA LEAKAGE: We drop Global_intensity so the model forces itself 
    # to learn real human trends, times, and lag dynamics!
    drop_cols = [target_col, 'Global_intensity', 'Year', 'Datetime']
    feature_cols = [col for col in df.columns if col not in drop_cols]
    
    X = df[feature_cols]
    y = df[target_col]
    
    print("✂️ Step 2: Splitting data into reproducible Train (80%) and Test (20%) windows...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n🤖 Step 3: Training tuned models without leaking variables...")
    # Baseline Model
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    
    # Advanced Ensemble Model with Hyperparameter Tuning constraints
    # max_depth prevents trees from over-memorizing training errors
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    
    print("🛡️ Step 4: Running 3-Fold Cross-Validation to ensure reproducibility...")
    cv_scores = cross_val_score(rf, X_train, y_train, cv=3, scoring='r2')
    
    print("\n🏆 TUNED PERFORMANCE METRICS SCOREBOARD (LEAKAGE REMOVED)")
    print("==================================================================")
    print(f"📐 MODEL 1: LINEAR REGRESSION BENCHMARK")
    print(f"   🔹 RMSE: {np.sqrt(mean_squared_error(y_test, lr_preds)):.4f}")
    print(f"   🔹 MAE : {mean_absolute_error(y_test, lr_preds):.4f}")
    print(f"   🔹 R² Score: {r2_score(y_test, lr_preds):.4f}")
    print("------------------------------------------------------------------")
    print(f"📐 MODEL 2: TUNED RANDOM FOREST ENSEMBLE")
    print(f"   🔹 RMSE: {np.sqrt(mean_squared_error(y_test, rf_preds)):.4f}")
    print(f"   🔹 MAE : {mean_absolute_error(y_test, rf_preds):.4f}")
    print(f"   🔹 R² Score: {r2_score(y_test, rf_preds):.4f}")
    print(f"   🔹 Stable Cross-Validation R² Mean: {cv_scores.mean():.4f}")
    print("==================================================================")
    
    print("\n🔍 New Tuned Real-World Feature Drivers:")
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    for i in range(min(4, len(feature_cols))):
        print(f"   🔥 Top {i+1}: {feature_cols[indices[i]]} ({importances[indices[i]]*100:.1f}% tracking impact)")
        
    print("\n📊 Step 5: Generating and saving performance visualizations locally...")
    plt.figure(figsize=(10, 5))
    sns.barplot(x=[importances[i] for i in indices[:5]], y=[feature_cols[i] for i in indices[:5]], palette='viridis')
    plt.title('PowerPulse: Top Drivers Explaining Household Energy Consumption')
    plt.xlabel('Statistical Importance Weight')
    plt.tight_layout()
    
    chart_path = "src/feature_importance.png"
    plt.savefig(chart_path)
    print(f"💾 Success! Performance visualization graph exported to: {chart_path}")

if __name__ == "__main__":
    run_final_tuned_pipeline()