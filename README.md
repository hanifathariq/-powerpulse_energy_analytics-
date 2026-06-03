# PowerPulse: Household Energy Usage Forecast ⚡

An advanced machine learning and predictive analytics engine developed to forecast household electricity consumption. By processing over 2 million rows of high-frequency data, this model extracts real-world human usage trends to help households reduce electricity costs and enable utility providers to forecast structural grid demand effectively.

---

## 🛠️ Data Pipeline & Project Architecture
1. ** Programmatic Ingestion:** Automated data streaming utilizing the `ucimlrepo` engine directly connected to the UCI Machine Learning Repository.
2. ** Data Preprocessing & Cleaning:** Coercing mixed-type string attributes into numerical float parameters, identifying missing entries, and imputing values via column medians.
3. ** Deep Feature Engineering:** Aggregating granular data down into structured hourly snapshots, extracting deep temporal attributes (Hour, DayOfWeek, IsPeakHour, IsWeekend), and engineering historical time-lagged variables (`Power_Lag_1h`, `Rolling_Mean_24h`).
4. ** Ensemble Regression Modeling:** Training and evaluating a Baseline Linear Regression model alongside a Tuned Random Forest Regressor while removing data leakage variables.

---

## 🚀 How To Deploy & Execute Locally

### 1. Initialize Workspace Environment
```bash
python -m pip install -r requirements.txt