# WQD7004 Group Project — Vehicle Fuel / Electrical Consumption Modeling

## 1. Introduction

Dataset: (`vehicles_clean.parquet`)
Because different types of cars run on different energy sources, we split the dataset into two separate groups so we never mix different measurement units:

* **Non-BEV Vehicles (`df_nonbev`):** Cars that burn liquid fuel including standard petrol/diesel (**ICE**), mild hybrids (**MHEV**), plug-in hybrids (**PHEV**), and full hybrids (**HEV**). For this group, we predict combined fuel consumption (`fuel_l_100km_comb`), measured in **liters per 100 km (L/100 km)**.

* **Battery Electric Vehicles (`df_bev`):** Pure electric cars (**BEV**) that run strictly on electricity. For this group, we predict combined electricity consumption (`elec_kwh_100km_comb`), measured in **kilowatt-hours per 100 km (kWh/100 km)**.

As our features are a mix of numerical and categorical variables, and our target variable is continuous numerical output, tree-based algorithms are better suited.

---

## 2. Modeling Flow

To find the most reliable and accurate prediction setup, we compare two popular tree-based algorithms across both vehicle groups:

1. **Random Forest (`RandomForestRegressor`):** Builds many independent decision trees in parallel and averages their guesses together to make a stable prediction.
2. **XGBoost (`XGBRegressor`):** Builds decision trees one after another, where each new tree focuses on fixing the mistakes made by the previous trees.

### Data Preparation & Fair Testing Rules
* **Handling Missing Values & Categories:** Instead of guessing missing numbers with statistical averages, missing numeric values are filled with `0` for consistency. Text categories (like car brand or drivetrain) are converted into integer codes for Random Forest, while XGBoost handles them natively using `enable_categorical=True`.
* **80/20 Train-Test Split:** We set aside **20%** of the vehicles as an untouched "final exam" (`test` set, `random_state=42`) and use the remaining **80%** (`train` set) for learning and tuning.
* **5-Fold Cross-Validation:** Inside the 80% training data, we split the cars into 5 equal slices (`KFold`, `n_splits=5`) to check average performance and consistency before testing on the hidden 20%.
* **Baseline vs. Optuna Tuning:** For every stage, we first run a **Baseline** model with standard settings, and then run a **Tuned** version using **Optuna** (an automated search tool running 25 trials to find better tree settings that minimize error).

### Three Modeling Stages
We test both Random Forest and XGBoost across three progressive feature-selection stages:

* **Stage 1 - All Features (Preliminary):** Uses all available vehicle specifications (17 features for Non-BEV; 17 features for BEV) to establish our full-information benchmark.
* **Stage 2 - Stepwise Forward Selection:** Starts with an empty list and adds vehicle features one by one, keeping a feature only if it lowers the 5-fold cross-validation average error (MAE) by at least a small cutoff (`0.0005` or `0.001` for Non-BEV; `0.0005` or `0.01` for BEV).
* **Stage 3 - Top Importance Features:** Looks at the feature importance scores from the Stage 1 baseline models and keeps only the most influential features at or above a chosen cutoff (`0.02` for Non-BEV; `0.02` for BEV Random Forest and `0.05` for BEV XGBoost).

### Evaluation Metrics
Continuous numerical output calls for error-based metrics instead of classification metrics.
* **MAE (Mean Absolute Error):** The average size of the prediction mistake (in L/100 km or kWh/100 km). Lower is better.
* **RMSE (Root Mean Squared Error):** Similar to MAE, but gives extra weight to larger misses. Lower is better.
* **$R^2$ (R-Squared):** Shows how much of the variation in energy consumption our features explain (closer to `1.000` is better).

---

## 3. Summary of Results

Because Non-BEV and BEV models predict different units, we evaluate each group separately.

### Part A: Non-BEV Results (`fuel_l_100km_comb`, in L/100 km)

| Stage | Algorithm | Tuned (Optuna) | # Features | 5-Fold CV MAE | 5-Fold CV RMSE | 5-Fold CV $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: All Features** | Random Forest | No | 17 | $0.332 \pm 0.009$ | $0.541 \pm 0.025$ | $0.959 \pm 0.003$ | 0.313 | 0.521 | 0.959 |
| **Stage 1: All Features** | Random Forest | Yes | 17 | $0.334 \pm 0.010$ | $0.527 \pm 0.027$ | $0.961 \pm 0.003$ | 0.315 | 0.502 | 0.962 |
| **Stage 1: All Features** | XGBoost | No | 17 | $0.430 \pm 0.010$ | $0.606 \pm 0.025$ | $0.949 \pm 0.003$ | 0.425 | 0.592 | 0.947 |
| **Stage 1: All Features** | **XGBoost** | **Yes** | **17** | **$0.330 \pm 0.007$** | **$0.502 \pm 0.028$** | **$0.965 \pm 0.003$** | **0.311** | **0.466** | **0.967** |
| **Stage 2: Stepwise** | Random Forest | No | 14 | $0.332 \pm 0.009$ | $0.541 \pm 0.021$ | $0.959 \pm 0.002$ | 0.313 | 0.521 | 0.959 |
| **Stage 2: Stepwise** | Random Forest | Yes | 14 | $0.332 \pm 0.010$ | $0.527 \pm 0.025$ | $0.961 \pm 0.003$ | 0.313 | 0.500 | 0.962 |
| **Stage 2: Stepwise** | XGBoost | No | 15 | $0.425 \pm 0.010$ | $0.599 \pm 0.025$ | $0.950 \pm 0.003$ | 0.418 | 0.581 | 0.949 |
| **Stage 2: Stepwise** | XGBoost | Yes | 15 | $0.334 \pm 0.009$ | $0.506 \pm 0.033$ | $0.964 \pm 0.004$ | 0.313 | 0.469 | 0.967 |
| **Stage 3: Top Importance** | Random Forest | No | 7 | $0.460 \pm 0.009$ | $0.671 \pm 0.024$ | $0.937 \pm 0.003$ | 0.437 | 0.637 | 0.939 |
| **Stage 3: Top Importance** | Random Forest | Yes | 7 | $0.458 \pm 0.009$ | $0.668 \pm 0.025$ | $0.938 \pm 0.003$ | 0.436 | 0.637 | 0.939 |
| **Stage 3: Top Importance** | XGBoost | No | 11 | $0.468 \pm 0.008$ | $0.660 \pm 0.024$ | $0.939 \pm 0.003$ | 0.457 | 0.635 | 0.939 |
| **Stage 3: Top Importance** | XGBoost | Yes | 11 | $0.380 \pm 0.009$ | $0.578 \pm 0.026$ | $0.953 \pm 0.003$ | 0.368 | 0.548 | 0.955 |

#### Key Non-BEV Takeaways
* **Best Option:** **Tuned XGBoost (All Features)** achieved the strongest results overall, explaining **96.7%** of variance ($R^2 = 0.967$) with an average test error of just **0.311 L/100 km**.
* **Stepwise Selection Keeps Accuracy High:** Trimming down to 14–15 features in Stage 2 maintained virtually identical accuracy (Test $R^2 = 0.962$ for Tuned RF and $0.967$ for Tuned XGBoost) while removing redundant columns.
* **Aggressive Trimming Drops Accuracy:** Cutting down to only 7–11 top-importance features in Stage 3 increased test error noticeably (Test MAE rose to $0.368\text{–}0.457\text{ L/100 km}$).

---

### Part B: BEV Results (`elec_kwh_100km_comb`, in kWh/100 km)

| Stage | Algorithm | Tuned (Optuna) | # Features | 5-Fold CV MAE | 5-Fold CV RMSE | 5-Fold CV $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: All Features** | Random Forest | No | 17 | $1.107 \pm 0.026$ | $1.654 \pm 0.088$ | $0.893 \pm 0.020$ | 1.019 | 1.451 | 0.918 |
| **Stage 1: All Features** | Random Forest | Yes | 17 | $1.094 \pm 0.033$ | $1.638 \pm 0.094$ | $0.895 \pm 0.019$ | 0.996 | 1.398 | 0.924 |
| **Stage 1: All Features** | XGBoost | No | 17 | $1.023 \pm 0.055$ | $1.489 \pm 0.100$ | $0.915 \pm 0.008$ | 0.914 | 1.259 | 0.938 |
| **Stage 1: All Features** | XGBoost | Yes | 17 | $0.958 \pm 0.058$ | $1.400 \pm 0.110$ | $0.924 \pm 0.009$ | 0.928 | 1.338 | 0.930 |
| **Stage 2: Stepwise** | Random Forest | No | 13 | $1.081 \pm 0.050$ | $1.649 \pm 0.101$ | $0.893 \pm 0.022$ | 0.972 | 1.379 | 0.926 |
| **Stage 2: Stepwise** | Random Forest | Yes | 13 | $1.074 \pm 0.043$ | $1.640 \pm 0.090$ | $0.894 \pm 0.022$ | 0.968 | 1.380 | 0.925 |
| **Stage 2: Stepwise** | XGBoost | No | 8 | $1.002 \pm 0.040$ | $1.463 \pm 0.113$ | $0.917 \pm 0.009$ | 0.930 | 1.288 | 0.935 |
| **Stage 2: Stepwise** | **XGBoost** | **Yes** | **8** | **$0.938 \pm 0.058$** | **$1.419 \pm 0.118$** | **$0.922 \pm 0.010$** | **0.851** | **1.259** | **0.938** |
| **Stage 3: Top Importance** | Random Forest | No | 14 | $1.099 \pm 0.032$ | $1.642 \pm 0.090$ | $0.895 \pm 0.018$ | 1.016 | 1.449 | 0.918 |
| **Stage 3: Top Importance** | Random Forest | Yes | 14 | $1.095 \pm 0.036$ | $1.631 \pm 0.096$ | $0.897 \pm 0.016$ | 0.992 | 1.386 | 0.925 |
| **Stage 3: Top Importance** | XGBoost | No | 6 | $1.087 \pm 0.057$ | $1.564 \pm 0.115$ | $0.905 \pm 0.016$ | 1.000 | 1.357 | 0.928 |
| **Stage 3: Top Importance** | XGBoost | Yes | 6 | $1.011 \pm 0.067$ | $1.507 \pm 0.152$ | $0.912 \pm 0.014$ | 0.953 | 1.362 | 0.927 |

#### Key BEV Takeaways
* **Best Option:** **Tuned XGBoost (Stepwise Features)** achieved the lowest test error in the BEV group using just **8 core features**, reaching a Test MAE of **0.851 kWh/100 km**, Test RMSE of **1.259 kWh/100 km**, and Test $R^2$ of **0.938** (matching the full 17-feature baseline $R^2$ with less than half the inputs).
* **XGBoost Outperforms Random Forest:** Across every stage in the BEV group, XGBoost consistently delivered lower errors and higher $R^2$ than Random Forest.

---

## 4. Overall Conclusion

1. **Tuned XGBoost is the top performer** for both vehicle categories, achieving **Test $R^2 = 0.967$** (`MAE = 0.311 L/100 km`) on Non-BEV vehicles and **Test $R^2 = 0.938$** (`MAE = 0.851 kWh/100 km`) on BEV vehicles.
2. **Hyperparameter tuning with Optuna** consistently improves XGBoost performance, particularly in the Non-BEV group where Test MAE dropped from `0.425` to `0.311 L/100 km`.
3. **Moderate feature selection works best:** Stepwise forward selection preserves and in the BEV case improves test accuracy while simplifying the required vehicle inputs, whereas aggressive feature cutoffs reduce predictive power.