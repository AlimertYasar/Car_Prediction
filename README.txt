USED CAR PRICE PREDICTION – DATA SCIENCE PROJECT
====================================================

PROJECT OVERVIEW
----------------
This project predicts used car prices using machine learning techniques.
We built an end-to-end pipeline including preprocessing, model training,
feature importance analysis, depreciation analysis, and a working Flask
web application.

DATASET INFORMATION
-------------------
Dataset: UK Used Car Listings

Raw Rows: 85,313  
Rows After Outlier Removal: 78,849  

Features used:
- model
- brand
- year
- transmission
- mileage
- fuelType
- mpg
- engineSize
- price (target)

Removed Feature:
- tax (irrelevant and noisy)

No significant missing values.
Outliers removed using the IQR method.

DATA PREPROCESSING
------------------
1. Outlier Removal:
   Applied to price and mileage.

2. Categorical Encoding:
   OneHotEncoder was used for model, brand, transmission, fuelType.

3. Train-Test Split:
   80% training, 20% testing.

MODELS USED
-----------
1. Linear Regression  
   Test MAE ≈ 1984  

2. Random Forest Regressor  
   Test MAE ≈ 1394  

3. XGBoost Regressor  
   Test MAE ≈ 1360  
   → Best model (used in deployment)

Final model saved as:
car_price_model.pkl

FEATURE IMPORTANCE
------------------
Most influential features:
1. Transmission (Manual)
2. Engine Size
3. Year
4. MPG
5. Mileage
6. Brand Importance:
   - Mercedes (highest)
   - Volkswagen
   - Ford
   - Audi
   - Toyota

DEPRECIATION ANALYSIS
---------------------
Average price grouped by brand and year.

Findings:
- Premium brands hold value better (Mercedes, BMW)
- Mass-market brands depreciate faster (Ford, VW)

Plots saved in:
depreciation_plots/

FLASK WEB APPLICATION
---------------------
To run the web app:

1. Open CMD:
   cd C:\..\Group14_ProjectSubmission\Codes

2. Run:
   py prediction_app.py

3. Open in browser:
   http://127.0.0.1:5000

PACKAGE REQUIREMENTS
--------------------
Install required packages:

py -3.11 -m pip install --upgrade pip
py -3.11 -m pip install pandas numpy scikit-learn==1.5.1 flask joblib xgboost statsmodels matplotlib


If NumPy error occurs:
pip install "numpy<2"

Recommended Python version: 3.11.2

MODEL TRAINING SCRIPT
---------------------
Run full analysis:

py full_analysis.py

This script:
- Cleans dataset  
- Removes outliers  
- Trains 3 models  
- Selects best  
- Saves model  
- Generates depreciation plots  

FEATURE IMPORTANCE SCRIPT
-------------------------
Run:
py feature_importance_analysis.py

PROJECT STRUCTURE
-----------------
predictionapp/
|-- AracVerileri.csv
|-- full_analysis.py
|-- prediction_app.py
|-- car_price_model.pkl
|-- feature_importance_analysis.py
|-- depreciation_plots/
|-- README.txt


CONTRIBUTORS
------------
- Alimert Yaşar
- Yunus Emre Öztürk
- Alper Berke Özcan


END OF README
-------------
