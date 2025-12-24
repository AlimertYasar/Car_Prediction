import os
print("Working Directory:", os.getcwd())

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
import joblib

print("CSV okunuyor...")

#read the csv
df = pd.read_csv("../Dataset/AracVerileri.csv")
df = df.drop("tax", axis=1, errors="ignore")

print("CSV okundu:", df.shape)

X = df.drop("price", axis=1)
y = df["price"]

cat = ["model", "transmission", "fuelType", "brand"]

preprocess = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), cat)],
    remainder="passthrough"
)

rf = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    random_state=42
)

model = Pipeline([
    ("pre", preprocess),
    ("model", rf)
])

print("Model eğitimi başlıyor...")

#Eğit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

print("Model eğitimi tamamlandı.")

pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)

print("MAE:", mae)
print("Mean accuracy (%):", 100 - (mae / y.mean() * 100))

save_path = "./car_price_model.pkl"
joblib.dump(model, save_path)

print("Model kaydedildi:", save_path)
