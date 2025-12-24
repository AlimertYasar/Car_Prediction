import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# load the data
df = pd.read_csv("../Dataset/AracVerileri.csv")
df = df.drop("tax", axis=1, errors="ignore")

df = df[["price", "year", "mileage", "mpg", "engineSize", "brand"]]


df_encoded = pd.get_dummies(df, columns=["brand"], drop_first=False)

feature_cols = [c for c in df_encoded.columns if c != "price"]
X = df_encoded[feature_cols]
y = df_encoded["price"]

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42
)
rf.fit(X, y)

#feature importance
importances = rf.feature_importances_

fi = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)

brand_importances = [item for item in fi if item[0].startswith("brand_")]

print("\n===== MARKA IMPORTANCE SIRALAMASI =====")
for name, val in brand_importances:
    print(f"{name.replace('brand_', ''):20s} → {val:.4f}")

# save as graphic
names = [x[0].replace("brand_", "") for x in brand_importances]
vals = [x[1] for x in brand_importances]

plt.figure(figsize=(8, 6))
plt.barh(names[::-1], vals[::-1])
plt.title("Brand Importance (Driver Çağırma)")
plt.xlabel("importance")
plt.tight_layout()
plt.savefig("brand_importance.png")
plt.close()

print("\n Grafik kaydedildi: brand_importance.png")
print(" Analiz tamamlandı.")
