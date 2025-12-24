import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import subprocess

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from statsmodels.stats.outliers_influence import variance_inflation_factor


def iqr_filter(df, col, factor=1.5):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    before = df.shape[0]
    df_filtered = df[(df[col] >= lower) & (df[col] <= upper)]
    after = df_filtered.shape[0]
    print(f"[OUTLIER] {col}: {before - after} satır temizlendi")
    return df_filtered


def compute_vif(df, num_cols):
    print("\n=== VIF ===")
    X_num = df[num_cols].astype(float)
    for i, col in enumerate(num_cols):
        try:
            vif = variance_inflation_factor(X_num.values, i)
            print(f"{col}: VIF = {vif:.2f}")
        except:
            print(f"{col}: VIF hesaplanamadı (tekil değer)")


def plot_brand_depreciation(df, output_dir="depreciation_plots"):
    print("\n=== Depreciation Grafikleri Üretiliyor ===")
    os.makedirs(output_dir, exist_ok=True)

    grp = df.groupby(["brand", "year"])["price"].mean().reset_index()

    for brand in grp["brand"].unique():
        sub = grp[grp["brand"] == brand]
        if len(sub) < 3:
            continue

        plt.figure()
        plt.plot(sub["year"], sub["price"], marker="o")
        plt.title(f"{brand} - Fiyat vs Yıl")
        plt.xlabel("Year")
        plt.ylabel("Fiyat")
        plt.grid(True)
        plt.savefig(f"{output_dir}/{brand}.png")
        plt.close()


def main():
    print("Çalışma Dizini:", os.getcwd())

    df = pd.read_csv("../Dataset/AracVerileri.csv")
    print("Ham Veri:", df.shape)

    # TAX kaldır
    if "tax" in df.columns:
        df = df.drop("tax", axis=1)

    # Outlier temizleme
    df = iqr_filter(df, "price")
    df = iqr_filter(df, "mileage")

    num_cols = ["year", "mileage", "mpg", "engineSize"]

    print("\n=== Korelasyon Matrisi ===")
    print(df[num_cols + ["price"]].corr())

    compute_vif(df, num_cols)

    print("\n=== car_price_model.pkl yükleniyor... ===")

    if not os.path.exists("car_price_model.pkl"):
        print("HATA: car_price_model.pkl bulunamadı!")
        return

    model = joblib.load("car_price_model.pkl")
    print("Model yüklendi!")


    print("\n=== Feature Importance (Modelden Okundu) ===")

    try:
        pre = model.named_steps["pre"]
        mdl = model.named_steps["model"]

        cat_cols = ["model", "transmission", "fuelType", "brand"]
        num_cols = ["year", "mileage", "mpg", "engineSize"]

        ohe = pre.named_transformers_["cat"]
        cat_names = ohe.get_feature_names_out(cat_cols)
        feature_names = list(cat_names) + num_cols

        importances = mdl.feature_importances_

        fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

        for name, val in fi[:15]:
            print(f"{name:30s} → {val:.4f}")

    except:
        print("Bu model feature importance desteklemiyor.")


    plot_brand_depreciation(df)

    print("\nAnaliz tamamlandı!")
    print("\n\n=== Flask Sunucusu Başlatılıyor ===")
    print("http://127.0.0.1:5000 adresinden erişebilirsin.")

    subprocess.Popen(["python", "prediction_app.py"])


if __name__ == "__main__":
    main()
