

from flask import Flask, request, render_template_string
import pandas as pd
import joblib
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "car_price_model.pkl")
model = joblib.load(model_path)

app = Flask(__name__)

html = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">

  <link
    href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css"
    rel="stylesheet">

  <title>Car Price Prediction</title>

  <style>
    body {
      background: #f4f6f9;
    }
    .card {
      border-radius: 15px;
      box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
    }
    .form-label {
      font-weight: 500;
    }
    .container {
      max-width: 600px;
    }
  </style>
</head>

<body>
  <div class="container mt-5">

    <div class="card p-4">
      <h2 class="text-center mb-3">🚗 Araba Fiyat Tahmini</h2>
      <p class="text-center text-muted mb-4">
        Araç bilgilerini girerek tahmini fiyatı öğren.
      </p>

      <form method="POST">

        <div class="mb-3">
          <label class="form-label">Model</label>
          <input type="text" class="form-control" name="model" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Year</label>
          <input type="number" class="form-control" name="year" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Transmission</label>
          <input type="text" class="form-control" name="transmission" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Mileage</label>
          <input type="number" class="form-control" name="mileage" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Fuel Type</label>
          <input type="text" class="form-control" name="fuelType" required>
        </div>

        <div class="mb-3">
          <label class="form-label">MPG</label>
          <input type="number" class="form-control" name="mpg" step="0.1" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Engine Size</label>
          <input type="number" class="form-control" name="engineSize" step="0.1" required>
        </div>

        <div class="mb-3">
          <label class="form-label">Brand</label>
          <input type="text" class="form-control" name="brand" required>
        </div>

        <button type="submit" class="btn btn-primary w-100 mt-2">
          Tahmin Et
        </button>
      </form>

      {% if prediction %}
      <div class="alert alert-success text-center mt-4">
        <h4 class="mb-0">Tahmini Fiyat: £{{ prediction }}</h4>
      </div>
      {% endif %}

    </div>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        try:
            
            feature_cols = ["model", "year", "transmission", "mileage",
                            "fuelType", "mpg", "engineSize", "brand"]

            
            data = {
                col: [request.form[col].strip().lower()]
                if col in ["model", "transmission", "fuelType", "brand"]
                else [float(request.form[col])]
                for col in feature_cols
            }

            df = pd.DataFrame(data)

            prediction = round(model.predict(df)[0], 2)

        except Exception as e:
            prediction = f"Hata: {e}"

    return render_template_string(html, prediction=prediction)

#starts the app
if __name__ == "__main__":
    app.run(debug=True)
