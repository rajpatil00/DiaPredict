import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "model.pkl", "rb") as f:
    model = pickle.load(f)

# Stop at startup if the wrong model file is uploaded
if list(model.classes_) != [0, 1]:
    raise RuntimeError("model.pkl must predict Outcome (0/1). Run train_model.py.")

# name, label, hint, min, max, step, required
FIELDS = [
    ("Pregnancies", "Pregnancies", "Number of times", 0, 20, 1, True),
    ("Glucose", "Glucose", "mg/dL, 2 hours after glucose test", 40, 300, 1, True),
    ("BloodPressure", "Blood pressure", "Diastolic, mm Hg", 30, 150, 1, True),
    ("SkinThickness", "Skin thickness", "Triceps fold, mm (optional)", 0, 100, 1, False),
    ("Insulin", "Insulin", "2-hour serum, µU/mL (optional)", 0, 900, 1, False),
    ("BMI", "BMI", "kg/m²", 10, 70, 0.1, True),
    ("DiabetesPedigreeFunction", "Pedigree function", "Family history score", 0, 3, 0.001, True),
    ("Age", "Age", "Years (21 or older)", 21, 100, 1, True),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Risk Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #16302b;
         background: linear-gradient(160deg, #e3f4ef, #f6f8fb 60%); min-height: 100vh; padding: 32px 16px; }
  main { max-width: 720px; margin: 0 auto; }
  header { text-align: center; margin-bottom: 24px; }
  h1 { font-size: 2rem; color: #0f5c4d; }
  header p { color: #5b6f6a; margin-top: 6px; }
  .card { background: #fff; border-radius: 16px; padding: 28px; margin-bottom: 20px;
          box-shadow: 0 10px 30px rgba(15, 92, 77, .10); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label { display: block; font-weight: 600; font-size: .92rem; }
  small { display: block; color: #6b7f7a; margin: 2px 0 6px; }
  input { width: 100%; padding: 11px 12px; font-size: 1rem; border: 1.5px solid #d5e2de; border-radius: 10px; }
  input:focus { outline: none; border-color: #13806a; box-shadow: 0 0 0 3px rgba(19, 128, 106, .18); }
  button { width: 100%; margin-top: 24px; padding: 14px; font-size: 1.05rem; font-weight: 600; cursor: pointer;
           color: #fff; background: #13806a; border: 0; border-radius: 10px; }
  button:hover { background: #0f5c4d; }
  .result { border-left: 6px solid; }
  .high { border-color: #d9534f; background: #fff5f4; }
  .low { border-color: #13806a; background: #f1faf7; }
  .result h2 { margin-bottom: 8px; }
  .bar { height: 10px; background: #e4ecea; border-radius: 99px; margin: 12px 0 6px; overflow: hidden; }
  .bar div { height: 100%; }
  .high .bar div { background: #d9534f; }
  .low .bar div { background: #13806a; }
  .error { background: #fff5f4; color: #a12d29; }
  footer { text-align: center; color: #6b7f7a; font-size: .85rem; }
  @media (max-width: 560px) { .grid { grid-template-columns: 1fr; } .card { padding: 20px; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>Diabetes Risk Predictor</h1>
    <p>Enter the health measurements to get a model estimate.</p>
  </header>

  {% if error %}<div class="card error" role="alert">{{ error }}</div>{% endif %}

  {% if result %}
  <section class="card result {{ 'high' if result.high else 'low' }}">
    <h2>{{ 'Higher risk of diabetes' if result.high else 'Lower risk of diabetes' }}</h2>
    <div class="bar"><div style="width: {{ result.score }}%"></div></div>
    <p>Model score: <strong>{{ result.score }}%</strong></p>
  </section>
  {% endif %}

  <form class="card" method="post">
    <div class="grid">
      {% for name, label, hint, low, high, step, required in fields %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <small>{{ hint }}</small>
        <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}"
               step="{{ step }}" value="{{ values.get(name, '') }}" {% if required %}required{% endif %}>
      </div>
      {% endfor %}
    </div>
    <button type="submit">Predict</button>
  </form>

  <footer>For learning and demonstration only. This is not a medical diagnosis.</footer>
</main>
</body>
</html>
"""


def read_inputs(form):
    row = {}
    for name, label, _, low, high, _, required in FIELDS:
        text = form.get(name, "").strip()
        if not text and not required:
            row[name] = np.nan
            continue
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{label}: please enter a number.")
        if not low <= value <= high:
            raise ValueError(f"{label}: enter a value from {low} to {high}.")
        # 0 means "not measured" for the optional fields
        row[name] = np.nan if value == 0 and not required and low == 0 else value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        try:
            data = read_inputs(request.form)
            score = float(model.predict_proba(data)[0][1])
            result = {"high": bool(model.predict(data)[0] == 1), "score": round(score * 100)}
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, fields=FIELDS, values=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(debug=False)
