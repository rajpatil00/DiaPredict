"""Train the diabetes model and save it as model.pkl. Run: python train_model.py"""
import pickle

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/diabetes.csv")
X = df.drop(columns="Outcome")
y = df["Outcome"]  # the target: 0 = no diabetes, 1 = diabetes

# In this dataset a 0 in these columns means "not measured"
zero_means_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
X[zero_means_missing] = X[zero_means_missing].replace(0, np.nan)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42),
)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
for metric in ("accuracy", "recall", "precision"):
    print(f"{metric}: {cross_val_score(model, X, y, cv=cv, scoring=metric).mean():.3f}")

model.fit(X, y)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved model.pkl")
