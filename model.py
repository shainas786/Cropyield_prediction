# model.py  → trains the model and generates pickle files

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

# -------------------------------
# 1. LOAD DATASET
# -------------------------------
df = pd.read_csv("data.csv")   # <-- Replace with your dataset filename

# The columns you showed:
# ['Year','average_rain_fall_mm_per_year','pesticides_tonnes','avg_temp','Area','Item','hg/ha_yield']

X = df[['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes',
        'avg_temp', 'Area', 'Item']]

y = df['hg/ha_yield']

# -------------------------------
# 2. TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. PREPROCESSING PIPELINE
# -------------------------------
numeric_features = ['Year', 'average_rain_fall_mm_per_year',
                    'pesticides_tonnes', 'avg_temp']

categorical_features = ['Area', 'Item']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# -------------------------------
# 4. FINAL MODEL PIPELINE
# -------------------------------
dtr = DecisionTreeRegressor()

# IMPORTANT: fit preprocessor first
X_train_processed = preprocessor.fit_transform(X_train)

# Train the model
dtr.fit(X_train_processed, y_train)

# -------------------------------
# 5. SAVE MODELS AS PICKLE FILES
# -------------------------------
with open("dtr.pkl", "wb") as f:
    pickle.dump(dtr, f)

with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

print("Training complete!")
print("Saved: dtr.pkl and preprocessor.pkl")
