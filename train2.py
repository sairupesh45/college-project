# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

CSV_PATH = "C:\\Users\\sairu\\Downloads\\archive (1)\\processed-data.csv"

if not os.path.exists(CSV_PATH):
    sample = """Tiredness,Dry-Cough,Difficulty-in-Breathing,Sore-Throat,None_Sympton,Pains,Nasal-Congestion,Runny-Nose,None_Experiencing,Age_0-9,Age_10-19,Age_20-24,Age_25-59,Age_60+,Gender_Female,Gender_Male,Severity_Mild,Severity_Moderate,Severity_None
1,1,1,1,0,1,1,1,0,1,0,0,0,0,0,1,1,0,0
1,1,1,1,0,1,1,1,0,1,0,0,0,0,0,1,1,0,0
1,1,1,1,0,1,1,1,0,1,0,0,0,0,0,1,1,0,0 
"""
    with open(CSV_PATH, "w") as f:
        f.write(sample)
    print(f"Created sample CSV at {CSV_PATH}")

# Load data
df = pd.read_csv(CSV_PATH)

# Ensure columns are present
expected_features = [
    "Tiredness","Dry-Cough","Difficulty-in-Breathing","Sore-Throat","None_Sympton",
    "Pains","Nasal-Congestion","Runny-Nose","None_Experiencing",
    "Age_0-9","Age_10-19","Age_20-24","Age_25-59","Age_60+",
    "Gender_Female","Gender_Male",
    # optionally severity columns exist but we won't use them as inputs for demo
]

if "Asthma" not in df.columns:
    # SIMPLE HEURISTIC (demo only):
    # Mark Asthma=1 if difficulty-in-breathing present AND cough present
    df["Asthma"] = np.where(
        (df["Difficulty-in-Breathing"] == 1) & (df["Dry-Cough"] == 1), 1, 0
    )
    print("No 'Asthma' column found — created synthetic 'Asthma' column (demo only).")

# Select feature columns (drop columns not used)
# Use the binary symptom/age/gender columns that are present
feature_cols = [c for c in df.columns if c != "Asthma" and c not in ("Severity_Mild","Severity_Moderate","Severity_None")]
X = df[feature_cols].astype(float)
y = df["Asthma"].astype(int)

# If insufficient data, warn but continue (demo)
if len(df) < 10:
    print("WARNING: Very small dataset — this is only a demo. Replace with real labeled data for production.")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=(y if len(np.unique(y))>1 else None))

# Scale (optional; RandomForest doesn't require but it's fine)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_scaled, y_train)

# Evaluate
y_pred = clf.predict(X_test_scaled)
print("Accuracy (test):", accuracy_score(y_test, y_pred))
print("Classification report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save model and scaler
joblib.dump(clf, "asthma_rf_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Saved asthma_rf_model.joblib and scaler.joblib")
print("Feature columns used:", feature_cols)
