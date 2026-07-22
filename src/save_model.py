import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Create label
df['dropout'] = ((df['G3'] < 10) | (df['absences'] > 20)).astype(int)

# Features
features = [
    'absences',
    'G1', 'G2',
    'failures',
    'studytime',
    'health',
    'famrel',
    'Medu', 'Fedu',
    'goout'
]

X = df[features]
y = df['dropout']

# Train final model
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X, y)

# Save model
joblib.dump(rf, "model/dropout_model.pkl")

print("✅ Model saved successfully")
