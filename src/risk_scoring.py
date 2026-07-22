import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Create dropout label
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

# Train model
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X, y)

# Predict probabilities
df['risk_probability'] = rf.predict_proba(X)[:, 1]

# Risk classification
def classify_risk(prob):
    if prob >= 0.7:
        return "High Risk 🔴"
    elif prob >= 0.4:
        return "Medium Risk 🟡"
    else:
        return "Safe 🟢"

df['risk_level'] = df['risk_probability'].apply(classify_risk)

# Display sample results
print(df[['G1', 'G2', 'absences', 'risk_probability', 'risk_level']].head(10))
