import pandas as pd
import matplotlib.pyplot as plt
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

# Train Random Forest again (for importance)
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X, y)

# Feature importance
importances = rf.feature_importances_
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print(importance_df)

# Plot
plt.figure(figsize=(8, 5))
plt.barh(importance_df['Feature'], importance_df['Importance'])
plt.gca().invert_yaxis()
plt.title("Feature Importance for Dropout Prediction")
plt.xlabel("Importance Score")
plt.show()
