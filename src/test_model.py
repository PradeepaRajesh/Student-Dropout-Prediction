import joblib
import pandas as pd

# Load model
model = joblib.load("model/dropout_model.pkl")

# Sample student data
# [absences, G1, G2, failures, studytime, health, famrel, Medu, Fedu, goout]
sample_df = pd.DataFrame(
    [[10, 8, 9, 1, 2, 3, 3, 2, 2, 4]],
    columns=['absences','G1','G2','failures','studytime',
             'health','famrel','Medu','Fedu','goout']
)
prob = model.predict_proba(sample_df)[0][1]

print("Dropout probability:", prob)
