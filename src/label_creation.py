import pandas as pd

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Create dropout label
df['dropout'] = ((df['G3'] < 10) | (df['absences'] > 20)).astype(int)

# Check result
print("Dropout distribution:")
print(df['dropout'].value_counts())

# Percentage
dropout_percent = df['dropout'].value_counts(normalize=True) * 100
print("\nDropout percentage:")
print(dropout_percent)
