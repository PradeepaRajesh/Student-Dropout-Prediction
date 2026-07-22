import pandas as pd

df = pd.read_csv("data/student-mat.csv", sep=";")

# Basic info
print("Dataset Info:\n")
print(df.info())

# Statistical summary
print("\nStatistical Summary:\n")
print(df.describe())

# Value counts for key columns
print("\nG3 value counts:\n")
print(df['G3'].value_counts().head())

print("\nAbsences value counts:\n")
print(df['absences'].value_counts().head())
