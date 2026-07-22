import pandas as pd

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

print("Dataset loaded successfully")
print("Shape (rows, columns):", df.shape)
print("\nColumn names:")
print(df.columns)
