import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Create dropout label (same logic as before)
df['dropout'] = ((df['G3'] < 10) | (df['absences'] > 20)).astype(int)

# -------------------------------
# 1️⃣ Dropout distribution
# -------------------------------
plt.figure()
sns.countplot(x='dropout', data=df)
plt.title("Dropout Distribution")
plt.xlabel("Dropout (0 = Safe, 1 = At Risk)")
plt.ylabel("Number of Students")
plt.show()

# -------------------------------
# 2️⃣ Absences vs Dropout
# -------------------------------
plt.figure()
sns.boxplot(x='dropout', y='absences', data=df)
plt.title("Absences vs Dropout")
plt.xlabel("Dropout (0 = Safe, 1 = At Risk)")
plt.ylabel("Absences")
plt.show()

# -------------------------------
# 3️⃣ Final Grade (G3) vs Dropout
# -------------------------------
plt.figure()
sns.boxplot(x='dropout', y='G3', data=df)
plt.title("Final Grade vs Dropout")
plt.xlabel("Dropout (0 = Safe, 1 = At Risk)")
plt.ylabel("Final Grade (G3)")
plt.show()

# -------------------------------
# 4️⃣ Correlation Heatmap
# -------------------------------
numeric_cols = df.select_dtypes(include=['int64']).columns

plt.figure(figsize=(10,8))
sns.heatmap(df[numeric_cols].corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
