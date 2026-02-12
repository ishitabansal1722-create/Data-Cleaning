import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Remove extra spaces (safe practice)
df.columns = df.columns.str.strip()

print(df.head())
print(df.info())
print(df.isnull().sum())

# -----------------------
# 1️⃣ Handle Missing Values
# -----------------------

# Age → fill with mean
df['Age'].fillna(df['Age'].mean(), inplace=True)

# Embarked → fill with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Cabin → drop (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# -----------------------
# 2️⃣ Encoding
# -----------------------

le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# -----------------------
# 3️⃣ Feature Scaling (Age & Fare)
# -----------------------

scaler = StandardScaler()
df[['Age','Fare']] = scaler.fit_transform(df[['Age','Fare']])

# -----------------------
# 4️⃣ Outlier Detection (Fare)
# -----------------------

plt.figure(figsize=(8,5))
sns.boxplot(data=df[['Fare']])
plt.title("Fare Outlier Detection")
plt.show()

Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Fare'] >= lower) & (df['Fare'] <= upper)]

print("Titanic dataset cleaned successfully!")
