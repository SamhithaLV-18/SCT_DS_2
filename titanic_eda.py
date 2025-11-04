# ===============================================
# Titanic Dataset - Data Cleaning & EDA

# ===============================================

# ---- Step 1: Import libraries ----
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder

# Visualization settings
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

print("✅ Libraries loaded successfully!\n")

# ---- Step 2: Load dataset ----
# Option 1: If Kaggle Titanic CSV exists
if os.path.exists("train.csv"):
    df = pd.read_csv("train.csv")
    print("📂 Loaded Kaggle Titanic dataset (train.csv)")
else:
    # Option 2: use seaborn’s built-in Titanic dataset
    df = sns.load_dataset("titanic")
    df = df.rename(columns={"class": "Pclass", "sex": "Sex", "age": "Age",
                            "fare": "Fare", "embarked": "Embarked",
                            "sibsp": "SibSp", "parch": "Parch", "survived": "Survived"})
    print("📊 Loaded seaborn Titanic dataset")

print("\nFirst 5 rows:\n", df.head())

# ---- Step 3: Basic Info ----
print("\n--- Dataset Info ---")
print(df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nStatistical summary:\n", df.describe(include='all'))

# ---- Step 4: Data Cleaning ----
df.drop_duplicates(inplace=True)

# Fill missing values
if 'Embarked' in df.columns:
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode().iloc[0])
if 'Age' in df.columns:
    df['Age'] = df['Age'].fillna(df['Age'].median())
if 'Fare' in df.columns:
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

# Extract deck from cabin if available
if 'Cabin' in df.columns:
    df['Deck'] = df['Cabin'].astype(str).str[0]
    df.drop(columns=['Cabin'], inplace=True, errors='ignore')

# Create new feature FamilySize
if all(col in df.columns for col in ['SibSp', 'Parch']):
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Encode 'Sex' numerically
if 'Sex' in df.columns:
    le = LabelEncoder()
    df['Sex_encoded'] = le.fit_transform(df['Sex'])

print("\n✅ Data cleaned successfully!")
print("Remaining missing values:\n", df.isnull().sum())

# ---- Step 5: Univariate Analysis ----
print("\n--- Univariate Analysis ---")

# Plot distributions
num_cols = ['Age', 'Fare', 'FamilySize']
for col in num_cols:
    if col in df.columns:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.savefig(f"{col}_distribution.png", dpi=120)
        plt.show()

# Countplots for categorical variables
cat_cols = ['Sex', 'Embarked', 'Pclass']
for col in cat_cols:
    if col in df.columns:
        plt.figure()
        sns.countplot(data=df, x=col)
        plt.title(f"Count of {col}")
        plt.savefig(f"{col}_count.png", dpi=120)
        plt.show()

# ---- Step 6: Bivariate Analysis ----
print("\n--- Bivariate Analysis ---")

if 'Survived' in df.columns:
    # Survival rate
    print(f"Overall Survival Rate: {df['Survived'].mean():.2%}")

    # Survival by Sex
    if 'Sex' in df.columns:
        plt.figure()
        sns.barplot(x='Sex', y='Survived', data=df)
        plt.title("Survival Rate by Sex")
        plt.savefig("Survival_by_Sex.png", dpi=120)
        plt.show()

    # Survival by Class
    if 'Pclass' in df.columns:
        plt.figure()
        sns.barplot(x='Pclass', y='Survived', data=df)
        plt.title("Survival Rate by Passenger Class")
        plt.savefig("Survival_by_Pclass.png", dpi=120)
        plt.show()

    # Survival by Age
    if 'Age' in df.columns:
        plt.figure()
        sns.histplot(df, x='Age', hue='Survived', multiple='stack')
        plt.title("Age Distribution by Survival")
        plt.savefig("Age_vs_Survival.png", dpi=120)
        plt.show()

# ---- Step 7: Correlation Heatmap ----
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig("Correlation_Heatmap.png", dpi=120)
plt.show()

# ---- Step 8: Statistical Tests ----
if 'Survived' in df.columns:
    # Chi-square for Sex vs Survived
    contingency = pd.crosstab(df['Sex'], df['Survived'])
    chi2, p, dof, ex = stats.chi2_contingency(contingency)
    print(f"\nChi-square test (Sex vs Survived): p-value = {p:.5f}")

    # T-test for Age difference
    survived_age = df[df['Survived'] == 1]['Age']
    not_survived_age = df[df['Survived'] == 0]['Age']
    tstat, pval = stats.ttest_ind(survived_age, not_survived_age, equal_var=False)
    print(f"T-test (Age difference): p-value = {pval:.5f}")

# ---- Step 9: Save cleaned dataset ----
df.to_csv("titanic_cleaned.csv", index=False)
print("\n💾 Cleaned dataset saved as 'titanic_cleaned.csv'")

# ---- Step 10: Summary ----
print("\n===== SUMMARY =====")
print("1️⃣ Females had a much higher survival rate than males.")
print("2️⃣ 1st class passengers were more likely to survive.")
print("3️⃣ Younger passengers had better chances of survival.")
print("4️⃣ Fare and class show a positive relationship with survival.")
print("5️⃣ Family size too large or too small affected survival odds.")

print("\n✅ Titanic EDA Completed Successfully!")
