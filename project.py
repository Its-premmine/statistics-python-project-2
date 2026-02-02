# ===============================
# Student Performance Analysis
# Full Project in One Cell
# ===============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# -------------------------------
# 1. Data Creation
# -------------------------------
np.random.seed(42)

df = pd.DataFrame({
    "Age": np.random.randint(18, 25, 100),
    "Study_Hours": np.random.normal(15, 5, 100).round(1),
    "Attendance": np.random.randint(60, 100, 100),
    "Exam_Score": np.random.normal(70, 10, 100).round(1)
})

print("First 5 Records:\n", df.head())

# -------------------------------
# 2. Descriptive Statistics
# -------------------------------
print("\nDescriptive Statistics:\n", df.describe())

# -------------------------------
# 3. Data Visualization
# -------------------------------
plt.figure()
plt.hist(df["Exam_Score"], bins=10)
plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.boxplot(df["Study_Hours"])
plt.title("Study Hours Distribution")
plt.ylabel("Hours")
plt.show()

# -------------------------------
# 4. Measures of Central Tendency
# -------------------------------
mean_score = df["Exam_Score"].mean()
median_score = df["Exam_Score"].median()
mode_score = df["Exam_Score"].mode()[0]

print("\nMean:", mean_score)
print("Median:", median_score)
print("Mode:", mode_score)

# -------------------------------
# 5. Measures of Dispersion
# -------------------------------
score_range = df["Exam_Score"].max() - df["Exam_Score"].min()
variance = df["Exam_Score"].var()
std_dev = df["Exam_Score"].std()

print("\nRange:", score_range)
print("Variance:", variance)
print("Standard Deviation:", std_dev)

# -------------------------------
# 6. Skewness & Kurtosis
# -------------------------------
skewness = stats.skew(df["Exam_Score"])
kurtosis = stats.kurtosis(df["Exam_Score"])

print("\nSkewness:", skewness)
print("Kurtosis:", kurtosis)

# -------------------------------
# 7. Correlation Analysis
# -------------------------------
correlation = df["Study_Hours"].corr(df["Exam_Score"])
print("\nCorrelation (Study Hours vs Exam Score):", correlation)

plt.figure()
plt.scatter(df["Study_Hours"], df["Exam_Score"])
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.show()

# -------------------------------
# 8. Linear Regression
# -------------------------------
slope, intercept, r, p, std_err = stats.linregress(
    df["Study_Hours"], df["Exam_Score"]
)

print("\nRegression Equation: Exam_Score =", slope, "* Study_Hours +", intercept)

y_pred = slope * df["Study_Hours"] + intercept

plt.figure()
plt.scatter(df["Study_Hours"], df["Exam_Score"])
plt.plot(df["Study_Hours"], y_pred)
plt.title("Linear Regression Model")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.show()

# -------------------------------
# 9. Probability
# -------------------------------
prob_above_80 = len(df[df["Exam_Score"] > 80]) / len(df)
print("\nProbability of scoring above 80:", prob_above_80)

# -------------------------------
# 10. Sampling & CLT
# -------------------------------
sample_means = []

for _ in range(1000):
    sample = df["Exam_Score"].sample(30)
    sample_means.append(sample.mean())

plt.figure()
plt.hist(sample_means, bins=20)
plt.title("Sampling Distribution of Mean")
plt.xlabel("Sample Mean")
plt.ylabel("Frequency")
plt.show()

# -------------------------------
# 11. Hypothesis Testing (t-test)
# H0: Mean Exam Score = 70
# -------------------------------
t_stat, p_value = stats.ttest_1samp(df["Exam_Score"], 70)

print("\nT-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

print("\n--- Project Completed Successfully ---")
