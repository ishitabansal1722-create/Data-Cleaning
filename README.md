# Data-Cleaning
Titanic Data Preprocessing Script
This script performs essential Exploratory Data Analysis (EDA) and Data Cleaning on the classic Titanic dataset to prepare it for machine learning models.
🛠 Features & Workflow
The pipeline follows a standard data science preprocessing flow:
Data Inspection: Loads the dataset and checks for structural integrity, data types, and null counts.
Missing Value Imputation: * Fills missing Age values with the mean.
Fills missing Embarked values with the mode.
Drops the Cabin column due to high sparsity.
Categorical Encoding: Converts Sex and Embarked into numerical format using Label Encoding.
Feature Scaling: Standardizes Age and Fare using StandardScaler to ensure features have a mean of 0 and variance of 1.
Outlier Removal: Uses the Interquartile Range (IQR) method to detect and remove extreme outliers in the Fare column.
