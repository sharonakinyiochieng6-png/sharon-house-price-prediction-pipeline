
import pandas as pd

# Load the Excel dataset
file_path = "data/Real_estate_valuation.xlsx"
df = pd.read_excel(file_path)

# Display dataset information
print("DATASET INSPECTION")
print("------------------")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())
