
import pandas as pd

# 1. Load the original dataset
file_path = "data/Real_estate_valuation.xlsx"
df = pd.read_excel(file_path)

print("Original dataset shape:", df.shape)

# 2. Define input features
features = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude"
]

# 3. Define prediction target
target = "Y house price of unit area"

# 4. Select only the required columns
cleaned_df = df[features + [target]].copy()

# 5. Check for missing values
print("\nMissing values:")
print(cleaned_df.isnull().sum())

# 6. Save the cleaned dataset
output_path = "data/cleaned_house_prices.csv"
cleaned_df.to_csv(output_path, index=False)

print("\nCleaned dataset shape:", cleaned_df.shape)
print("Cleaned dataset saved to:", output_path)

print("\nFirst five cleaned records:")
print(cleaned_df.head())
