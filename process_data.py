import pandas as pd
import os

def process_housing_data(file_path):
    # Read CSV file
    print(f"-- Loading {file_path} ---")
    df = pd.read_csv(file_path)

    # Clean column names by converting to lowercase names
    df.columns = df.columns.str.lower()

    # Identify string columns and lowercase the values
    df = df.apply(lambda x: x.str.lower() if x.dtype == "object" else x)

    # Check for and drop exact duplicates of rows 
    df = df.drop_duplicates()

    print("Cleanup complete.")
    return df
