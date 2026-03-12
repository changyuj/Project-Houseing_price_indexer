import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import sqlite3
import numpy as np
import pickle
# from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

def preprocess_logic(df):
    #current_year = 2026 
    current_year = datetime.now().year
    
    # 1. Calculate Age
    df['age'] = current_year - df['yearbuilt']
    
    # 2. Map Garage turn it into binary
    df['garage'] = df['garage'].map({'yes': 1, 'no': 0})
    
    # 3. Map condition 
    # Mapping strings to numbers so the model understands "Excellent" > "Poor"
    condition_map = {'excellent': 4, 'good': 3, 'fair': 2, 'poor': 1}
    df['condition'] = df['condition'].map(condition_map)
    
    return df
    
def train_house_model(db_name, model_file='house_model.pkl'):
    # 1. Load data from SQLite
    conn = sqlite3.connect(db_name)
    df = pd.read_sql_query("SELECT * FROM housing", conn)
    conn.close()
    
    # --- SOME THE ANALYSIS ---
    check_correlations(df)
    analyze_outliers(df) 
    # ------------------------------
    
    # 2. Apply cleaning/mapping
    df_cleaned = preprocess_logic(df)
    
    # 3. Handle Location
    # This creates location_downtown, location_suburban, etc.
    df_encoded = pd.get_dummies(df_cleaned, columns=['location'])
    
    # 4. Define numeric features
    features = ['area', 'bedrooms', 'bathrooms', 'floors', 'age', 'garage', 'condition']
    
    # Get the names of the new location columns
    loc_cols = [col for col in df_encoded.columns if col.startswith('location_')]
    
    X = df_encoded[features + loc_cols]
    y = df_encoded['price']
   
    """
    # swap out model
     model = LinearRegression()
    # print coef from linearRegression
    coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
    print(coef_df)
    """
    
    # 5. SWAP: Use RandomForestRegressor instead of LinearRegression
    # n_estimators=100 means it builds 100 different trees and averages them
    # random_state=42 ensures you get the same result every time you run it
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
    print("\nprinting what the model 'thinks' is important")
    print(feature_importance_df.sort_values(by='Importance', ascending=False))

    print("Random Forest Model trained successfully.")
    
    # Bundle the model and the column lists together to save the trained model
    model_data = {
        'model': model,
        'features': features,
        'loc_cols': loc_cols
    }
    
    # Save to a file
    with open(model_file, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to {model_file}")
    
    return model, features, loc_cols

def predict_value(model, features, loc_cols, input_dict):
    """
    input_dict: {area: 2000, bedroom: 3, ..., location: 'urban'}
    """
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_dict])
    
    # Apply the same age, garage, and condition logic
    input_df = preprocess_logic(input_df)
    
    # Handle Location Dummy Columns
    for col in loc_cols:
        # Check if the location in the column name matches the user input
        loc_name = col.split('_')[1]
        input_df[col] = 1 if input_dict['location'] == loc_name else 0
    
    # Ensure columns match training order exactly
    final_X = input_df[features + loc_cols]
    
    prediction = model.predict(final_X)
    return prediction[0]

def check_correlations(df):
    """Prints how strongly each feature relates to the price."""
    # First, apply mapping so strings become numbers
    temp_df = df.copy()
    condition_map = {'excellent': 4, 'good': 3, 'fair': 2, 'poor': 1}
    temp_df['condition'] = temp_df['condition'].map(condition_map)
    temp_df['garage'] = temp_df['garage'].map({'yes': 1, 'no': 0})
    
    # Calculate correlations specifically for 'price'
    # we only look at numeric columns
    correlations = temp_df.corr(numeric_only=True)['price'].sort_values(ascending=False)
    
    print("\n--- Price Correlation Analysis ---")
    print(correlations)
    print("----------------------------------\n")
    print(df.groupby('location')['price'].mean())
    print("----------------------------------\n")
    print("--- print heatmap ---")
    sns.heatmap(temp_df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.show()
    
def analyze_outliers(df):
    print("\n--- Outlier Investigation ---")
    
    # 1. Check average price per condition
    avg_price_condition = df.groupby('condition')['price'].mean().sort_values(ascending=False)
    print("Average Price by Condition:")
    print(avg_price_condition)
    
    # 2. Find the "Cheap Excellent" houses
    # Adjust the price threshold based on specific data
    mean_price = df['price'].mean()
    cheap_excellent = df[(df['condition'] == 'excellent') & (df['price'] < (mean_price * 0.7))]
    
    if not cheap_excellent.empty:
        print(f"\nFound {len(cheap_excellent)} 'Excellent' houses priced 30% below average:")
        print(cheap_excellent[['area', 'location', 'price', 'yearbuilt']])
    else:
        print("\nNo suspiciously cheap 'Excellent' houses found.")

    # 3. Check for "Expensive Poor/Fair" houses
    expensive_poor = df[(df['condition'].isin(['poor', 'fair'])) & (df['price'] > (mean_price * 1.5))]
    if not expensive_poor.empty:
        print(f"\nFound {len(expensive_poor)} 'Poor/Fair' houses priced 50% above average:")
        print(expensive_poor[['area', 'location', 'price', 'yearbuilt']])
        
def train_and_save_model(db_name, model_file='house_model.pkl'):
    # ... (all your existing training code)
    # model.fit(X, y)
    
    # Bundle the model and the column lists together
    model_data = {
        'model': model,
        'features': features,
        'loc_cols': loc_cols
    }
    
    # Save to a file
    with open(model_file, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to {model_file}")