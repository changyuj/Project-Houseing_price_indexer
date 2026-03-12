import os
import pickle
from process_data import process_housing_data
from SQL_DB import save_to_db
from ML import train_house_model, predict_value, train_and_save_model

def get_user_input():
    print("\n--- House Price Predictor ---")
    print("Enter the details of the house (or type 'quit' to exit)")
    
    try:
        # Numeric Inputs
        area = input("Square Footage (e.g., 2500): ")
        if area.lower() == 'quit': return None
        
        bedroom = int(input("Number of Bedrooms: "))
        bathroom = int(input("Number of Bathrooms: "))
        floors = int(input("Number of Floors: "))
        yearbuilt = int(input("Year Built (e.g., 2010): "))
        
        # Categorical Inputs
        location = input("Location (downtown, suburban, urban, rural): ").strip().lower()
        garage = input("Garage (yes/no): ").strip().lower()
        condition = input("Condition (excellent, good, fair, poor): ").strip().lower()
        
        return {
            'area': float(area),
            'bedrooms': bedroom,
            'bathrooms': bathroom,
            'floors': floors,
            'yearbuilt': yearbuilt,
            'location': location,
            'garage': garage,
            'condition': condition
        }
    except ValueError:
        print("\n!! Error: Please enter numbers for area, beds, baths, floors, and year. !!")
        return get_user_input()

def run_pipeline():
    MODEL_PATH = 'house_model.pkl'
    
    # Check if we have a saved model
    if os.path.exists(MODEL_PATH):
        print("Loading saved model...")
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
            model = data['model']
            features = data['features']
            loc_cols = data['loc_cols']
    else:
        print("No saved model found. Training new model...")        
            
        #Define settings
        INPUT_FILE = 'HousePricePredictionDataset.csv'
        DB_NAME = 'real_estate.db'
        TABLE_NAME = 'housing'
        
        # Step 1: Clean
        clean_df = process_housing_data(INPUT_FILE)
        
        # Step 2: Save
        save_to_db(clean_df, DB_NAME, TABLE_NAME)
        
        print("--- Pipeline finished successfully ---")
        print(clean_df.head())
        
        # Step 3: Train
        model, features, loc_cols = train_house_model('real_estate.db')
    
    # Step 4: Predict Example
    new_house = {
        'area': 2292,
        'bedrooms': 3,
        'bathrooms': 2,
        'floors': 2,
        'yearbuilt': 2013,
        'garage': 'yes',
        'condition': 'good',
        'location': 'suburban'
    }
    
    estimated_price = predict_value(model, features, loc_cols, new_house)
    print(f"\nExample house:\nArea: {new_house['area']} sqft\nNumber of Bedrooms: {new_house['bedrooms']}\nNumber of Bathrooms: {new_house['bathrooms']}")
    print(f"Number of Floors: {new_house['floors']}\nYear built: {new_house['yearbuilt']}\nNumber of Garage: {new_house['garage']}")
    print(f"Condition of the House: {new_house['condition']}\nHouse location: {new_house['location']}")
    print(f"\n✅Estimated Market Value: ${estimated_price:,.2f}")
    print("--------------------------------------")
   # except ValueError:
    #    print("❌ Error: Please enter valid numbers.")

    while True:
        house_data = get_user_input()
        if house_data is None:
            print("Goodbye!")
            break
            
        prediction = predict_value(model, features, loc_cols, house_data)
        
        print("\n" + "="*30)
        print(f"ESTIMATED VALUE: ${prediction:,.2f}")
        print("="*30)

if __name__ == "__main__":
    run_pipeline()
    
    
    
    
    
    
    
    
'''
# 4. Predict: Price of a 2000sqft house, 2 years old, with a garden
prediction = model.predict([[2000, 2, 1]])
print(f"Predicted House Value: ${prediction[0]:,.2f}")

def predict_my_house():
    print("--- 🏠 Real Estate Valuation Tool ---")
    try:
        # Taking user input
        sqft = float(input("Enter square footage: "))
        age = float(input("Enter age of the house (years): "))
        garden = int(input("Has garden? (1 for Yes, 0 for No): "))

        # Formatting input for the model
        user_data = [[sqft, age, garden]]
        
        # Generating prediction
        price = model.predict(user_data)[0]

        print(f"\n✅ Estimated Market Value: ${price:,.2f}")
        print("--------------------------------------")
    except ValueError:
        print("❌ Error: Please enter valid numbers.")

# Run the function
predict_my_house()
'''