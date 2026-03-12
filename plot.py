import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import sqlite3

# Pull the data from your SQL database
conn = sqlite3.connect('real_estate.db')
df = pd.read_sql_query("SELECT sqft, price FROM listings", conn)

# Create the plot
plt.figure(figsize=(10, 6))
sns.regplot(x='sqft', y='price', data=df, scatter_kws={'s':100}, line_kws={'color':'red'})

plt.title('House Price vs. Square Footage')
plt.xlabel('Square Feet (Size)')
plt.ylabel('Price (USD)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()