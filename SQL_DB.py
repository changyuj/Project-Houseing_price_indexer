import sqlite3

def save_to_db(df, db_name, table_name):
    """Saves the provided DataFrame to a SQLite database."""
    try:
        conn = sqlite3.connect(db_name)
        # Use if_exists='replace' to overwrite, or 'append' to add to it
        df.to_sql(table_name, conn, if_exists='replace', index=False)
        conn.commit()
        print(f"Successfully saved to {db_name} in table '{table_name}'.")
    except Exception as e:
        print(f"Error saving to database: {e}")
    finally:
        conn.close()