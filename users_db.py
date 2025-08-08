import os
from app import db, app

# Delete existing database file
db_path = os.path.join(os.path.dirname(__file__), 'users.db')
if os.path.exists(db_path):
    os.remove(db_path)
    print("✅ Old database removed.")

# Recreate the database with new schema
with app.app_context():
    db.create_all()
    print("✅ New database created successfully.")
