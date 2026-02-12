import pandas as pd
import numpy as np
import os

# 1. SETUP: Define column names (since the raw file has none)
columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", 
    "restecg", "thalach", "exang", "oldpeak", 
    "slope", "ca", "thal", "target"
]

# 2. INPUT: Check for the raw file
# Make sure your file is named exactly 'processed.cleveland.data'
raw_filename = "processed.cleveland.data" 

if not os.path.exists(raw_filename):
    print(f"❌ Error: I cannot find '{raw_filename}' in this folder.")
    print("👉 Please rename your file to 'processed.cleveland.data'")
else:
    # 3. PROCESS: Load and Clean
    # The raw data uses '?' for missing values, so we handle that
    data = pd.read_csv(raw_filename, names=columns, na_values="?")
    
    # Drop rows with missing values (only ~6 rows are missing data)
    data = data.dropna()
    
    # Convert Target to Binary (0 = Healthy, 1-4 = Sick)
    data['target'] = data['target'].apply(lambda x: 1 if x > 0 else 0)
    
    # 4. OUTPUT: Save as 'heart.csv'
    data.to_csv("heart.csv", index=False)
    
    print(f"✅ Success! Generated 'heart.csv' with {len(data)} rows.")
    print("🚀 You are ready for Phase 1 (Hospital Splitting).")