import pandas as pd
import numpy as np
import os

# 1. Setup: Create the directories (The "Silos")
hospitals = ['hospital_A', 'hospital_B', 'hospital_C']
for h in hospitals:
    os.makedirs(h, exist_ok=True)
    print(f"📁 Created folder: {h}")

# 2. Input: Load your clean data
if not os.path.exists('heart.csv'):
    print("❌ Error: 'heart.csv' not found. Make sure you ran clean_data.py first!")
else:
    data = pd.read_csv('heart.csv')
    
    # Shuffle the data so it's random
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    total_records = len(data)
    
    # 3. Process: Split into 3 parts (30%, 30%, 40%)
    # Hospital A (e.g., City Hospital)
    split_1 = int(total_records * 0.3)
    data_A = data.iloc[:split_1]
    
    # Hospital B (e.g., Rural Clinic)
    split_2 = int(total_records * 0.6)
    data_B = data.iloc[split_1:split_2]
    
    # Hospital C (e.g., Specialized Center)
    data_C = data.iloc[split_2:]
    
    # 4. Output: Save strictly to separate folders
    data_A.to_csv('hospital_A/local_data.csv', index=False)
    data_B.to_csv('hospital_B/local_data.csv', index=False)
    data_C.to_csv('hospital_C/local_data.csv', index=False)
    
    print("\n✅ SUCCESS: Federated Environment Created!")
    print(f"   🏥 Hospital A: {len(data_A)} patients (Saved in hospital_A/)")
    print(f"   🏥 Hospital B: {len(data_B)} patients (Saved in hospital_B/)")
    print(f"   🏥 Hospital C: {len(data_C)} patients (Saved in hospital_C/)")
    print("\n👉 You can now open these folders to verify the data is separated.")