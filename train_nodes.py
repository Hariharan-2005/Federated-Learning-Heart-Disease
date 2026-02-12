import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# --- CONFIGURATION ---
# 1. The "Secret Key" (In real life, this is securely shared between hospitals)
# AES-GCM requires a 256-bit key (32 bytes)
SECRET_KEY = AESGCM.generate_key(bit_length=256)

# Save the key so the Server can decrypt later (Simulating secure key exchange)
with open("secret.key", "wb") as f:
    f.write(SECRET_KEY)
print(f"🔑 Secret Key Generated & Saved.")

def train_and_encrypt(hospital_name):
    print(f"\n--- 🏥 Processing {hospital_name} ---")
    
    # 1. Load Local Data
    file_path = f"{hospital_name}/local_data.csv"
    if not os.path.exists(file_path):
        print(f"❌ Error: {file_path} not found.")
        return

    df = pd.read_csv(file_path)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 2. Train Local Model (Standard Logistic Regression)
    # We use Logistic Regression because its weights are easy to average
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    
    # 3. Extract Weights (This is the "Intelligence")
    # We don't send the data; we send the weights (coef_) and bias (intercept_)
    model_weights = {
        "coef": model.coef_,
        "intercept": model.intercept_,
        "classes": model.classes_
    }
    
    print(f"✅ Training Complete. Accuracy on local data: {model.score(X, y):.2f}")
    
    # 4. ENCRYPTION (The Grant-Worthy Step)
    # Serialize the weights to bytes
    data_bytes = pickle.dumps(model_weights)
    
    # AES-GCM needs a 'nonce' (random number used once)
    aesgcm = AESGCM(SECRET_KEY)
    nonce = os.urandom(12)
    
    # Encrypt!
    encrypted_data = aesgcm.encrypt(nonce, data_bytes, None)
    
    # 5. Save the "Secure Packet"
    # We save both the nonce and the encrypted data so the server can decrypt
    packet = {"nonce": nonce, "ciphertext": encrypted_data}
    
    output_file = f"{hospital_name}/encrypted_model.pkg"
    with open(output_file, "wb") as f:
        pickle.dump(packet, f)
        
    print(f"🔒 Encrypted weights saved to: {output_file}")

# --- RUN THE LOOP ---
hospitals = ['hospital_A', 'hospital_B', 'hospital_C']
for h in hospitals:
    train_and_encrypt(h)

print("\n🚀 PHASE 2 COMPLETE: All hospitals have trained and encrypted their models.")