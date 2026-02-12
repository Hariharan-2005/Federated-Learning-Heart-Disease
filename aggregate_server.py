import pickle
import os
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# --- SETUP ---
# 1. Load the Secret Key (Simulating the Server having the key)
if not os.path.exists("secret.key"):
    print("❌ Error: Secret key not found. Run train_nodes.py first.")
    exit()

with open("secret.key", "rb") as f:
    SECRET_KEY = f.read()

aesgcm = AESGCM(SECRET_KEY)

def decrypt_packet(hospital_name):
    """
    Reads an encrypted package, decrypts it, and returns the model weights.
    """
    file_path = f"{hospital_name}/encrypted_model.pkg"
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: No packet found for {hospital_name}")
        return None

    # 1. Load the Encrypted Packet
    with open(file_path, "rb") as f:
        packet = pickle.load(f)
    
    nonce = packet['nonce']
    ciphertext = packet['ciphertext']
    
    # 2. DECRYPT (The Secure Step)
    try:
        decrypted_bytes = aesgcm.decrypt(nonce, ciphertext, None)
        model_weights = pickle.loads(decrypted_bytes)
        print(f"🔓 Decrypted packet from: {hospital_name}")
        return model_weights
    except Exception as e:
        print(f"❌ Decryption Failed for {hospital_name}: {e}")
        return None

# --- MAIN AGGREGATION LOOP ---
print("\n--- ☁️ STARTING FEDERATED AGGREGATION ---")

hospitals = ['hospital_A', 'hospital_B', 'hospital_C']
all_weights = []
all_intercepts = []

# 1. Collect & Decrypt Updates
for h in hospitals:
    weights = decrypt_packet(h)
    if weights:
        all_weights.append(weights['coef'])
        all_intercepts.append(weights['intercept'])

# 2. Federated Averaging (FedAvg Algorithm)
# The Global Model is the AVERAGE of all local knowledge
if all_weights:
    global_coef = np.mean(all_weights, axis=0)
    global_intercept = np.mean(all_intercepts, axis=0)
    
    # 3. Save the Global Model
    # We save it in a dictionary format ready for testing
    global_model = {
        "coef": global_coef,
        "intercept": global_intercept,
        "classes": [0, 1] # Assuming binary classification (Healthy vs Sick)
    }
    
    with open("global_model.pkl", "wb") as f:
        pickle.dump(global_model, f)
        
    print("\n✅ AGGREGATION COMPLETE!")
    print(f"   Integrated knowledge from {len(all_weights)} hospitals.")
    print("   🌎 Global Model saved as: 'global_model.pkl'")
else:
    print("❌ No models were successfully decrypted.")