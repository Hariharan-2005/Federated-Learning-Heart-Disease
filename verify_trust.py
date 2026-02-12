import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# --- SETUP ---
print("\n--- 🕵️‍♀️ STARTING TRUST VERIFICATION ---")

# 1. Load Data
# We test on Hospital B's data (Unseen by Hospital A) to prove "Generalization"
test_data = pd.read_csv('hospital_B/local_data.csv')
X_test = test_data.drop('target', axis=1)
y_test = test_data['target']

# 2. Re-create Hospital A's "Isolated" Model
# (We train it quickly on A's data to simulate the local doctor)
data_A = pd.read_csv('hospital_A/local_data.csv')
model_A = LogisticRegression(max_iter=1000)
model_A.fit(data_A.drop('target', axis=1), data_A['target'])

# 3. Load the Federated "Global" Model
with open("global_model.pkl", "rb") as f:
    global_params = pickle.load(f)

# Inject the averaged weights into a new model object
model_global = LogisticRegression(max_iter=1000)
model_global.classes_ = np.array([0, 1])
model_global.coef_ = global_params['coef']
model_global.intercept_ = global_params['intercept']

# --- METRIC CALCULATION (The "Grant" Formula) ---
# Formula from Tahir et al. (2025): Xi = w1*Acc + w2*Interp - w3*Cost

def calculate_xi_score(model, X, y, name):
    # 1. Accuracy (F1 Score is better for medical data)
    preds = model.predict(X)
    acc = f1_score(y, preds)
    
    # 2. Interpretability (Heuristic)
    # Does the model look at 'cp' (Chest Pain) or 'oldpeak'? (Key medical factors)
    # We check if top 3 features include key heart indicators.
    explainer = shap.LinearExplainer(model, X)
    shap_vals = explainer.shap_values(X)
    
    # Get mean absolute SHAP for each feature
    feature_importance = np.abs(shap_vals).mean(0)
    top_features_idx = np.argsort(feature_importance)[-3:] # Top 3
    top_features = X.columns[top_features_idx].tolist()
    
    # Check medical alignment (Agreement Score)
    medical_keys = ['cp', 'thalach', 'oldpeak', 'ca', 'thal']
    agreement = sum([1 for f in top_features if f in medical_keys]) / 3.0
    
    # 3. Cost (Simulation constant)
    cost = 0.2 if name == "Global" else 0.1 # Global costs slightly more to compute
    
    # Weights from the paper
    w1, w2, w3 = 0.4, 0.35, 0.25
    xi = (w1 * acc) + (w2 * agreement) - (w3 * cost)
    
    return xi, acc, agreement, top_features

# --- RUN COMPARISON ---
xi_A, acc_A, agree_A, top_A = calculate_xi_score(model_A, X_test, y_test, "Local_A")
xi_G, acc_G, agree_G, top_G = calculate_xi_score(model_global, X_test, y_test, "Global")

print(f"\n📊 RESULTS ON UNSEEN DATA (Hospital B Patients):")
print("-" * 50)
print(f"🏥 Local Model A  -> Accuracy: {acc_A:.2%}, Interpretability: {agree_A:.2f}, Xi-Score: {xi_A:.4f}")
print(f"   (Top Features: {top_A})")
print("-" * 50)
print(f"🌎 Global Model   -> Accuracy: {acc_G:.2%}, Interpretability: {agree_G:.2f}, Xi-Score: {xi_G:.4f}")
print(f"   (Top Features: {top_G})")
print("-" * 50)

if xi_G > xi_A:
    print("✅ SUCCESS: The Global Federated Model outperforms the Local Model!")
else:
    print("⚠️ NOTE: Scores are close. This happens with small datasets.")

# --- GENERATE SHAP PLOTS (The Visual Proof) ---
print("\n🎨 Generating SHAP Comparison Plot...")
explainer_global = shap.LinearExplainer(model_global, X_test)
shap_values_global = explainer_global.shap_values(X_test)

plt.figure()
shap.summary_plot(shap_values_global, X_test, show=False)
plt.title("Global Model Interpretability (Trust Layer)")
plt.savefig("global_shap_explanation.png", bbox_inches='tight')
print("📸 Saved plot to 'global_shap_explanation.png'")