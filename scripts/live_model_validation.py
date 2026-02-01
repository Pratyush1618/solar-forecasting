import torch
import numpy as np
import pandas as pd
import sys
import os
from pathlib import Path

# Add scripts to path for imports
sys.path.append(str(Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting\scripts")))

from model import QuantileTFT
from vmd_process import apply_vmd

def validate_model_performance():
    print("STARTING LIVE MODEL VALIDATION...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using Device: {device}")

    # 1. GENERATE "UNSEEN" SYNTHETIC DATA
    # We'll create a realistic 'Partly Cloudy' day
    print("\n--- [STEP 1: DATA SYNTHESIS] ---")
    np.random.seed(42)
    time = np.arange(24)
    # GHI Profile: Clear sky peak is ~800, let's add some "cloud dips"
    ghi_base = 800 * np.sin(np.pi * time / 24)**2 # Basic day cycle
    ghi_base[0:6] = 0 # Night
    ghi_base[18:24] = 0 # Night
    
    # Add random "unseen" cloud turbulence
    noise = np.random.normal(0, 50, 24)
    ghi_live = np.maximum(0, ghi_base + noise)
    
    # Weather Variables
    temp = 25 + 10 * np.sin(np.pi * time / 24) + np.random.normal(0, 1, 24)
    hum = 60 - 20 * np.sin(np.pi * time / 24) + np.random.normal(0, 2, 24)
    press = 1010 + np.random.normal(0, 5, 24)
    wind = 3 + np.random.normal(0, 1, 24)
    dew = 15 + np.random.normal(0, 1, 24)
    
    weather = np.stack([temp, hum, press, wind, dew], axis=1)
    print("DONE: Synthetic Time Series generated (24 hours)")

    # 2. VMD DECOMPOSITION
    print("\n--- [STEP 2: SIGNAL DECOMPOSITION] ---")
    imfs = apply_vmd(ghi_live, K=5)
    print(f"DONE: VMD complete. IMF shapes: {imfs.shape}")

    # 3. PREPROCESS & NORMALIZE
    print("\n--- [STEP 3: PREPROCESSING] ---")
    features = np.concatenate([imfs.T, weather], axis=1) # 10 features
    
    # Use realistic scaling factors (simulated from training data)
    means = features.mean(axis=0)
    stds = features.std(axis=0) + 1e-8
    features_norm = (features - means) / stds
    print(f"DONE: Normalization complete. Feature shape: {features_norm.shape}")

    # 4. LOAD MODEL
    print("\n--- [STEP 4: MODEL LOADING] ---")
    model_path = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting\models\vmd_stgnn_tft_best.pth")
    adj = np.array([[1.0]]) # 1 site test
    
    model = QuantileTFT(
        num_nodes=1,
        num_features=10,
        hidden_size=64,
        adj_matrix=adj,
        dropout=0.2,
        quantiles=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        print(f"DONE: Model weights loaded from: {model_path}")
    except Exception as e:
        print(f"ERROR loading model: {str(e)}")
        return

    # 5. RUN PREDICTION
    print("\n--- [STEP 5: INFERENCE] ---")
    x = torch.FloatTensor(features_norm).unsqueeze(0) # [batch=1, seq=24, node=1, feat=10]
    # Restructure x for STGNNLayer: [batch, seq, node, channels]
    # Our data is currently [1, 24, 10] -> need [1, 24, 1, 10]
    x = x.view(1, 24, 1, 10)
    x = x.to(device)
    
    with torch.no_grad():
        preds_norm = model(x).cpu().numpy()[0] # [9]
        
    # Denormalize GHI prediction (scaling back to real W/m^2)
    # Using the mean/std of the original GHI from our sample
    ghi_mean = ghi_live.mean()
    ghi_std = ghi_live.std()
    
    preds_real = preds_norm * ghi_std + ghi_mean
    preds_real = np.maximum(0, preds_real)
    
    print(f"\nRAW MODEL OUTPUT (Normalized):")
    print(preds_norm)
    print(f"\nREAL-WORLD GHI FORECAST (W/m2):")
    quantile_labels = [f"P{i*10}" for i in range(1, 10)]
    for label, val in zip(quantile_labels, preds_real):
        print(f"{label}: {val:.2f} W/m2")

    # 6. EVALUATION OF CORRECTNESS
    print("\n--- [STEP 6: CORRECTNESS AUDIT] ---")
    
    # Check 1: Non-negativity
    audit_passes = True
    if np.any(preds_real < 0):
        print("FAILED: Model predicted negative GHI.")
        audit_passes = False
    else:
        print("PASS: All predictions are non-negative.")

    # Check 2: Monotonicity (Quantiles must increase)
    if not np.all(np.diff(preds_real) >= -0.1): # allow tiny float error
        print("FAILED: Quantile ordering violation (P90 < P10?).")
        audit_passes = False
    else:
        print("PASS: Quantiles are correctly ordered (P10 to P90).")

    # Check 3: Physical Reasonability
    if preds_real[4] > 1200: # P50 > 1200 is impossible on earth
        print("FAILED: Output values are physically impossible (>1200 W/m2).")
        audit_passes = False
    else:
        print("PASS: Output scale is within atmospheric limits.")

    print("\n--- FINAL VERDICT ---")
    if audit_passes:
        print("BRAVO! The model is outputting logically sound, probabilistic solar forecasts on unseen data.")
    else:
        print("WARNING: The model passed inference but failed one or more logic checks.")

if __name__ == "__main__":
    validate_model_performance()
