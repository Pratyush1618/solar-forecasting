import torch
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from model import QuantileTFT
from train import SolarDataset

# Define Quantiles (Matches train.py)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def evaluate_model():
    base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
    data_dir = base_dir / "data"
    
    # Load site info
    with open(data_dir / "cleaned" / "master_metadata.json", 'r') as f:
        metadata = json.load(f)
    node_ids = sorted(metadata.keys())
    adj = np.load(data_dir / "graph" / "adj_matrix.npy")
    
    # Dataset
    site_id = node_ids[0]
    cleaned_csv = data_dir / "cleaned" / f"{site_id}_cleaned.csv"
    imf_csv = data_dir / "decomposed" / f"{site_id}_imfs.csv"
    dataset = SolarDataset(cleaned_csv, imf_csv)
    
    # Just take a slice for test (consistent with train.py)
    train_size = int(0.8 * len(dataset))
    test_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Load Model
    model = QuantileTFT(
        num_nodes=len(node_ids), 
        num_features=len(dataset.feature_names), 
        hidden_size=64, 
        adj_matrix=adj,
        quantiles=QUANTILES
    )
    model.load_state_dict(torch.load(base_dir / "models" / "vmd_stgnn_tft_best.pth"))
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x)
            all_preds.append(preds.numpy())
            all_targets.append(y.squeeze().numpy())
            
    all_preds = np.concatenate(all_preds, axis=0) # [N, 9]
    all_targets = np.concatenate(all_targets, axis=0) # [N]
    
    # Rescale to physical units
    all_preds = all_preds * dataset.target_std + dataset.target_mean
    all_targets = all_targets * dataset.target_std + dataset.target_mean
    
    # --- Metrics ---
    
    # 0. Persistence Baseline
    persistence_preds = np.roll(all_targets, 1)
    persistence_preds[0] = all_targets[0] 
    
    # 1. PICP (Coverage) for 10% - 90% Interval
    # Quantiles: 0.1 (idx 0) and 0.9 (idx 8)
    lower_bound = all_preds[:, 0]
    upper_bound = all_preds[:, 8]
    coverage = (all_targets >= lower_bound) & (all_targets <= upper_bound)
    picp = np.mean(coverage)
    
    # 2. PINAW (Sharpness) for 10% - 90% Interval
    pinaw = np.mean(upper_bound - lower_bound) / (all_targets.max() - all_targets.min())
    
    # 3. Forecast Skill Score (MAE vs Persistence)
    # Median is idx 4 (0.5)
    median_preds = all_preds[:, 4]
    model_mae = np.mean(np.abs(all_targets - median_preds))
    pers_mae = np.mean(np.abs(all_targets - persistence_preds))
    skill_score = 1 - (model_mae / pers_mae)
    
    # 4. Reliability (Calibration)
    observed_frequencies = []
    for i, q in enumerate(QUANTILES):
        obs_freq = np.mean(all_targets <= all_preds[:, i])
        observed_frequencies.append(obs_freq)
        
    print(f"Evaluation Results (Optimized):")
    print(f"PICP (Target: 0.80): {picp:.4f}")
    print(f"PINAW (Sharpness): {pinaw:.4f}")
    print(f"Persistence MAE: {pers_mae:.2f} W/m²")
    print(f"Model MAE (P50): {model_mae:.2f} W/m²")
    print(f"Skill Score: {skill_score:.4f} ({skill_score*100:.1f}% improvement over Persistence)")
    print(f"Calibration (Observed Frequencies): {[f'{x:.2f}' for x in observed_frequencies]}")
    
    # Save Results
    results = {
        "PICP": float(picp),
        "PINAW": float(pinaw),
        "SkillScore": float(skill_score),
        "ModelMAE_W_m2": float(model_mae),
        "PersistenceMAE_W_m2": float(pers_mae),
        "ObservedQuantiles": observed_frequencies,
        "TheoreticalQuantiles": QUANTILES
    }
    with open(base_dir / "data" / "evaluation_results_optimized.json", 'w') as f:
        json.dump(results, f, indent=4)
        
    # --- Visualization ---
    visualize_forecast(all_targets, all_preds, base_dir)
    plot_reliability_diagram(QUANTILES, observed_frequencies, base_dir)

def visualize_forecast(targets, preds, output_dir):
    # Plot 4 or 5 days
    n_hours = 24 * 5
    t = range(n_hours)
    
    plt.figure(figsize=(15, 7))
    plt.plot(t, targets[:n_hours], label='Actual GHI', color='black', linewidth=2)
    plt.plot(t, preds[:n_hours, 4], label='P50 (Median)', color='blue', linestyle='--') # Index 4 is P50
    
    # Uncertainty band (P10 - P90)
    plt.fill_between(t, preds[:n_hours, 0], preds[:n_hours, 8], 
                     color='blue', alpha=0.2, label='P10-P90 Uncertainty Band')
    
    plt.title("VMD-STGNN-QuantileTFT Probabilistic Solar Forecast (Uncertainty Quantified)")
    plt.xlabel("Hours in Test Set")
    plt.ylabel("GHI (W/m²)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = output_dir / "data" / "probabilistic_forecast.png"
    plt.savefig(plot_path)
    print(f"Forecast plot saved to {plot_path}")
    plt.close()

def plot_reliability_diagram(theoretical, observed, output_dir):
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], 'k--', label="Perfect Calibration")
    plt.plot(theoretical, observed, 'o-', color='purple', linewidth=2, label="VMD-STGNN-QuantileTFT")
    
    plt.title("Reliability Diagram (Calibration Plot)")
    plt.xlabel("Theoretical Quantile Level")
    plt.ylabel("Observed Quantile Frequency")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    plot_path = output_dir / "data" / "reliability_diagram.png"
    plt.savefig(plot_path)
    print(f"Reliability Diagram saved to {plot_path}")
    plt.close()

if __name__ == "__main__":
    evaluate_model()
