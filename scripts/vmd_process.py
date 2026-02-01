import pandas as pd
import numpy as np
import os
from pathlib import Path
from vmdpy import VMD
import matplotlib.pyplot as plt

def apply_vmd(signal, K=5, alpha=2000, tau=0, DC=0, init=1, tol=1e-7):
    """
    Apply Variational Mode Decomposition to a signal.
    """
    # u: the collection of decomposed modes
    # u_hat: spectra of the modes
    # omega: estimated mode center-frequencies
    u, u_hat, omega = VMD(signal, alpha, tau, K, DC, init, tol)
    return u

def process_site_vmd(cleaned_csv_path, output_dir, K=5):
    """
    Reads a cleaned CSV, applies VMD to GHI, and saves the IMFs.
    """
    df = pd.read_csv(cleaned_csv_path, index_col='datetime', parse_dates=True)
    location_id = Path(cleaned_csv_path).stem.split('_')[0]
    
    print(f"Applying VMD to Location {location_id}...")
    
    # We apply VMD to the GHI signal
    ghi_signal = df['GHI'].values
    
    # Apply VMD
    imfs = apply_vmd(ghi_signal, K=K)
    
    # Create a DataFrame for IMFs
    imf_cols = [f'IMF{i+1}' for i in range(K)]
    imf_df = pd.DataFrame(imfs.T, index=df.index, columns=imf_cols)
    
    # Save the IMFs
    output_path = Path(output_dir) / f"{location_id}_imfs.csv"
    imf_df.to_csv(output_path)
    
    # Visualize the first week of decomposition
    visualize_decomposition(ghi_signal, imfs, location_id, output_dir)
    
    print(f"Successfully saved IMFs to {output_path}")
    return output_path

def visualize_decomposition(original, imfs, location_id, output_dir):
    K = imfs.shape[0]
    # plot first 48*7 points (1 week if 30min res, but let's check res)
    # The snippet showed 30min intervals (0, 1, 2... hours with 30min offset? Wait, let's check)
    # Row 4: 0,30, Row 5: 1,30. So it's hourly but at the 30min mark. 
    n_points = 24 * 7 # 1 week
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(K + 1, 1, 1)
    plt.plot(original[:n_points], label='Original GHI', color='black')
    plt.title(f"VMD Decomposition - Location {location_id}")
    plt.legend()
    
    colors = plt.cm.viridis(np.linspace(0, 1, K))
    for i in range(K):
        plt.subplot(K + 1, 1, i + 2)
        plt.plot(imfs[i, :n_points], label=f'IMF {i+1}', color=colors[i])
        plt.legend()
        
    plt.tight_layout()
    plt.savefig(Path(output_dir) / f"{location_id}_vmd_plot.png")
    plt.close()

def main():
    base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
    cleaned_dir = base_dir / "data" / "cleaned"
    output_dir = base_dir / "data" / "decomposed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all cleaned files
    cleaned_files = list(cleaned_dir.glob("*_cleaned.csv"))
    
    for f in cleaned_files:
        process_site_vmd(f, output_dir)

if __name__ == "__main__":
    main()
