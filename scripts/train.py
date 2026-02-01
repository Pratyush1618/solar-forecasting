import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import json
from model import QuantileTFT, pinball_loss
from sklearn.preprocessing import StandardScaler

# Define Quantiles for Probabilistic Forecasting
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

class SolarDataset(Dataset):
    def __init__(self, cleaned_csv, imf_csv, window_size=24, horizon=1):
        # Load GHI and weather features
        df_clean = pd.read_csv(cleaned_csv, index_col=0, parse_dates=True)
        df_imf = pd.read_csv(imf_csv, index_col=0, parse_dates=True)
        
        # Physical features to include (multi-variate)
        weather_cols = ['Temperature', 'Relative Humidity', 'Pressure', 'Wind Speed', 'Dew Point']
        df_weather = df_clean[weather_cols]
        
        # Merge IMFs and weather
        data = pd.concat([df_imf, df_weather, df_clean[['GHI']]], axis=1)
        
        # Target is GHI
        self.target = data['GHI'].values
        
        # Features are IMFs + weather
        feature_df = data.drop(columns=['GHI'])
        self.feature_names = list(feature_df.columns)
        self.features = feature_df.values 
        
        self.window_size = window_size
        self.horizon = horizon
        
        # Normalize features
        self.scaler = StandardScaler()
        self.features = self.scaler.fit_transform(self.features)
        
        # Normalize target
        self.target_mean = self.target.mean()
        self.target_std = self.target.std()
        self.target = (self.target - self.target_mean) / self.target_std

    def __len__(self):
        return len(self.features) - self.window_size - self.horizon + 1

    def __getitem__(self, idx):
        x = self.features[idx : idx + self.window_size]
        y = self.target[idx + self.window_size + self.horizon - 1]
        
        x = torch.FloatTensor(x).unsqueeze(1) # [window, 1_node, num_features]
        y = torch.FloatTensor([y])
        return x, y

def train_model():
    base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
    data_dir = base_dir / "data"
    
    with open(data_dir / "cleaned" / "master_metadata.json", 'r') as f:
        metadata = json.load(f)
    node_ids = sorted(metadata.keys())
    adj = np.load(data_dir / "graph" / "adj_matrix.npy")
    
    site_id = node_ids[0]
    cleaned_csv = data_dir / "cleaned" / f"{site_id}_cleaned.csv"
    imf_csv = data_dir / "decomposed" / f"{site_id}_imfs.csv"
    
    dataset = SolarDataset(cleaned_csv, imf_csv)
    num_features = len(dataset.feature_names)
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Initialize Optimized Model
    model = QuantileTFT(
        num_nodes=len(node_ids), 
        num_features=num_features, 
        hidden_size=64, 
        adj_matrix=adj,
        dropout=0.2,
        quantiles=QUANTILES
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    print(f"Starting optimized training with {num_features} features and {len(QUANTILES)} quantiles...", flush=True)
    num_epochs = 30
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            preds = model(x)
            loss = pinball_loss(preds, y.squeeze(), quantiles=QUANTILES)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in test_loader:
                preds = model(x)
                loss = pinball_loss(preds, y.squeeze(), quantiles=QUANTILES)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(test_loader)
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), base_dir / "models" / "vmd_stgnn_tft_best.pth")
            
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss/len(train_loader):.4f} - Val Loss: {avg_val_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}", flush=True)
        
    print(f"Model saved to models/vmd_stgnn_tft_best.pth")

if __name__ == "__main__":
    train_model()
