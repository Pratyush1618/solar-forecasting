
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import sys

class SolarDatasetStub:
    def __init__(self, cleaned_csv, imf_csv, window_size=24, horizon=1):
        # Load GHI and weather features
        print(f"Loading {cleaned_csv}")
        df_clean = pd.read_csv(cleaned_csv, index_col=0, parse_dates=True)
        print("Cleaned Head:")
        print(df_clean.head())
        print("Cleaned Index:", df_clean.index.name)
        
        print(f"Loading {imf_csv}")
        df_imf = pd.read_csv(imf_csv, index_col=0, parse_dates=True)
        print("IMF Head:")
        print(df_imf.head())
        
        # Check alignment
        print("Indices match?", df_clean.index.equals(df_imf.index))
        
        # Physical features to include (multi-variate)
        weather_cols = ['Temperature', 'Relative Humidity', 'Pressure', 'Wind Speed', 'Dew Point']
        try:
            df_weather = df_clean[weather_cols]
        except KeyError as e:
            print(f"Error selecting weather cols: {e}")
            print("Available columns:", df_clean.columns)
            sys.exit(1)
        
        # Merge IMFs and weather
        # Note: df_clean[['GHI']] preserves index
        data = pd.concat([df_imf, df_weather, df_clean[['GHI']]], axis=1)
        
        print("Merged Data Head:")
        print(data.head())
        print("Merged Columns:", data.columns)
        
        # Target is GHI
        self.target = data['GHI'].values
        
        # Features are IMFs + weather
        feature_df = data.drop(columns=['GHI'])
        self.feature_names = list(feature_df.columns)
        self.features = feature_df.values 
        
        print("Feature Names:", self.feature_names)
        print("Feature Shape Raw:", self.features.shape)
        print("Target Shape:", self.target.shape)
        
        # Check for NaNs
        if np.isnan(self.features).any():
            print("WARNING: NaNs in features!")
        if np.isnan(self.target).any():
            print("WARNING: NaNs in target!")
            
        self.window_size = window_size
        self.horizon = horizon
        
        # Normalize features
        self.scaler = StandardScaler()
        self.features = self.scaler.fit_transform(self.features)
        
        # Normalize target
        self.target_mean = self.target.mean()
        self.target_std = self.target.std()
        print(f"Target Mean: {self.target_mean}, Std: {self.target_std}")
        
        self.target_norm = (self.target - self.target_mean) / self.target_std
        
        # Calculate Persistence MAE on Scaled Data
        targets = self.target_norm[window_size+horizon-1:]
        # Persistence: y_hat_t = y_{t-1}
        # Be careful: In getitem, y is at idx + window + horizon - 1
        # The previous value is at idx + window + horizon - 2
        # Which corresponds to array index -1 relative to the target index
        
        # Let's align exactly:
        # y[t] (target)
        # y[t-1] (persistence)
        
        pers = targets[:-1]
        actual = targets[1:]
        
        mae_norm = np.mean(np.abs(actual - pers))
        print(f"Normalized Persistence MAE (heuristic): {mae_norm}")
        print(f"Unnormalized Persistence MAE (heuristic): {mae_norm * self.target_std}")


if __name__ == "__main__":
    cleaned = r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting\data\cleaned\3179805_cleaned.csv"
    imf = r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting\data\decomposed\3179805_imfs.csv"
    SolarDatasetStub(cleaned, imf)
