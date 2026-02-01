"""
Multi-Horizon Solar Forecasting
Extends the 1-hour-ahead model to predict up to 24 hours ahead
"""

import numpy as np
import torch
import pandas as pd
from typing import List, Tuple
import warnings

class MultiHorizonForecaster:
    """
    Extends single-step (1-hour) forecasting to multi-step (24-hour) forecasting
    using iterative prediction approach
    """
    
    def __init__(self, base_model, device='cpu'):
        """
        Args:
            base_model: Trained QuantileTFT model (1-hour ahead)
            device: torch device (cpu or cuda)
        """
        self.model = base_model
        self.device = device
    
    def predict_multi_horizon(
        self, 
        features_list: List[np.ndarray],
        target_means: List[float],
        target_stds: List[float],
        horizon: int = 24
    ) -> Tuple[np.ndarray, dict]:
        """
        Predict GHI for multiple hours ahead for ALL sites
        
        Args:
            features_list: List of [24 time steps × 10 features] for each site
            target_means: Means for denormalization
            target_stds: Stds for denormalization
            horizon: Number of hours to forecast (1-24)
        
        Returns:
            predictions: Array of shape [num_sites, horizon, 9 quantiles]
            metadata: Dictionary with uncertainty estimates
        """
        if horizon < 1 or horizon > 168:
            raise ValueError("Horizon must be between 1 and 168 hours")
            
        num_sites = len(features_list)
        predictions = [[] for _ in range(num_sites)]
        current_features = [f.copy() for f in features_list]
        
        metadata = {
            'horizon': horizon,
            'method': 'iterative_batch',
            'warnings': []
        }
        
        for h in range(1, horizon + 1):
            # Prepare batch input for all sites
            # x shape: [1, 24, num_sites, 10]
            site_windows = []
            for i in range(num_sites):
                window = current_features[i][-24:]
                site_windows.append(window)
            
            # Stack: [num_sites, 24, 10] -> [1, 24, num_sites, 10]
            x = torch.FloatTensor(np.array(site_windows)).unsqueeze(0)
            x = x.permute(0, 2, 1, 3) 
            x = x.to(self.device)
            
            # Predict
            with torch.no_grad():
                preds = self.model(x).cpu().numpy()[0] # [num_sites, 9]
                
            # Update and store for each site
            for i in range(num_sites):
                # Denormalize
                p_real = preds[i] * target_stds[i] + target_means[i]
                p_real = np.maximum(p_real, 0)
                predictions[i].append(p_real)
                
                # Update features for next step (recursive)
                new_row = current_features[i][-1].copy()
                pred_median = p_real[4]
                
                # Scale VMD components
                last_vmd_sum = current_features[i][-1, :5].sum()
                if last_vmd_sum > 0:
                    scale = pred_median / (last_vmd_sum + 1e-6)
                    new_row[:5] = current_features[i][-1, :5] * scale
                
                current_features[i] = np.vstack([current_features[i], new_row])
                
        # Format as [num_sites, horizon, 9]
        all_preds = np.array(predictions)
        return all_preds, metadata
    
    def predict_with_confidence_decay(
        self,
        features: np.ndarray,
        target_mean: float,
        target_std: float,
        horizon: int = 24
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with automatic confidence decay for longer horizons
        
        Returns:
            predictions: [horizon × 9 quantiles]
            confidence_weights: [horizon] - weight for each hour (1.0 to 0.3)
        """
        
        predictions, metadata = self.predict_multi_horizon(
            features, target_mean, target_std, horizon
        )
        
        # Calculate confidence decay
        # Hour 1: 100% confidence, Hour 24: 30% confidence (linear decay)
        confidence_weights = np.linspace(1.0, 0.3, horizon)
        
        return predictions, confidence_weights


def run_24hour_forecast_example():
    """
    Example usage of multi-horizon forecasting
    """
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    
    from model import QuantileTFT
    from vmd_process import apply_vmd
    
    print("=" * 60)
    print("24-HOUR MULTI-HORIZON SOLAR FORECASTING")
    print("=" * 60)
    
    # Load model (example - adjust path as needed)
    try:
        # Create adjacency matrix for single site
        adj_matrix = torch.FloatTensor([[1.0]])
        
        model = QuantileTFT(
            num_nodes=1,
            num_features=10,
            hidden_size=64,
            adj_matrix=adj_matrix,
            dropout=0.1,
            quantiles=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        
        # Try to load trained weights
        try:
            model.load_state_dict(
                torch.load('models/vmd_stgnn_tft_best.pth', map_location='cpu')
            )
            print("SUCCESS: Model loaded successfully")
        except:
            print("WARNING: Could not load weights, using untrained model for demo")
        
    except Exception as e:
        print(f"WARNING: Could not initialize model: {e}")
        print("Using simplified model for demonstration")
        adj_matrix = torch.FloatTensor([[1.0]])
        model = QuantileTFT(1, 10, 64, adj_matrix)
    
    # Create forecaster
    forecaster = MultiHorizonForecaster(model, device='cpu')
    
    # Generate dummy data (replace with real data)
    print("\nGenerating example data...")
    
    # Simulate 24 hours of GHI
    hours = np.arange(24)
    ghi_pattern = 600 * np.sin((hours - 6) * np.pi / 12) ** 2  # Sunrise at 6am
    ghi_pattern = np.maximum(ghi_pattern, 0)
    
    # Add some noise
    ghi_noisy = ghi_pattern + np.random.randn(24) * 20
    
    # Run VMD decomposition
    print("Running VMD decomposition...")
    imfs = apply_vmd(ghi_noisy, K=5, alpha=2000)
    
    # Weather features (simulated)
    weather = np.random.randn(24, 5) * 0.1  # Small variations
    
    # Combine
    features = np.concatenate([imfs.T, weather], axis=1)  # [24, 10]
    
    # Normalize (simplified)
    features_mean = features.mean(axis=0)
    features_std = features.std(axis=0) + 1e-6
    features_norm = (features - features_mean) / features_std
    
    target_mean = ghi_noisy.mean()
    target_std = ghi_noisy.std() + 1e-6
    
    # Run 24-hour forecast
    print("\nRunning 24-hour forecast...")
    print("-" * 60)
    
    predictions, metadata = forecaster.predict_multi_horizon(
        features_norm,
        target_mean,
        target_std,
        horizon=24
    )
    
    # Display results
    print("\nFORECAST RESULTS:")
    print("=" * 60)
    print(f"{'Hour':>6} {'P10':>8} {'P50':>8} {'P90':>8} {'Range':>8} {'Conf':>6}")
    print("-" * 60)
    
    confidence_weights = np.linspace(1.0, 0.3, 24)
    
    for h in range(24):
        p10, p50, p90 = predictions[h, 0], predictions[h, 4], predictions[h, 8]
        pred_range = p90 - p10
        conf = confidence_weights[h]
        
        print(f"  +{h+1:2d}h  {p10:7.1f}  {p50:7.1f}  {p90:7.1f}  {pred_range:7.1f}  {conf:5.1%}")
    
    # Metadata
    print("\nFORECAST METADATA:")
    print("-" * 60)
    print(f"Method: {metadata['method']}")
    print(f"Mean uncertainty: {metadata['mean_uncertainty']:.1f} W/m^2")
    print(f"Max uncertainty: {metadata['max_uncertainty']:.1f} W/m^2")
    print(f"Uncertainty growth: {metadata['uncertainty_increase_factor']:.2f}x")
    
    if metadata['warnings']:
        print(f"\nWARNINGS ({len(metadata['warnings'])}):")
        for warning in metadata['warnings'][:5]:  # Show first 5
            print(f"  - {warning}")
    
    print("\n" + "=" * 60)
    print("SUCCESS: 24-hour forecast complete!")
    print("=" * 60)
    
    return predictions, metadata


if __name__ == "__main__":
    predictions, metadata = run_24hour_forecast_example()
