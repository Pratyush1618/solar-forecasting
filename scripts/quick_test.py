"""
Quick test for genuine predictions at Mohali and Bangalore
"""
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.append(os.getcwd())
sys.path.append(str(Path(os.getcwd()) / 'scripts'))

from app_enhanced import UserFriendlySolarPredictor

def test_genuine_predictions():
    print("=" * 60)
    print("GENUINE SOLAR PREDICTION TEST")
    print("Mohali & Bangalore - 4 Hour Horizon")
    print("=" * 60)
    
    # Locations
    locations = {
        "Mohali, Punjab": {"lat": 30.69, "lon": 76.70, "utc_offset": 5.5},
        "Bangalore, Karnataka": {"lat": 12.97, "lon": 77.59, "utc_offset": 5.5},
    }
    
    predictor = UserFriendlySolarPredictor()
    success, msg = predictor.load_model(num_sites=1)
    print(f"\nModel: {msg}")
    
    # Current IST time
    utc_now = datetime.utcnow()
    ist_hour = int((utc_now.hour + 5.5) % 24)
    ist_min = (utc_now.minute + 30) % 60
    print(f"Current IST: {ist_hour:02d}:{ist_min:02d}")
    
    # Determine day/night
    if 6 <= ist_hour < 19:
        print("Status: DAYTIME - expect non-zero predictions")
    else:
        print("Status: NIGHTTIME - expect zero/low predictions")
    
    for loc_name, loc_info in locations.items():
        print(f"\n--- {loc_name} ---")
        
        # Generate location-aware data
        hours = np.array([(ist_hour - 23 + h) % 24 for h in range(24)])
        dates = pd.date_range(end=datetime.now(), periods=24, freq='h')
        
        # GHI based on local time
        ghi_template = 800.0 * np.maximum(0, np.cos((hours - 13) * (np.pi / 12)))
        ghi = np.clip(ghi_template + np.random.normal(0, 15, 24), 0, 1200)
        
        df = pd.DataFrame({
            'GHI': ghi,
            'Temperature': np.random.normal(28, 3, 24),
            'Relative Humidity': np.random.normal(55, 5, 24).clip(0, 100),
            'Pressure': np.random.normal(1010, 2, 24),
            'Wind Speed': np.random.normal(4, 1, 24).clip(0, 20),
            'Dew Point': np.random.normal(18, 2, 24)
        }, index=dates)
        
        print(f"  Input GHI (T-0): {ghi[-1]:.1f} W/m2")
        
        # Preprocess
        feat, mean, std = predictor.preprocess_simple(df, 0)
        if feat is None:
            print("  [ERROR] Preprocessing failed")
            continue
        
        # Predict 4 hours
        predictions, msg = predictor.predict_simple(
            [feat], [mean], [std], horizon=4, location_info=loc_info
        )
        
        if predictions is not None:
            preds = np.array(predictions[0])
            print(f"\n  4-Hour Forecast (P50 median):")
            for h in range(4):
                forecast_hour = (ist_hour + h + 1) % 24
                p50 = preds[h, 4]
                print(f"    t+{h+1}h ({forecast_hour:02d}:00 IST): {p50:.1f} W/m2")
        else:
            print(f"  [ERROR] {msg}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    test_genuine_predictions()
