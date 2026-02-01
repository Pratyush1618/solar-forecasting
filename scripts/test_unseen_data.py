
import sys
import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add project root and scripts to path
sys.path.append(os.getcwd())
sys.path.append(str(Path(os.getcwd()) / 'scripts'))

from app_enhanced import UserFriendlySolarPredictor

# Test locations with UTC offsets
TEST_LOCATIONS = {
    "Mexico City": {"lat": 19.43, "lon": -99.13, "utc_offset": -6},
    "India (Mohali)": {"lat": 30.69, "lon": 76.70, "utc_offset": 5.5},
    "Sydney, Australia": {"lat": -33.87, "lon": 151.21, "utc_offset": 11},
}

def generate_location_aware_data(location_name, location_info, num_hours=24, peak_ghi=800.0):
    """Generate realistic GHI data based on location's local time"""
    
    # Calculate local time at location
    utc_now = datetime.utcnow()
    loc_utc_offset = location_info['utc_offset']
    location_hour = (utc_now.hour + loc_utc_offset) % 24
    location_minute = utc_now.minute
    
    print(f"\n[*] {location_name}:")
    print(f"    UTC: {utc_now.strftime('%H:%M')}, Local: ~{int(location_hour):02d}:{location_minute:02d}")
    
    # Create hour indices relative to location time
    hours = np.array([(location_hour - 23 + h) % 24 for h in range(num_hours)])
    dates = pd.date_range(end=datetime.now(), periods=num_hours, freq='h')
    
    # Diurnal GHI pattern (Peak at 13:00 local, Night = 0)
    ghi_template = peak_ghi * np.maximum(0, np.cos((hours - 13) * (np.pi / 12)))
    
    # Add noise
    ghi = np.clip(ghi_template + np.random.normal(0, 20, num_hours), 0, 1200)
    
    # Other weather features
    df = pd.DataFrame({
        'GHI': ghi,
        'Temperature': np.random.normal(25, 3, num_hours),
        'Relative Humidity': np.random.normal(60, 5, num_hours).clip(0, 100),
        'Pressure': np.random.normal(1013, 2, num_hours),
        'Wind Speed': np.random.normal(5, 1, num_hours).clip(0, 30),
        'Dew Point': np.random.normal(15, 2, num_hours)
    }, index=dates)
    
    day_status = 'daytime' if ghi[-1] > 50 else 'nighttime'
    print(f"    Last GHI (T-0): {ghi[-1]:.1f} W/m2 ({day_status})")
    
    return df, hours

def run_unseen_test():
    print("=" * 60)
    print("SOLAR MONITOR CENTRE - LOCATION-AWARE DIAGNOSTIC")
    print("=" * 60)
    
    predictor = UserFriendlySolarPredictor()
    
    # Test each location separately with single-site model
    print("\n[1] LOADING MODEL (Single-site trained weights)")
    success, msg = predictor.load_model(num_sites=1)
    print(f"    STATUS: {msg}")
    
    if not success:
        print("Model loading failed. Aborting test.")
        return

    print("\n" + "=" * 60)
    print("[2] TESTING PREDICTIONS AT DIFFERENT LOCATIONS")
    print("=" * 60)
    
    for loc_name, loc_info in TEST_LOCATIONS.items():
        df, hours = generate_location_aware_data(loc_name, loc_info)
        
        # Preprocess
        feat, mean, std = predictor.preprocess_simple(df, 0)
        if feat is None:
            print(f"    [ERROR] Failed to preprocess data for {loc_name}")
            continue
        
        # Predict 24 hours with location info for solar masking
        predictions, msg = predictor.predict_simple([feat], [mean], [std], horizon=24, location_info=loc_info)
        
        if predictions is not None:
            site_preds = np.array(predictions[0])
            p50_next = site_preds[0, 4]  # P50 for t+1
            p50_peak = np.max(site_preds[:, 4])
            
            print(f"    -> Next Hour Forecast (t+1): {p50_next:.1f} W/m2")
            print(f"    -> 24h Peak Forecast: {p50_peak:.1f} W/m2")
            
            # Interpret result
            if p50_next < 10:
                status = "NIGHT (near zero is correct)"
            elif p50_next < 200:
                status = "DAWN/DUSK"  
            elif p50_next < 500:
                status = "MODERATE SUN"
            else:
                status = "STRONG SUNSHINE"
            print(f"    -> Status: {status}")
        else:
            print(f"    [ERROR] Prediction failed: {msg}")
    
    print("\n" + "=" * 60)
    print("[3] MULTI-SITE TEST")
    print("=" * 60)
    
    # Reload for multi-site test
    success, msg = predictor.load_model(num_sites=2)
    print(f"Loading for 2 sites: {msg}")
    
    # Generate data for 2 sites using different locations
    locations_list = list(TEST_LOCATIONS.items())[:2]
    features_list = []
    means_list = []
    stds_list = []
    
    for loc_name, loc_info in locations_list:
        df, _ = generate_location_aware_data(loc_name, loc_info)
        feat, mean, std = predictor.preprocess_simple(df, 0)
        if feat is not None:
            features_list.append(feat)
            means_list.append(mean)
            stds_list.append(std)
    
    if len(features_list) == 2:
        # Use Mexico City's location info for solar masking (first location)
        predictions, msg = predictor.predict_simple(features_list, means_list, stds_list, horizon=24, location_info=locations_list[0][1])
        print(f"\nMulti-site prediction: {msg}")
        
        if predictions is not None:
            for i, (site_preds, (loc_name, _)) in enumerate(zip(predictions, locations_list)):
                site_arr = np.array(site_preds)
                print(f"  Site {i+1} ({loc_name}):")
                print(f"    t+1: {site_arr[0, 4]:.1f} W/m², Peak: {np.max(site_arr[:, 4]):.1f} W/m²")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE: All predictions use trained model weights")
    print("=" * 60)

if __name__ == "__main__":
    run_unseen_test()
