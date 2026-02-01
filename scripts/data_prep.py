import pandas as pd
import numpy as np
import os
import glob
import json
from pathlib import Path

def preprocess_nsrdb_csv(file_path, output_dir):
    """
    Reads an NSRDB CSV file, extracts metadata, cleans data, and saves as a standardized CSV.
    """
    print(f"Processing: {file_path}")
    
    # 1. Read metadata (Row 1-2)
    # pd.read_csv(nrows=1) reads header (row 1) and one row of data (row 2)
    metadata_df = pd.read_csv(file_path, nrows=1)
    
    location_id = str(metadata_df['Location ID'].values[0])
    latitude = float(metadata_df['Latitude'].values[0])
    longitude = float(metadata_df['Longitude'].values[0])
    elevation = float(metadata_df['Elevation'].values[0])
    timezone = float(metadata_df['Time Zone'].values[0])
    
    metadata = {
        "location_id": location_id,
        "latitude": latitude,
        "longitude": longitude,
        "elevation": elevation,
        "timezone": timezone
    }
    
    # 2. Read data (Row 3 onwards)
    data_df = pd.read_csv(file_path, skiprows=2)
    
    # 3. Time Alignment
    # NSRDB usually provides Year, Month, Day, Hour, Minute
    data_df['datetime'] = pd.to_datetime(data_df[['Year', 'Month', 'Day', 'Hour', 'Minute']])
    data_df.set_index('datetime', inplace=True)
    
    # Drop original time columns
    data_df.drop(columns=['Year', 'Month', 'Day', 'Hour', 'Minute'], inplace=True)
    
    # 4. Cleaning & Standardization
    # NSRDB often has trailing empty columns or metadata columns that got mixed in
    # Keep only relevant physical features
    cols_to_keep = [
        'GHI', 'DHI', 'Clearsky GHI', 'Clearsky DHI', 
        'Temperature', 'Relative Humidity', 'Pressure', 'Wind Speed', 'Dew Point'
    ]
    # Filter columns that exist
    available_cols = [col for col in cols_to_keep if col in data_df.columns]
    data_df = data_df[available_cols]
    
    # Handle missing values: Interpolate for small gaps, forward fill for others
    data_df = data_df.interpolate(method='linear', limit=24).ffill().bfill()
    
    # 5. Save standardized data
    output_path = Path(output_dir) / f"{location_id}_cleaned.csv"
    data_df.to_csv(output_path)
    
    # Save metadata as well
    meta_path = Path(output_dir) / f"{location_id}_meta.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Successfully cleaned and saved to {output_path}")
    return location_id, metadata

def main():
    base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
    raw_dir = base_dir / "13a33a40b8fd06f4428e242c401fd6e6" / "13a33a40b8fd06f4428e242c401fd6e6"
    output_dir = base_dir / "data" / "cleaned"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_files = glob.glob(str(raw_dir / "*.csv"))
    
    if not csv_files:
        print("No CSV files found in the raw data directory.")
        return
        
    all_metadata = {}
    for f in csv_files:
        loc_id, meta = preprocess_nsrdb_csv(f, output_dir)
        all_metadata[loc_id] = meta
        
    # Save master metadata for graph construction
    with open(output_dir / "master_metadata.json", 'w') as f:
        json.dump(all_metadata, f, indent=4)

if __name__ == "__main__":
    main()
