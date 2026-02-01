# API Documentation: VMD-STGNN-QuantileTFT Solar Forecasting

This document describes how to use the trained model for inference in production environments.

## Quick Start

### Loading the Model

```python
import torch
import numpy as np
from pathlib import Path
from scripts.model import QuantileTFT

# Configuration
base_dir = Path(r"c:\Users\hvs22\OneDrive\Desktop\Solar forecasting")
model_path = base_dir / "models" / "vmd_stgnn_tft_best.pth"

# Model parameters (must match training configuration)
num_nodes = 1
num_features = 10  # 5 IMFs + 5 weather variables
hidden_size = 64
quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Initialize model
adj_matrix = np.load(base_dir / "data" / "graph" / "adj_matrix.npy")
model = QuantileTFT(
    num_nodes=num_nodes,
    num_features=num_features,
    hidden_size=hidden_size,
    adj_matrix=adj_matrix,
    quantiles=quantiles
)

# Load trained weights
model.load_state_dict(torch.load(model_path))
model.eval()
```

## Inference Examples

### Single Prediction

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load and preprocess data
site_id = "13a33a40b8fd06f4428e242c401fd6e6"
cleaned_csv = base_dir / "data" / "cleaned" / f"{site_id}_cleaned.csv"
imf_csv = base_dir / "data" / "decomposed" / f"{site_id}_imfs.csv"

df_clean = pd.read_csv(cleaned_csv, index_col=0, parse_dates=True)
df_imf = pd.read_csv(imf_csv, index_col=0, parse_dates=True)

# Combine features
weather_cols = ['Temperature', 'Relative Humidity', 'Pressure', 'Wind Speed', 'Dew Point']
data = pd.concat([df_imf, df_clean[weather_cols]], axis=1)

# Normalize (use same scaler as training)
scaler = StandardScaler()
features_normalized = scaler.fit_transform(data.values)

# Prepare input (last 24 hours)
window_size = 24
x = features_normalized[-window_size:]  # [24, 10]
x = torch.FloatTensor(x).unsqueeze(0).unsqueeze(2)  # [1, 24, 1, 10]

# Make prediction
with torch.no_grad():
    quantile_predictions = model(x)  # [1, 9]

# Get predictions in physical units (example denormalization)
target_mean = df_clean['GHI'].mean()
target_std = df_clean['GHI'].std()
predictions_W_m2 = quantile_predictions.numpy()[0] * target_std + target_mean

# Extract specific quantiles
p10, p50, p90 = predictions_W_m2[0], predictions_W_m2[4], predictions_W_m2[8]

print(f"1-hour ahead GHI forecast:")
print(f"  P10 (lower bound): {p10:.2f} W/m²")
print(f"  P50 (median):      {p50:.2f} W/m²")
print(f"  P90 (upper bound): {p90:.2f} W/m²")
print(f"  Uncertainty range: {p90 - p10:.2f} W/m²")
```

### Batch Prediction

```python
# Prepare multiple windows
batch_size = 32
batch_inputs = []

for i in range(batch_size):
    start_idx = i * 6  # 6-hour intervals
    x = features_normalized[start_idx:start_idx + window_size]
    batch_inputs.append(x)

batch_tensor = torch.FloatTensor(np.array(batch_inputs)).unsqueeze(2)  # [32, 24, 1, 10]

# Batch inference
with torch.no_grad():
    batch_predictions = model(batch_tensor)  # [32, 9]

# Denormalize
batch_predictions_physical = batch_predictions.numpy() * target_std + target_mean

print(f"Batch prediction shape: {batch_predictions_physical.shape}")
print(f"First forecast P50: {batch_predictions_physical[0, 4]:.2f} W/m²")
```

## REST API Example (Flask)

```python
from flask import Flask, request, jsonify
import torch
import numpy as np
from scripts.model import QuantileTFT

app = Flask(__name__)

# Load model once at startup
model = None
scaler = None

def initialize_model():
    global model, scaler
    # Initialize as shown above
    model = QuantileTFT(...)
    model.load_state_dict(torch.load("models/vmd_stgnn_tft_best.pth"))
    model.eval()
    
    # Load scaler parameters from training
    scaler = StandardScaler()
    # scaler.fit(...) or load from saved state

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body: {
        "features": [[...], [...], ...],  # 24 hours x 10 features
        "target_mean": 200.0,
        "target_std": 150.0
    }
    """
    data = request.json
    features = np.array(data['features'])  # [24, 10]
    target_mean = data.get('target_mean', 0)
    target_std = data.get('target_std', 1)
    
    # Normalize
    features_norm = scaler.transform(features)
    
    # Predict
    x = torch.FloatTensor(features_norm).unsqueeze(0).unsqueeze(2)
    with torch.no_grad():
        predictions = model(x).numpy()[0]
    
    # Denormalize
    predictions_physical = predictions * target_std + target_mean
    
    # Format response
    response = {
        "timestamp": "2026-01-30T15:00:00Z",
        "horizon": "1-hour",
        "quantiles": {
            "p10": float(predictions_physical[0]),
            "p20": float(predictions_physical[1]),
            "p30": float(predictions_physical[2]),
            "p40": float(predictions_physical[3]),
            "p50": float(predictions_physical[4]),
            "p60": float(predictions_physical[5]),
            "p70": float(predictions_physical[6]),
            "p80": float(predictions_physical[7]),
            "p90": float(predictions_physical[8]),
        },
        "uncertainty_range": float(predictions_physical[8] - predictions_physical[0]),
        "units": "W/m²"
    }
    
    return jsonify(response)

if __name__ == '__main__':
    initialize_model()
    app.run(host='0.0.0.0', port=5000)
```

## Streaming Inference

```python
import time
import pandas as pd

def real_time_forecaster(data_source, update_interval=3600):
    """
    Real-time forecasting loop.
    
    Args:
        data_source: Function that returns latest 24-hour window
        update_interval: Seconds between predictions (default: 1 hour)
    """
    while True:
        # Get latest data
        recent_data = data_source()  # Returns [24, 10] array
        
        # Preprocess
        recent_norm = scaler.transform(recent_data)
        
        # Predict
        x = torch.FloatTensor(recent_norm).unsqueeze(0).unsqueeze(2)
        with torch.no_grad():
            preds = model(x).numpy()[0]
        
        # Post-process
        preds_physical = preds * target_std + target_mean
        
        # Log or publish results
        timestamp = pd.Timestamp.now()
        forecast = {
            "timestamp": timestamp.isoformat(),
            "p50": preds_physical[4],
            "p10_p90_range": preds_physical[8] - preds_physical[0]
        }
        
        print(f"[{timestamp}] Forecast: {forecast}")
        
        # Store to database or publish to message queue
        # publish_to_kafka(forecast)
        # save_to_postgres(forecast)
        
        # Wait for next interval
        time.sleep(update_interval)

# Example usage
# real_time_forecaster(get_latest_weather_data, update_interval=3600)
```

## Input Feature Specification

### Required Features (10 total)

#### IMF Features (5)
1. `IMF_0` - Highest frequency component (noise, rapid fluctuations)
2. `IMF_1` - High frequency (cloud transients)
3. `IMF_2` - Medium frequency (weather patterns)
4. `IMF_3` - Low frequency (diurnal cycle)
5. `IMF_4` - Lowest frequency (seasonal trends)

**Units**: Normalized (same units as GHI)  
**Source**: Variational Mode Decomposition of GHI signal

#### Weather Features (5)
1. `Temperature` - Air temperature (°C)
2. `Relative Humidity` - Relative humidity (%)
3. `Pressure` - Atmospheric pressure (hPa)
4. `Wind Speed` - Wind speed (m/s)
5. `Dew Point` - Dew point temperature (°C)

**Preprocessing**: Z-score normalization  
**Window**: Last 24 hours (hourly samples)

### Input Format

```python
# Shape: [batch_size, window_size, num_nodes, num_features]
#        [B, 24, 1, 10]

# Example single input
input_tensor = torch.FloatTensor([
    # Hour -24 to Hour -1 (most recent)
    [
        # Node 0 (single site)
        [imf0, imf1, imf2, imf3, imf4, temp, rh, pressure, wind, dewpoint]
    ],
    # ... 23 more hourly samples
])
```

### Output Format

```python
# Shape: [batch_size, num_quantiles]
#        [B, 9]

# Example output
output_tensor = torch.FloatTensor([
    [p10, p20, p30, p40, p50, p60, p70, p80, p90]
])

# Each value is the predicted GHI (W/m²) for 1 hour ahead at that quantile
```

## Advanced Usage

### Ensemble Predictions

```python
# Load multiple checkpoints
checkpoints = [
    "models/vmd_stgnn_tft_best.pth",
    "models/vmd_stgnn_tft_epoch20.pth",
    "models/vmd_stgnn_tft_epoch25.pth"
]

models = []
for ckpt in checkpoints:
    m = QuantileTFT(...)
    m.load_state_dict(torch.load(ckpt))
    m.eval()
    models.append(m)

# Average predictions
with torch.no_grad():
    preds = [m(x) for m in models]
    ensemble_pred = torch.mean(torch.stack(preds), dim=0)
```

### Confidence Score Calculation

```python
def calculate_confidence(quantile_predictions):
    """
    Calculate forecast confidence based on interval width.
    
    Returns:
        confidence: 0-100 score (100 = very confident, narrow interval)
    """
    p10 = quantile_predictions[0]
    p90 = quantile_predictions[8]
    interval_width = p90 - p10
    
    # Normalize by typical GHI range (0-1000 W/m²)
    normalized_width = interval_width / 1000.0
    
    # Invert: narrow interval = high confidence
    confidence = max(0, min(100, (1 - normalized_width) * 100))
    
    return confidence

# Example
confidence = calculate_confidence(predictions_W_m2)
print(f"Forecast confidence: {confidence:.1f}%")
```

### Anomaly Detection

```python
def detect_anomaly(predictions, actual_value):
    """
    Check if actual value falls outside prediction interval.
    
    Returns:
        is_anomaly: Boolean
        severity: 0-1 (how far outside interval)
    """
    p10 = predictions[0]
    p90 = predictions[8]
    
    if actual_value < p10:
        is_anomaly = True
        severity = (p10 - actual_value) / (p90 - p10)
    elif actual_value > p90:
        is_anomaly = True
        severity = (actual_value - p90) / (p90 - p10)
    else:
        is_anomaly = False
        severity = 0.0
    
    return is_anomaly, severity

# Example
is_anomaly, severity = detect_anomaly(predictions_W_m2, actual_ghi=150.0)
if is_anomaly:
    print(f"⚠️ Anomaly detected! Severity: {severity:.2f}")
```

## Performance Optimization

### GPU Acceleration

```python
# Move model to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Move input to GPU
x = x.to(device)

# Inference on GPU
with torch.no_grad():
    predictions = model(x)

# Move back to CPU for post-processing
predictions = predictions.cpu().numpy()
```

### Batch Processing for Throughput

```python
# Process large number of forecasts efficiently
def batch_predict(model, features_list, batch_size=64):
    """
    Process multiple forecasts in batches for efficiency.
    
    Args:
        features_list: List of [24, 10] arrays
        batch_size: Batch size for inference
    
    Returns:
        predictions: [N, 9] array of quantile predictions
    """
    all_preds = []
    
    for i in range(0, len(features_list), batch_size):
        batch = features_list[i:i+batch_size]
        batch_tensor = torch.FloatTensor(batch).unsqueeze(2)
        
        with torch.no_grad():
            preds = model(batch_tensor)
        
        all_preds.append(preds.numpy())
    
    return np.concatenate(all_preds, axis=0)
```

### Model Export (ONNX)

```python
import torch.onnx

# Export to ONNX for deployment
dummy_input = torch.randn(1, 24, 1, 10)
torch.onnx.export(
    model,
    dummy_input,
    "models/vmd_stgnn_tft.onnx",
    input_names=['features'],
    output_names=['quantile_predictions'],
    dynamic_axes={
        'features': {0: 'batch_size'},
        'quantile_predictions': {0: 'batch_size'}
    }
)

# Load ONNX model for inference
import onnxruntime as ort
ort_session = ort.InferenceSession("models/vmd_stgnn_tft.onnx")

# Run inference
inputs = {ort_session.get_inputs()[0].name: x.numpy()}
outputs = ort_session.run(None, inputs)
predictions = outputs[0]
```

## Error Handling

```python
def safe_predict(model, features, target_mean, target_std):
    """
    Prediction with comprehensive error handling.
    """
    try:
        # Validate input shape
        if features.shape != (24, 10):
            raise ValueError(f"Expected shape (24, 10), got {features.shape}")
        
        # Check for NaN/Inf
        if not np.isfinite(features).all():
            raise ValueError("Input contains NaN or Inf values")
        
        # Normalize
        features_norm = scaler.transform(features)
        
        # Predict
        x = torch.FloatTensor(features_norm).unsqueeze(0).unsqueeze(2)
        with torch.no_grad():
            preds = model(x).numpy()[0]
        
        # Denormalize
        preds_physical = preds * target_std + target_mean
        
        # Sanity check output
        if not np.isfinite(preds_physical).all():
            raise RuntimeError("Model produced invalid predictions")
        
        if (preds_physical < 0).any() or (preds_physical > 1500).any():
            print("⚠️ Warning: Predictions outside reasonable range [0, 1500] W/m²")
        
        return preds_physical
        
    except Exception as e:
        print(f"Prediction failed: {e}")
        return None
```

## Monitoring & Logging

```python
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('forecasts.log'),
        logging.StreamHandler()
    ]
)

def predict_and_log(model, features, target_mean, target_std):
    """
    Make prediction with comprehensive logging.
    """
    start_time = datetime.now()
    
    try:
        preds = safe_predict(model, features, target_mean, target_std)
        
        if preds is not None:
            inference_time = (datetime.now() - start_time).total_seconds()
            
            logging.info(f"Prediction successful | P50: {preds[4]:.2f} W/m² | "
                        f"P10-P90 range: {preds[8]-preds[0]:.2f} W/m² | "
                        f"Inference time: {inference_time*1000:.1f}ms")
            
            return preds
        else:
            logging.error("Prediction returned None")
            return None
            
    except Exception as e:
        logging.exception(f"Prediction error: {e}")
        return None
```

## Testing

```python
# Unit test example
import unittest

class TestForecaster(unittest.TestCase):
    def setUp(self):
        self.model = load_model()
        self.test_features = load_test_data()
    
    def test_prediction_shape(self):
        preds = self.model(self.test_features)
        self.assertEqual(preds.shape, (1, 9))
    
    def test_quantile_ordering(self):
        preds = self.model(self.test_features).numpy()[0]
        # Quantiles should be monotonically increasing
        for i in range(len(preds)-1):
            self.assertLessEqual(preds[i], preds[i+1])
    
    def test_reasonable_range(self):
        preds = safe_predict(self.model, self.test_features, 200, 150)
        self.assertTrue((preds >= 0).all())
        self.assertTrue((preds <= 1500).all())

if __name__ == '__main__':
    unittest.main()
```

---

## Support

For issues or questions:
- Check the main README.md
- Review logs in `forecasts.log`
- Validate input data format
- Ensure model checkpoint is correctly loaded

---

*API Documentation - VMD-STGNN-QuantileTFT v1.0*
