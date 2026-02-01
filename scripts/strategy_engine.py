import numpy as np
import pandas as pd
from datetime import datetime

class StrategyEngine:
    """
    Antigravity Intelligence Engine
    Translates Quantile Forecasts into Actionable Risk Metrics
    """
    
    def __init__(self, inverter_capacity=800.0, temp_threshold=35.0):
        self.inverter_capacity = inverter_capacity
        self.temp_threshold = temp_threshold
        self.volatility_red_flag = 150.0 # W/m^2 threshold for P90-P10
        self.c2p_danger_zone = 1.5 # C2P Ratio below this is "Unreliable"
        self.c2p_gold_zone = 4.0   # C2P Ratio above this is "Firm Energy"

    def calculate_metrics(self, predictions_9q, safe_mode=False):
        """
        Calculates C2P and Risk Metrics for a single site's forecast
        safe_mode: If True, uses P10 for 'planning_value' instead of P50
        """
        horizon = predictions_9q.shape[0]
        metrics = []

        for h in range(horizon):
            p10 = predictions_9q[h, 0]
            p50 = predictions_9q[h, 4]
            p90 = predictions_9q[h, 8]
            
            # 1. The Gap (Uncertainty Range)
            gap = p90 - p10
            
            # 2. C2P Ratio (Confidence-to-Power)
            c2p = p50 / (gap + 1e-6)
            
            # 3. Detect Red Flags
            is_volatile = gap > self.volatility_red_flag
            clipping_risk = p90 > self.inverter_capacity
            
            # 4. Safe Mode Planning
            planning_val = p10 if (safe_mode or is_volatile) else p50
            
            metrics.append({
                'hour': h + 1,
                'p50': p50,
                'p10': p10,
                'planning_value': planning_val,
                'gap': gap,
                'c2p': c2p,
                'is_volatile': is_volatile,
                'clipping_risk': clipping_risk,
                'confidence_decay': 1.0 - (h / horizon) * 0.7 
            })
            
        return pd.DataFrame(metrics)

    def get_sunrise_time(self, df_metrics, anchor_time=None):
        """
        Calculates the exact clock time for the NEXT operational sunrise.
        Uses a 3-hour block filter to prevent false positives from AI jitter.
        """
        if anchor_time is None:
            anchor_time = datetime.now()
            
        threshold = 50.0 # High threshold for operational grid power
        p50 = df_metrics['p50'].values
        
        target_hour = None
        
        # Look for the first 3-hour block of sustained daylight
        for h in range(len(p50) - 2):
            if p50[h] > threshold and p50[h+1] > threshold and p50[h+2] > threshold:
                # If we are already in daylight at start, find the next one after the coming night
                if h == 0:
                    # Scan for night first
                    for n in range(h, len(p50)):
                        if p50[n] < threshold:
                            # Now find the next day after this night
                            for s in range(n, len(p50) - 2):
                                if p50[s] > threshold and p50[s+1] > threshold and p50[s+2] > threshold:
                                    target_hour = df_metrics.iloc[s]['hour']
                                    break
                            break
                else:
                    target_hour = df_metrics.iloc[h]['hour']
                break
        
        if target_hour:
            exact_time = anchor_time + pd.Timedelta(hours=int(target_hour))
            return exact_time.strftime("%I:%M %p")
        return "N/A (Outside Horizon)"

    def get_sunset_time(self, df_metrics, anchor_time=None):
        """
        Calculates the exact clock time for the NEXT operational sunset.
        """
        if anchor_time is None:
            anchor_time = datetime.now()
            
        threshold = 50.0
        p50 = df_metrics['p50'].values
        
        target_hour = None
        
        # If starting in daylight, look for the first night hour
        if p50[0] > threshold:
            for h in range(len(p50)):
                if p50[h] < threshold:
                    target_hour = df_metrics.iloc[h]['hour']
                    break
        else:
            # If starting in night, look for day, then the next night
            for d in range(len(p50)):
                if p50[d] > threshold:
                    for n in range(d, len(p50)):
                        if p50[n] < threshold:
                            target_hour = df_metrics.iloc[n]['hour']
                            break
                    break
                    
        if target_hour:
            # Operational sunset is the hour before production stops
            exact_time = anchor_time + pd.Timedelta(hours=int(target_hour - 1))
            return exact_time.strftime("%I:%M %p")
        return "N/A (Outside Horizon)"

    def generate_morning_brief(self, df_metrics, site_name="Solar Site 1", last_weather=None, safe_mode=False, generator_time=None):
        """
        Generates a text-based intelligence report with Diagnostic and Safe-Mode logic
        """
        if generator_time is None:
            generator_time = datetime.now()
            
        now_str = generator_time.strftime("%Y-%m-%d %H:%M")
        
        # Strategy Logic
        sunrise_time = self.get_sunrise_time(df_metrics, anchor_time=generator_time)
        sunset_time = self.get_sunset_time(df_metrics, anchor_time=generator_time)
        
        # Volatility check
        next_3h = df_metrics.iloc[0:3]
        volatility_events = next_3h[next_3h['is_volatile'] == True]
        clipping_events = df_metrics[df_metrics['clipping_risk'] == True]
        
        brief = []
        brief.append(f"=== PROJECT ANTIGRAVITY: INTELLIGENCE BRIEF ===")
        brief.append(f"SITE: {site_name} | GENERATED: {now_str}")
        
        if safe_mode:
            brief.append(f"🛡️ SAFE-MODE: ACTIVE (Planning on P10 Safety Floor)")
        
        if safe_mode:
            brief.append(f"🛡️ SAFE-MODE: ACTIVE (Planning on P10 Safety Floor)")
        
        # Sensor Check
        if last_weather is not None and last_weather.get('Dew Point') == 0.0:
            brief.append(f"❌ SENSOR ALERT: Dew Point 0.0 detected. POSSIBLE HARDWARE FAULT.")
            brief.append(f"   -> Proceed with CAUTION. Forecast reliability is low.")
            brief.append("-" * 50)
        
        brief.append("-" * 50)
        
        # 1. Firm Energy Outlook (C2P check)
        gold_hours = df_metrics[df_metrics['c2p'] > self.c2p_gold_zone]
        if not gold_hours.empty:
            brief.append(f"✅ FIRM ENERGY WINDOW: Next {len(gold_hours)} hours show High C2P. Safe for grid bidding.")
        else:
            brief.append(f"⚠️ RISK WARNING: Low C2P across horizon. Sell as 'As-Available' only.")

        # 2. Red Flags (Volatility)
        if not volatility_events.empty:
            brief.append(f"🚨 RED FLAG: High Volatility detected in next 3 hours! Gap > 150 W/m^2.")
            brief.append(f"   -> Recommendation: Reserve 20% Battery Capacity for smoothing.")
        
        # 3. Hardware Safety (Clipping)
        if not clipping_events.empty:
            peak_h = clipping_events.iloc[0]['hour']
            brief.append(f"🔥 THERMAL RISK: P90 exceeds Inverter Capacity ({self.inverter_capacity} W/m^2) at Hour +{peak_h}.")
            brief.append(f"   -> Recommendation: Activate Inverter Cooling Fans at {peak_h-1}h horizon.")
            
        brief.append("-" * 50)
        brief.append("END OF BRIEF")
        
        return "\n".join(brief)
