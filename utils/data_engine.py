import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest

def generate_health_timeseries(days=60, anomaly_window=7, stress_factor=1.0, seed=42):
    """Generates continuous multi-parametric telemetry with 5D physiological baselines (HR, HRV, Sleep, RR, Temp)."""
    np.random.seed(seed)
    base_date = datetime.now() - timedelta(days=days)
    dates = [base_date + timedelta(days=i) for i in range(days)]
    
    # Healthy individual baseline distributions
    resting_hr = np.random.normal(63.5, 2.2, days)
    hrv = np.random.normal(62.0, 4.5, days)
    sleep_hours = np.random.normal(7.8, 0.6, days)
    respiratory_rate = np.random.normal(14.2, 0.8, days)
    body_temp = np.random.normal(36.7, 0.12, days)
    
    # Injected deterioration window
    for i in range(days - anomaly_window, days):
        progress = (i - (days - anomaly_window) + 1) / anomaly_window
        resting_hr[i] += (progress * 13.5 * stress_factor) + np.random.uniform(-0.8, 1.2)
        hrv[i] -= (progress * 24.0 * stress_factor) + np.random.uniform(-1.5, 1.5)
        sleep_hours[i] -= (progress * 2.6 * stress_factor) + np.random.uniform(-0.3, 0.3)
        respiratory_rate[i] += (progress * 3.5 * stress_factor) + np.random.uniform(-0.2, 0.4)
        body_temp[i] += (progress * 1.1 * stress_factor) + np.random.uniform(-0.05, 0.08)
        
    symptoms = [
        "Optimal physical baseline. Recovery metrics balanced." if i < (days - anomaly_window)
        else np.random.choice([
            "Woke up unrefreshed, elevated morning pulse, and mild fatigue.",
            "Shortness of breath on mild exertion, elevated heart rate.",
            "Restless sleep, persistent daytime exhaustion, tension headache.",
            "Cardiovascular tightness, high perceived stress, poor sleep quality."
        ])
        for i in range(days)
    ]
    
    df = pd.DataFrame({
        "Date": dates,
        "Resting_HR": np.round(np.clip(resting_hr, 45, 130), 1),
        "HRV": np.round(np.clip(hrv, 12, 110), 1),
        "Sleep_Hours": np.round(np.clip(sleep_hours, 2.5, 12.0), 1),
        "Respiratory_Rate": np.round(np.clip(respiratory_rate, 10, 28), 1),
        "Body_Temp": np.round(np.clip(body_temp, 35.5, 39.8), 2),
        "Symptom_Note": symptoms
    })
    return df

def run_anomaly_detection(df, contamination=0.12):
    """Multi-dimensional Isolation Forest evaluating 5 physiological dimensions (HR, HRV, Sleep, RR, Temp)."""
    features = ['Resting_HR', 'HRV', 'Sleep_Hours', 'Respiratory_Rate', 'Body_Temp']
    X = df[features]
    
    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    df['Anomaly_Flag'] = model.fit_predict(X)
    df['Is_Anomaly'] = df['Anomaly_Flag'].apply(lambda x: True if x == -1 else False)
    
    raw_scores = model.decision_function(X)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s - min_s > 0:
        df['Health_Stability_Index'] = np.round(((raw_scores - min_s) / (max_s - min_s)) * 100, 1)
    else:
        df['Health_Stability_Index'] = 85.0
        
    # Calculate physiological medians for tooltip deviations
    medians = df[features].median()
    
    # Construct descriptive anomaly tooltips
    tooltips = []
    for idx, row in df.iterrows():
        if row['Is_Anomaly']:
            tooltip_parts = ["<b>⚠️ Multi-Dimensional Anomaly Vector</b>"]
            for col in features:
                val = row[col]
                med = medians[col]
                diff = val - med
                pct = (diff / med) * 100
                sign = "+" if diff >= 0 else ""
                tooltip_parts.append(f"• {col}: {val} ({sign}{pct:.1f}% vs median {med:.1f})")
            tooltips.append("<br>".join(tooltip_parts))
        else:
            tooltips.append("Normal physiological baseline state")
            
    df['Anomaly_Tooltip'] = tooltips
    return df

def generate_7day_forecast(df, target_col='Resting_HR', horizon=7):
    """Calculates 2nd-degree polynomial trajectory curves and dynamic uncertainty envelopes (90% CI)."""
    recent = df.tail(14)
    x = np.arange(len(recent))
    y = recent[target_col].values
    
    # 2nd degree polynomial fit for trajectory
    poly_coeffs = np.polyfit(x, y, 2)
    
    # Residual analysis for standard deviation calculation
    y_fit = np.polyval(poly_coeffs, x)
    residuals = y - y_fit
    std_dev = np.std(residuals) if np.std(residuals) > 0.1 else np.std(y)
    
    last_date = df['Date'].iloc[-1]
    future_dates = [last_date + timedelta(days=i+1) for i in range(horizon)]
    future_x = np.arange(len(recent), len(recent) + horizon)
    projected = np.polyval(poly_coeffs, future_x)
    
    # Clip forecasted metrics to physiological limits
    if target_col == 'Body_Temp':
        projected = np.clip(projected, 35.0, 41.0)
    elif target_col == 'Resting_HR':
        projected = np.clip(projected, 40.0, 160.0)
    elif target_col == 'HRV':
        projected = np.clip(projected, 10.0, 150.0)
    elif target_col == 'Sleep_Hours':
        projected = np.clip(projected, 2.0, 12.0)
    elif target_col == 'Respiratory_Rate':
        projected = np.clip(projected, 8.0, 30.0)
        
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast_Val": np.round(projected, 1),
        "Upper_Bound": np.round(projected + (1.645 * std_dev), 1),
        "Lower_Bound": np.round(projected - (1.645 * std_dev), 1)
    })
    
    # Post-process bounds
    if target_col == 'Body_Temp':
        forecast_df['Upper_Bound'] = np.clip(forecast_df['Upper_Bound'], 35.0, 41.0)
        forecast_df['Lower_Bound'] = np.clip(forecast_df['Lower_Bound'], 35.0, 41.0)
        
    return forecast_df

def analyze_symptom_nlp(symptom_text: str, hr_val: float, hrv_val: float, sleep_val: float, rr_val: float, temp_val: float):
    """On-device NLP tokenization and cross-biometric clinical triage scoring."""
    text = str(symptom_text).lower()
    
    tokens = {
        "Cardiovascular Strain": ["chest", "pain", "tightness", "palpitation", "breath", "pulse", "flutter", "heart", "tachycardia", "pounding", "shortness", "arrhythmia"],
        "Systemic / Immune Strain": ["fatigue", "exhaustion", "dizziness", "fever", "weakness", "tired", "chills", "ache", "sore", "cough", "infection", "sepsis", "temp", "hot"],
        "Circadian Deficits": ["restless", "insomnia", "woke up", "broken", "sleep", "nightmare", "anxious", "stress", "burnout", "overtraining", "recovery", "deprived"]
    }
    
    extracted = []
    nlp_score = 0.0
    
    for category, keywords in tokens.items():
        matched = [k for k in keywords if k in text]
        if matched:
            extracted.append(f"{category}: {', '.join(matched)}")
            nlp_score += len(matched) * 0.20
            
    biometric_penalty = 0.0
    if hr_val > 78: biometric_penalty += 0.20
    if hr_val > 100: biometric_penalty += 0.15
    if hrv_val < 45: biometric_penalty += 0.20
    if sleep_val < 6.0: biometric_penalty += 0.15
    if rr_val > 17.0: biometric_penalty += 0.15
    if temp_val > 37.5: biometric_penalty += 0.20
    
    composite_risk = min(100.0, round((nlp_score * 0.40 + biometric_penalty * 0.60) * 100, 1))
    
    if composite_risk >= 65:
        tier = "Tier 3: Acute Deterioration Pattern"
        action = "High deviation from multi-parametric baseline. Continuous telemetry indicates sustained autonomic strain. Recommend immediate clinical consultation, telehealth assessment, and 24-hour Holter/ECG review."
        badge_color = "#F85149" # coral alert
    elif composite_risk >= 35:
        tier = "Tier 2: Compensatory Strain"
        action = "Moderate autonomic nervous system fatigue and biometric instability detected. Recommend prioritizing deep sleep recovery, target hydration (+500ml), and avoiding high-intensity physical exertion over the next 48 hours."
        badge_color = "#D29922" # amber warning
    else:
        tier = "Tier 1: Homeostasis"
        action = "Telemetry and self-reported symptoms are fully consistent with your established personal baseline. Continue standard training and wellness routine."
        badge_color = "#3FB950" # emerald normal
        
    return {
        "tier": tier,
        "risk_percentage": composite_risk,
        "tokens": extracted if extracted else ["No acute clinical flags detected in subjective note."],
        "action": action,
        "badge_color": badge_color
    }

def get_device_sync_status(connected_devices):
    """Calculates active/inactive counts for sidebar status pill badges."""
    active = sum(1 for d in connected_devices.values() if d["connected"])
    total = len(connected_devices)
    return active, total