# pyrefly: ignore [missing-import]
import sys
import os
# Force root path insertion to fix Streamlit Cloud import errors
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import time
from datetime import datetime
from utils.data_engine import (
    generate_health_timeseries, 
    run_anomaly_detection, 
    generate_7day_forecast,
    analyze_symptom_nlp,
    get_device_sync_status
)

# ----------------- PAGE CONFIG & SETUP -----------------
st.set_page_config(
    page_title="IntelliHealth | Predictive Vital Dashboard", 
    page_icon="🩺", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- SESSION STATE INITIALIZATION -----------------
if "connected_devices" not in st.session_state:
    st.session_state["connected_devices"] = {
        "Apple HealthKit": {"connected": True, "status": "Active", "last_sync": "Aug 16, 22:30", "integrity": "99.8% (Pass)", "icon": "🍎"},
        "Polar H10 BLE Sensor": {"connected": True, "status": "Streaming", "last_sync": "Aug 16, 22:58", "integrity": "100.0% (Pass)", "icon": "⚡"},
        "Oura Ring Gen 3": {"connected": True, "status": "Standby", "last_sync": "Aug 16, 22:15", "integrity": "99.9% (Pass)", "icon": "💍"}
    }

if "breathing_session_active" not in st.session_state:
    st.session_state["breathing_session_active"] = False

# ----------------- CUSTOM APPLE-GRADE DARK GLASSMORPHISM STYLES -----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0d1117;
        font-family: 'Inter', sans-serif;
        color: #c9d1d9;
    }
    
    [data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }
    
    /* Refined Dark Glass cards */
    .glass-card {
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    
    .glow-cyan {
        border: 1px solid #58A6FF !important;
        box-shadow: 0 0 12px rgba(88, 166, 255, 0.2);
    }
    
    .glow-red {
        border: 1px solid #F85149 !important;
        box-shadow: 0 0 12px rgba(248, 81, 73, 0.2);
    }
    
    .glow-green {
        border: 1px solid #3FB950 !important;
        box-shadow: 0 0 12px rgba(63, 185, 80, 0.2);
    }
    
    .metric-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        color: #8b949e;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.1;
    }
    
    .metric-sub {
        font-size: 0.8rem;
        color: #8b949e;
        margin-top: 6px;
    }
    
    /* Device Cards */
    .device-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        transition: all 0.2s ease;
    }
    
    .device-card.connected {
        border-left: 4px solid #3FB950;
    }
    
    .device-card.disconnected {
        border-left: 4px solid #F85149;
    }
    
    .device-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    
    .device-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #f0f6fc;
    }
    
    .device-status {
        font-size: 0.7rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 10px;
        text-transform: uppercase;
    }
    
    .device-status.active {
        background-color: rgba(63, 185, 80, 0.15);
        color: #3FB950;
    }
    
    .device-status.streaming {
        background-color: rgba(88, 166, 255, 0.15);
        color: #58A6FF;
    }
    
    .device-status.standby {
        background-color: rgba(210, 153, 34, 0.15);
        color: #D29922;
    }
    
    .device-info {
        font-size: 0.78rem;
        color: #8b949e;
        line-height: 1.4;
    }
    
    /* Sidebar widget */
    .sidebar-widget {
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
        margin-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
with st.sidebar:
    st.markdown("### 🩺 **IntelliHealth AI**")
    st.caption("Privacy-First Predictive Vital Forecaster")
    st.markdown("---")
    
    st.subheader("⚙️ Simulation Settings")
    
    # Simulate Patient Physiological State slider
    patient_state = st.select_slider(
        "Simulate Patient State:",
        options=["Healthy Baseline", "Mild Fatigue", "Acute Autonomic Strain / Illness"]
    )
    
    state_multipliers = {
        "Healthy Baseline": 0.1,
        "Mild Fatigue": 1.0,
        "Acute Autonomic Strain / Illness": 2.2
    }
    stress_multiplier = state_multipliers[patient_state]
    
    # Config parameters
    days_window = st.slider("Historical Baseline Window (Days)", 30, 90, 60)
    forecast_horizon = st.slider("Forecast Horizon (Days)", 3, 14, 7)
    sensitivity = st.slider("Anomaly Contamination ($\gamma$)", 0.04, 0.25, 0.12, 0.01)
    
    st.markdown("---")
    
    # 📲 DEVICE SYNC SIDEBAR STATUS
    st.subheader("📲 Connection Summary")
    for d, info in st.session_state["connected_devices"].items():
        dot_color = "#3FB950" if info["status"] == "Active" else ("#58A6FF" if info["status"] == "Streaming" else "#D29922")
        st.markdown(f"<span style='color:{dot_color}; margin-right:6px;'>●</span> **{d}**: `{info['status']}`", unsafe_allow_html=True)
        
    st.markdown("---")
    
    st.markdown("""
    <div style='background: rgba(63, 185, 80, 0.1); border: 1px solid rgba(63, 185, 80, 0.3); border-radius: 8px; padding: 12px;'>
        <p style='color: #3FB950; font-weight: 600; margin: 0; font-size: 0.85rem;'>🔒 HIPAA & DPDP Compliant</p>
        <p style='color: #8b949e; margin: 4px 0 0 0; font-size: 0.75rem;'>On-device edge memory execution protects privacy. Zero PHI leaves local runtime.</p>
    </div>
    """, unsafe_allow_html=True)

# ----------------- DATA PIPELINE -----------------
# Generate data dynamically based on the simulated patient physiological state
raw_df = generate_health_timeseries(
    days=days_window, 
    anomaly_window=7, 
    stress_factor=stress_multiplier
)

processed_df = run_anomaly_detection(raw_df, contamination=sensitivity)

# ----------------- EVALUATE TELEMETRY FOR ALERTS -----------------
last_7d_hr_mean = processed_df['Resting_HR'].iloc[-8:-1].mean()
last_7d_hrv_mean = processed_df['HRV'].iloc[-8:-1].mean()
curr_hr = processed_df['Resting_HR'].iloc[-1]
curr_hrv = processed_df['HRV'].iloc[-1]
curr_sleep = processed_df['Sleep_Hours'].tail(3).mean()
curr_rr = processed_df['Respiratory_Rate'].iloc[-1]
curr_temp = processed_df['Body_Temp'].iloc[-1]
stability_index = processed_df['Health_Stability_Index'].iloc[-1]

# Instability calculations
hr_spike_threshold = last_7d_hr_mean * 0.15
hr_spike_detected = (curr_hr - last_7d_hr_mean) > hr_spike_threshold
hrv_dropping = curr_hrv < last_7d_hrv_mean
recent_anomalies = processed_df['Is_Anomaly'].tail(3).sum() >= 3
trigger_anomaly = recent_anomalies or (hr_spike_detected and hrv_dropping)

# ----------------- DYNAMIC ALERT BANNER -----------------
if trigger_anomaly:
    st.markdown("""
    <div class="glass-card glow-red" style="background: rgba(248, 81, 73, 0.12); border: 1px solid #F85149; border-radius: 12px; padding: 16px; margin-bottom: 20px; text-align: center;">
        <h3 style="color: #F85149; margin: 0; font-weight: 700; font-size: 1.25rem;">⚠️ Critical Physiological Deviation Detected</h3>
        <p style="color: #c9d1d9; margin: 5px 0 0 0; font-size: 0.95rem;">Active autonomic strain and baseline instability flagged. Click detailed tabs below to review interventions.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="glass-card glow-green" style="background: rgba(63, 185, 80, 0.12); border: 1px solid #3FB950; border-radius: 12px; padding: 16px; margin-bottom: 20px; text-align: center;">
        <h3 style="color: #3FB950; margin: 0; font-weight: 700; font-size: 1.25rem;">✅ Physiological Baseline Stable</h3>
        <p style="color: #c9d1d9; margin: 5px 0 0 0; font-size: 0.95rem;">All monitored telemetry metrics are performing within normal expected baseline envelopes.</p>
    </div>
    """, unsafe_allow_html=True)

# ----------------- 5 CLEAN METRIC CARDS -----------------
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    hr_delta = curr_hr - last_7d_hr_mean
    hr_color = '#F85149' if hr_delta > 4 else '#58A6FF'
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-title">RESTING PULSE</div>
        <div class="metric-value" style="color: {hr_color};">{curr_hr:.1f} <span style="font-size: 0.9rem;">BPM</span></div>
        <div class="metric-sub">{"▲ +" if hr_delta > 0 else "▼ "}{abs(hr_delta):.1f} vs 7d Baseline</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    hrv_delta = curr_hrv - last_7d_hrv_mean
    hrv_color = '#F85149' if hrv_delta < -8 else '#3FB950'
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-title">HRV (AUTONOMIC)</div>
        <div class="metric-value" style="color: {hrv_color};">{curr_hrv:.1f} <span style="font-size: 0.9rem;">ms</span></div>
        <div class="metric-sub">{"▲ +" if hrv_delta > 0 else "▼ "}{abs(hrv_delta):.1f} Baseline Shift</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-title">SLEEP DURATION</div>
        <div class="metric-value" style="color: {'#D29922' if curr_sleep < 6.5 else '#58A6FF'};">{curr_sleep:.1f} <span style="font-size: 0.9rem;">hrs</span></div>
        <div class="metric-sub">Target Guidance: 7.5 - 8.5 hrs</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    rr_color = '#F85149' if curr_rr > 17.0 else '#3FB950'
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-title">RESPIRATION RATE</div>
        <div class="metric-value" style="color: {rr_color};">{curr_rr:.1f} <span style="font-size: 0.9rem;">bpm</span></div>
        <div class="metric-sub">Normal Range: 12 - 16 bpm</div>
    </div>
    """, unsafe_allow_html=True)

with c5:
    risk_label = "Deterioration" if stability_index < 50 else ("Compensatory" if stability_index < 75 else "Homeostasis")
    risk_color = '#F85149' if stability_index < 50 else ('#D29922' if stability_index < 75 else '#3FB950')
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-title">STABILITY INDEX</div>
        <div class="metric-value" style="color: {risk_color};">{stability_index:.1f} <span style="font-size: 0.9rem;">/100</span></div>
        <div class="metric-sub"><span style="background: {risk_color}22; color: {risk_color}; padding: 2px 6px; border-radius: 4px; font-weight: 600; font-size: 0.75rem;">{risk_label}</span></div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- 5 NUMBERED WORKFLOW TABS -----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 1. Predictive Vital Trajectory Studio",
    "🩺 2. Daily Symptom Check-In & AI Triage",
    "📲 3. Device & Health App Sync Hub",
    "🌿 4. Active Wellness & Bio-Feedback Tools",
    "📄 5. Diagnostic Summary & CSV Export"
])

# ==================== TAB 1: PREDICTIVE VITAL TRAJECTORY STUDIO ====================
with tab1:
    st.subheader("Personalized Baseline & Multi-Parametric Forecasting")
    
    # Inline visual legend
    st.markdown("""
    <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; margin-bottom: 20px; display: flex; gap: 20px; justify-content: center; font-size: 0.85rem;">
        <div><span style="color: #58A6FF; font-weight: bold; margin-right: 6px;">🟦</span> Blue line = Historic Normal Baseline</div>
        <div><span style="color: #F85149; font-weight: bold; margin-right: 6px;">🔴</span> Red diamond = Isolation Forest Detected Anomaly</div>
        <div><span style="color: #D29922; font-weight: bold; margin-right: 6px;">🟧</span> Orange dashed line + shaded band = Trajectory Forecast with Confidence Interval</div>
    </div>
    """, unsafe_allow_html=True)
    
    target_metric = st.selectbox(
        "Select biometric parameter to visualize:",
        ["Resting_HR", "HRV", "Sleep_Hours", "Respiratory_Rate", "Body_Temp"],
        format_func=lambda x: {
            "Resting_HR": "Resting Heart Rate (BPM)",
            "HRV": "Heart Rate Variability (ms)",
            "Sleep_Hours": "Sleep Duration (Hours)",
            "Respiratory_Rate": "Respiratory Rate (breaths/min)",
            "Body_Temp": "Core Body Temperature (°C)"
        }[x]
    )
    
    forecast_data = generate_7day_forecast(processed_df, target_col=target_metric, horizon=forecast_horizon)
    
    fig = go.Figure()
    
    # Historic Normal Baseline (Blue line)
    normal_subset = processed_df[~processed_df['Is_Anomaly']]
    fig.add_trace(go.Scatter(
        x=normal_subset['Date'], y=normal_subset[target_metric],
        mode='lines+markers', name='Historic Normal Baseline',
        line=dict(color='#58A6FF', width=2),
        marker=dict(size=4)
    ))
    
    # Isolation Forest Anomaly Points (Red diamond)
    anomaly_subset = processed_df[processed_df['Is_Anomaly']]
    fig.add_trace(go.Scatter(
        x=anomaly_subset['Date'], y=anomaly_subset[target_metric],
        mode='markers', name='Isolation Forest Detected Anomaly',
        hovertext=anomaly_subset['Anomaly_Tooltip'],
        hoverinfo='text+x',
        marker=dict(color='#F85149', size=10, symbol='diamond-open-dot', line=dict(width=2, color="#F85149"))
    ))
    
    # Forecast Projection Line (Orange dashed line)
    fig.add_trace(go.Scatter(
        x=forecast_data['Date'], y=forecast_data['Forecast_Val'],
        mode='lines+markers', name='7-Day Trajectory Forecast',
        line=dict(color='#D29922', width=3, dash='dash')
    ))
    
    # Uncertainty envelope
    fig.add_trace(go.Scatter(
        x=forecast_data['Date'].tolist() + forecast_data['Date'].tolist()[::-1],
        y=forecast_data['Upper_Bound'].tolist() + forecast_data['Lower_Bound'].tolist()[::-1],
        fill='toself', fillcolor='rgba(210, 153, 34, 0.10)',
        line=dict(color='rgba(255,255,255,0)'),
        name='Forecast Confidence Interval', hoverinfo='skip'
    ))
    
    fig.update_layout(
        template="plotly_dark",
        height=450,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Date",
        yaxis_title=target_metric.replace("_", " "),
        hovermode="x unified",
        xaxis=dict(rangeslider=dict(visible=True), type="date"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor='#161b22',
        paper_bgcolor='#0d1117'
    )
    st.plotly_chart(fig, use_container_width=True)

# ==================== TAB 2: DAILY SYMPTOM CHECK-IN & AI TRIAGE ====================
with tab2:
    st.subheader("🩺 AI Clinical Triage & Symptom NLP Engine")
    st.caption("Correlates unstructured patient journal logs with multi-parametric vital anomalies for zero-PHI triage.")
    
    col_triage1, col_triage2 = st.columns([2, 3])
    
    with col_triage1:
        preset_study = st.selectbox(
            "Load Preset Case Scenarios:",
            [
                "Custom Symptom Input",
                "Scenario A: Developing Viral Infection & Fatigue",
                "Scenario B: Autonomic Overtraining Strain",
                "Scenario C: Healthy Recovery Check"
            ]
        )
        
        case_details = {
            "Custom Symptom Input": {
                "symptoms": "Woke up with persistent elevated pulse, chest tightness, and broken sleep.",
                "vitals": (curr_hr, curr_hrv, curr_sleep, curr_rr, curr_temp)
            },
            "Scenario A: Developing Viral Infection & Fatigue": {
                "symptoms": "Woke up with sudden body chills, mild chest tightness, and feverish sensation. Feeling extreme fatigue.",
                "vitals": (92.0, 28.0, 5.0, 20.0, 38.80)
            },
            "Scenario B: Autonomic Overtraining Strain": {
                "symptoms": "Elevated morning resting pulse, shortness of breath on stairs, restless sleep, and brain fog.",
                "vitals": (78.0, 32.0, 4.2, 16.0, 36.70)
            },
            "Scenario C: Healthy Recovery Check": {
                "symptoms": "Slept deeply through the night. Felt completely refreshed, ready for routine workout.",
                "vitals": (62.0, 75.0, 8.2, 13.5, 36.65)
            }
        }
        
        symptom_text = st.text_area(
            "Enter subjective symptoms / journal entry:",
            value=case_details[preset_study]["symptoms"],
            height=140
        )
        
        active_vitals = case_details[preset_study]["vitals"]
        
        st.markdown("##### Evaluated Vital Context:")
        st.markdown(f"""
        - **Pulse:** {active_vitals[0]:.1f} BPM | **HRV:** {active_vitals[1]:.1f} ms
        - **Sleep:** {active_vitals[2]:.1f} hrs | **Respiration:** {active_vitals[3]:.1f} bpm | **Temp:** {active_vitals[4]:.2f}°C
        """)
        
    with col_triage2:
        st.write("Click below to analyze journal syntax and vital anomalies in local edge memory.")
        
        if st.button("Run AI Clinical Triage", type="primary", use_container_width=True):
            triage_res = analyze_symptom_nlp(
                symptom_text,
                active_vitals[0],
                active_vitals[1],
                active_vitals[2],
                active_vitals[3],
                active_vitals[4]
            )
            
            st.markdown(f"""
            <div class="glass-card" style="border: 1px solid {triage_res['badge_color']}; background: rgba(33, 38, 45, 0.4); margin-top: 10px;">
                <h3 style="color: {triage_res['badge_color']}; margin: 0;">{triage_res['tier']}</h3>
                <h4 style="margin: 10px 0; color:#f0f6fc;">Composite Risk Index: <span style="font-family:'JetBrains Mono'; color:{triage_res['badge_color']};">{triage_res['risk_percentage']}%</span></h4>
                <p style="color: #c9d1d9; line-height:1.6; font-size:0.95rem;"><b>Clinical Guidance:</b> {triage_res['action']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### Extracted Severity Tokens:")
            token_cols = st.columns(len(triage_res["tokens"]))
            for idx, token in enumerate(triage_res["tokens"]):
                with token_cols[idx % len(token_cols)]:
                    st.info(f"🏷️ {token}")

# ==================== TAB 3: DEVICE & HEALTH APP SYNC HUB ====================
with tab3:
    st.subheader("📲 Connected Devices & Ingestion Center")
    st.caption("Synchronize sensor packets locally using secure Bluetooth & PHI export bridges.")
    
    # 3 columns for Apple HealthKit, Polar H10 BLE Sensor, Oura Ring Gen 3
    col_d1, col_d2, col_d3 = st.columns(3)
    
    with col_d1:
        dev_info = st.session_state["connected_devices"]["Apple HealthKit"]
        st.markdown(f"""
        <div class="device-card connected">
            <div class="device-header">
                <span class="device-title">🍎 Apple HealthKit</span>
                <span class="device-status active">Active</span>
            </div>
            <div class="device-info">
                <b>Bridge Type:</b> XML/JSON Export<br>
                <b>Data Integrity:</b> {dev_info['integrity']}<br>
                <b>Last Synced:</b> {dev_info['last_sync']}
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Force Sync", key="sync_apple", use_container_width=True):
            st.session_state["connected_devices"]["Apple HealthKit"]["last_sync"] = datetime.now().strftime("%b %d, %H:%M")
            st.toast("🔄 Apple HealthKit synchronization triggered successfully!")
            st.rerun()
            
    with col_d2:
        dev_info = st.session_state["connected_devices"]["Polar H10 BLE Sensor"]
        st.markdown(f"""
        <div class="device-card connected">
            <div class="device-header">
                <span class="device-title">⚡ Polar H10 BLE Sensor</span>
                <span class="device-status streaming">Streaming</span>
            </div>
            <div class="device-info">
                <b>Bridge Type:</b> BLE Channeling<br>
                <b>Data Integrity:</b> {dev_info['integrity']}<br>
                <b>Last Synced:</b> {dev_info['last_sync']}
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Calibrate Sensor", key="cal_polar", use_container_width=True):
            st.session_state["connected_devices"]["Polar H10 BLE Sensor"]["last_sync"] = datetime.now().strftime("%b %d, %H:%M")
            st.toast("⚡ Polar H10 BLE Sensor calibrated successfully (latency: 12ms)!")
            st.rerun()
            
    with col_d3:
        dev_info = st.session_state["connected_devices"]["Oura Ring Gen 3"]
        st.markdown(f"""
        <div class="device-card connected">
            <div class="device-header">
                <span class="device-title">💍 Oura Ring Gen 3</span>
                <span class="device-status standby">Standby</span>
            </div>
            <div class="device-info">
                <b>Bridge Type:</b> Cloud REST API<br>
                <b>Data Integrity:</b> {dev_info['integrity']}<br>
                <b>Last Synced:</b> {dev_info['last_sync']}
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Pair Device", key="pair_oura", use_container_width=True):
            st.session_state["connected_devices"]["Oura Ring Gen 3"]["last_sync"] = datetime.now().strftime("%b %d, %H:%M")
            st.toast("💍 Oura Ring Gen 3 handshake re-established successfully!")
            st.rerun()

# ==================== TAB 4: ACTIVE WELLNESS & BIO-FEEDBACK TOOLS ====================
with tab4:
    st.subheader("🌿 Guided Respiratory Interventions & Bio-Feedback")
    
    col_w1, col_w2 = st.columns([2, 3])
    
    with col_w1:
        st.markdown("####Guided 4-7-8 Breathing Pacer")
        st.write("Box breathing and structured pacing resets autonomic imbalance by stimulating the vagus nerve.")
        
        # Interactive session trigger
        if st.session_state["breathing_session_active"]:
            if st.button("Stop Breathing Session", key="btn_stop_breathe", type="secondary", use_container_width=True):
                st.session_state["breathing_session_active"] = False
                st.rerun()
                
            pacer_html = """
            <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 25px; background: rgba(33, 38, 45, 0.6); border-radius: 16px; border: 1px solid #30363D; margin-top: 15px;">
                <div class="breathing-box-478"></div>
                <div style="margin-top: 15px; font-weight: 600; color: #58A6FF; font-size: 1rem; text-align: center;">
                    4-7-8 Breathing Session Active<br>
                    <span style="font-size: 0.8rem; color: #8B949E; font-weight: normal;">4s Inhale (expand) → 7s Hold (stay) → 8s Exhale (shrink)</span>
                </div>
            </div>
            <style>
                .breathing-box-478 {
                    width: 80px;
                    height: 80px;
                    border: 4px solid #58A6FF;
                    border-radius: 8px;
                    animation: breathing478 19s infinite ease-in-out;
                }
                @keyframes breathing478 {
                    0% { transform: scale(0.8); border-color: #58A6FF; box-shadow: 0 0 10px rgba(88, 166, 255, 0.4); }
                    21% { transform: scale(1.3); border-color: #58A6FF; box-shadow: 0 0 25px rgba(88, 166, 255, 0.8); }
                    58% { transform: scale(1.3); border-color: #D29922; box-shadow: 0 0 25px rgba(210, 153, 34, 0.8); }
                    100% { transform: scale(0.8); border-color: #F85149; box-shadow: 0 0 10px rgba(248, 81, 73, 0.4); }
                }
            </style>
            """
            st.markdown(pacer_html, unsafe_allow_html=True)
        else:
            if st.button("Start 4-7-8 Breathing Session", key="btn_start_breathe", type="primary", use_container_width=True):
                st.session_state["breathing_session_active"] = True
                st.toast("🧘 Vagal tone balancing session initiated. Breathe along with the expanding/contracting box.", icon="🧘")
                st.rerun()

    with col_w2:
        st.markdown("#### ⏰ Circadian Recovery & Nudges")
        
        # Hydration alert based on telemetry strain
        hydration_rec = "+500ml recommended" if trigger_anomaly else "250ml due"
        
        st.markdown(f"""
        <div class="glass-card" style="margin-bottom:12px; border-left: 4px solid #58A6FF;">
            <p style="margin:0; font-weight:600; color:#f0f6fc;">💧 Hydration Guardrail</p>
            <p style="margin:4px 0 0 0; font-size:0.85rem; color:#8b949e;">Status: <b>{hydration_rec}</b> to offset physiological stress factors.</p>
        </div>
        
        <div class="glass-card" style="margin-bottom:12px; border-left: 4px solid #D29922;">
            <p style="margin:0; font-weight:600; color:#f0f6fc;">🧘 Posture Alignment Reset</p>
            <p style="margin:4px 0 0 0; font-size:0.85rem; color:#8b949e;">Recommendation: Pull shoulder blades down and back. Level head posture.</p>
        </div>
        
        <div class="glass-card" style="margin-bottom:12px; border-left: 4px solid #3FB950;">
            <p style="margin:0; font-weight:600; color:#f0f6fc;">☀️ Light Exposure Guide</p>
            <p style="margin:4px 0 0 0; font-size:0.85rem; color:#8b949e;">Circadian Sync: Get 10 minutes of direct sunlight to lock cortisol markers.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("##### Log Interactive Nudges:")
        hydrated_check = st.checkbox("Log Hydration Intake")
        posture_check = st.checkbox("Log Posture Alignment")
        
        if hydrated_check:
            st.toast("💧 Hydration logged successfully!")
        if posture_check:
            st.toast("🧘 Posture reset logged!")

# ==================== TAB 5: DIAGNOSTIC SUMMARY & CSV EXPORT ====================
with tab5:
    st.subheader("📄 Clinical Diagnostic Record Summary")
    st.caption("Generate a structured telemetry table and sanitized export files for consultation.")
    
    st.dataframe(
        processed_df[['Date', 'Resting_HR', 'HRV', 'Sleep_Hours', 'Respiratory_Rate', 'Body_Temp', 'Is_Anomaly', 'Symptom_Note']].tail(15),
        use_container_width=True
    )
    
    csv_bytes = processed_df.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="📥 Download Sanitized Clinical Telemetry (CSV)",
        data=csv_bytes,
        file_name="intellihealth_clinical_telemetry.csv",
        mime="text/csv",
        use_container_width=True
    )