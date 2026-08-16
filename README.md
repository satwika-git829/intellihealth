# 🩺 IntelliHealth | Predictive Wellness Platform

IntelliHealth is a privacy-first, clinical-grade predictive health intelligence platform. It transitions digital wellness monitoring from reactive, historical logging to proactive, dynamic baseline forecasting. By combining **on-device machine learning** and **unstructured symptom NLP**, IntelliHealth alerts users to autonomic nervous system anomalies and physiological degradation before acute symptoms develop.

## 🎯 Target Hackathon Tracks

- **Health (Advanced)**: For its clinical early-warning alert system, multi-parametric vital forecasting, guided vagal nerve stimulation pacer, and local, offline patient diagnostic summary sheet.
- **Best Use of AI**: For its locally running 5D Isolation Forest anomaly engine and on-device natural language symptom token extraction which together enforce 100% data sovereignty.

---

## 🏗️ Architecture & Core Features

### 1. 🧠 Privacy-First On-Device AI
- **5D Isolation Forest**: Analyzes multi-dimensional vitals (Resting HR, HRV, Sleep Duration, Respiration Rate, Temperature) to calculate a dynamic **Health Stability Index** and isolate anomalies without needing central cloud processing.
- **Symptom NLP Engine**: Parses unstructured patient journal notes on-device to extract semantic tokens representing Cardiovascular Strain, Circadian Deficits, and Systemic/Immune Strain. It computes clinical tiers locally to comply with HIPAA and DPDP standards.

### 2. 📊 Predictive Trajectory Studio
- Utilizes 2nd-degree polynomial fitting models on trailing vital streams to project a 7-day future vital forecast equipped with a 90% confidence interval band.
- Features an inline interactive legend and single-scale Plotly charts to ensure a clean visual flow for clinical reviewers.

### 3. 📲 Connected Devices & Ingestion Center
- Simulates secure data bridges for **Apple HealthKit**, **Polar H10 BLE Sensor**, and **Oura Ring Gen 3** showing active telemetry statuses (`Active`, `Streaming`, `Standby`) and pairing actions.

### 4. 🌿 Guided Bio-Feedback
- Integrates a guided **4-7-8 Breathing Pacer** with CSS-animated breathing loops and logs circadian wellness reminders (hydration deficits, posture, light exposure).

---

## 🚀 Local Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <your-github-repo-url>
   cd intellihealth
   ```

2. **Set up a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the application**:
   ```bash
   python -m streamlit run app.py
   ```

---

## 🌐 Live Demo & Deployment
- **Live Demo Link**: *[Insert Streamlit Community Cloud URL here]*
- **GitHub Repository**: *[Insert GitHub Repository Link here]*
