import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time
import json
import requests
from sklearn.pipeline import Pipeline
import plotly.graph_objects as go
import plotly.express as px
from collections import deque
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import sqlite3
from io import StringIO
import base64

# Load environment variables
load_dotenv('med.env')

# Constants
FEATURE_COLUMNS = ['age', 'cp', 'thalach', 'oldpeak', 'thal']
PIPELINE_FILE = 'cardio.joblib'

# ============================================================================
# DATABASE INITIALIZATION
# ============================================================================
def init_database():
    """Initialize SQLite database for historical tracking."""
    conn = sqlite3.connect('heart_health.db', check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            age INTEGER,
            cp INTEGER,
            thalach REAL,
            oldpeak REAL,
            thal INTEGER,
            risk_score REAL,
            risk_category TEXT,
            session_id TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS heart_rate_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            duration REAL,
            avg_heart_rate REAL,
            max_heart_rate REAL,
            min_heart_rate REAL,
            hrv REAL,
            data_points TEXT
        )
    ''')
    conn.commit()
    return conn

DB_CONN = init_database()

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'heartrate_data' not in st.session_state:
    st.session_state.heartrate_data = {
        'time': deque(maxlen=200),
        'rate': deque(maxlen=200),
        'is_monitoring': False,
        'start_time': None,
        'average_rate': None,
        'session_id': str(time.time())
    }
if 'assessment_history' not in st.session_state:
    st.session_state.assessment_history = []
if 'user_profile' not in st.session_state:
    st.session_state.user_profile = {
        'name': 'Guest User', 'age': 40, 'gender': 'Not specified', 'medical_history': []
    }
if 'app_theme' not in st.session_state:
    st.session_state['app_theme'] = 'Light' 

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
@st.cache_resource
def load_pipeline(filename):
    """Loads the saved ML pipeline."""
    try:
        pipeline = joblib.load(filename)
        return pipeline
    except FileNotFoundError:
        st.error(f"Error: Pipeline file '{filename}' not found.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error("This is likely a scikit-learn version mismatch. Please install version 1.6.1.")
        st.code("pip install scikit-learn==1.6.1")
        st.stop()

def get_dtwin_risk_output(raw_input_data: list, pipeline: Pipeline) -> dict:
    """Enhanced risk assessment with detailed breakdown."""
    raw_array = np.array(raw_input_data).reshape(1, -1) 
    live_df = pd.DataFrame(raw_array, columns=FEATURE_COLUMNS)
    live_df = live_df.astype(float)
    proba = pipeline.predict_proba(live_df)[0, 0] 
    risk_probability = float(proba)
    risk_percentage = round(risk_probability * 100)
    
    if risk_probability >= 0.75:
        category = "CRITICAL RISK"; color = "#dc2626"; icon = "🔴"
    elif risk_probability >= 0.65:
        category = "HIGH RISK"; color = "#ef4444"; icon = "🟠"
    elif risk_probability >= 0.45:
        category = "MODERATE RISK"; color = "#f59e0b"; icon = "🟡"
    elif risk_probability >= 0.25:
        category = "LOW-MODERATE RISK"; color = "#84cc16"; icon = "🟢"
    else:
        category = "LOW RISK"; color = "#10b981"; icon = "✅"
    
    age, cp, thalach, oldpeak, thal = raw_input_data
    factors = {
        'Age': {'value': age, 'risk': 'High' if age > 60 else 'Moderate' if age > 50 else 'Low'},
        'Chest Pain Type': {'value': cp, 'risk': 'High' if cp == 3 else 'Moderate' if cp >= 1 else 'Low'},
        'Max Heart Rate': {'value': thalach, 'risk': 'High' if thalach < 120 else 'Moderate' if thalach < 150 else 'Low'},
        'ST Depression': {'value': oldpeak, 'risk': 'High' if oldpeak > 2.0 else 'Moderate' if oldpeak > 1.0 else 'Low'},
        'Heart Blood Flow': {'value': thal, 'risk': 'High' if thal == 3 else 'Moderate' if thal == 2 else 'Low'}
    }
    
    return {
        "risk_category": category,
        "risk_score_percent": risk_percentage,
        "risk_score": risk_percentage,
        "raw_probability": risk_probability,
        "color": color,
        "icon": icon,
        "factors": factors,
        "timestamp": datetime.now().isoformat()
    }

def save_assessment(assessment_data: dict):
    """Save assessment to database."""
    cursor = DB_CONN.cursor()
    risk_score = assessment_data.get('risk_score_percent', 0)
    timestamp = assessment_data.get('timestamp', datetime.now().isoformat())
    age = assessment_data.get('age', 0); cp = assessment_data.get('cp', 0)
    thalach = assessment_data.get('thalach', 0.0); oldpeak = assessment_data.get('oldpeak', 0.0)
    thal = assessment_data.get('thal', 0); risk_category = assessment_data.get('risk_category', 'UNKNOWN')
    session_id = st.session_state.heartrate_data.get('session_id', str(time.time()))
    
    cursor.execute('''
        INSERT INTO assessments (timestamp, age, cp, thalach, oldpeak, thal, risk_score, risk_category, session_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (timestamp, age, cp, thalach, oldpeak, thal, risk_score, risk_category, session_id))
    DB_CONN.commit()

def get_assessment_history(limit=30):
    """Retrieve assessment history from database."""
    cursor = DB_CONN.cursor()
    cursor.execute('SELECT * FROM assessments ORDER BY timestamp DESC LIMIT ?', (limit,))
    return cursor.fetchall()

def save_hr_session(session_id: str, start_time: float, rate_data: list):
    """Save a completed heart rate monitoring session to the database."""
    if not rate_data or len(rate_data) < 2: return 
    cursor = DB_CONN.cursor()
    duration = round(time.time() - start_time, 2)
    avg_hr = round(np.mean(rate_data), 2); max_hr = round(np.max(rate_data), 2)
    min_hr = round(np.min(rate_data), 2); hrv = round(np.std(rate_data), 2)
    data_points_json = json.dumps(rate_data); timestamp = datetime.now().isoformat()
    cursor.execute('''
        INSERT INTO heart_rate_sessions (session_id, timestamp, duration, avg_heart_rate, max_heart_rate, min_heart_rate, hrv, data_points)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (session_id, timestamp, duration, avg_hr, max_hr, min_hr, hrv, data_points_json))
    DB_CONN.commit()

def get_hr_sessions(limit=10):
    """Retrieve recent heart rate sessions from database."""
    cursor = DB_CONN.cursor()
    cursor.execute('''
        SELECT timestamp, duration, avg_heart_rate, max_heart_rate, min_heart_rate, hrv 
        FROM heart_rate_sessions ORDER BY timestamp DESC LIMIT ?
    ''', (limit,))
    return cursor.fetchall()

def get_health_recommendations(risk_data: dict, heart_data: dict) -> dict:
    """Enhanced AI-powered health recommendations."""
    OPENROUTER_KEY = os.getenv('OPENROUTER_KEY')
    if not OPENROUTER_KEY:
        return {"error": "OpenRouter API key not found. Please set it in your `med.env` file."}
    heart_rate = heart_data.get('average_rate', None)
    heart_variability = np.std(list(heart_data['rate'])) if heart_data.get('rate', []) else None
    risk_level = risk_data['risk_category']; risk_score = risk_data['risk_score_percent']
    factors_summary = "\n".join([f"- {name}: {info['value']} (Risk: {info['risk']})" for name, info in risk_data['factors'].items()])
    system_prompt = """You are an advanced AI cardiology assistant. Provide comprehensive, evidence-based health guidance in clear, actionable steps.
    Structure your response in these sections:
    📊 **VITAL SIGNS INTERPRETATION**:
    - Analyze current heart rate and variability, compare to healthy baselines, and identify concerning patterns.
    🎯 **PERSONALIZED RECOMMENDATIONS**:
    - Immediate actions (next 24 hours), Short-term goals (next week), Long-term lifestyle changes (next month).
    📈 **RISK FACTOR BREAKDOWN**:
    - Address each specific risk factor and provide targeted interventions.
    ⚠️ **WARNING SIGNS TO MONITOR**:
    - Specific symptoms to watch for and when to seek immediate medical attention.
    Use clear, empathetic, and actionable language."""
    heart_rate_str = f"{heart_rate:.1f} BPM" if heart_rate is not None else "Not monitored"
    heart_var_str = f"{heart_variability:.2f} ms" if heart_variability is not None else "Not available"
    user_context = f"""PATIENT ASSESSMENT:
    Overall Risk: {risk_level} ({risk_score}%)
    Individual Risk Factors:\n{factors_summary}
    Real-time Vitals:
    - Heart Rate: {heart_rate_str}
    - Heart Rate Variability: {heart_var_str}
    Provide comprehensive health guidance based on this assessment."""
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENROUTER_KEY}", "HTTP-Referer": "https://github.com/", "Content-Type": "application/json"},
            json={"model": "anthropic/claude-3-haiku", "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_context}], "temperature": 0.7},
            timeout=30
        )
        response.raise_for_status() 
        recommendations = response.json()["choices"][0]["message"]["content"]
        return {"success": True, "recommendations": recommendations}
    except requests.exceptions.HTTPError as http_err:
        return {"success": False, "error": f"API Error: {http_err.response.status_code} - {http_err.response.text}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def calculate_health_score(risk_data: dict, heart_data: dict) -> dict:
    """Calculate comprehensive health score."""
    base_score = 100 - risk_data['risk_score_percent']
    hr = heart_data.get('average_rate')
    if hr:
        if 60 <= hr <= 100: hr_score = 10
        elif 50 <= hr < 60 or 100 < hr <= 110: hr_score = 5
        else: hr_score = -10
    else: hr_score = 0
    hrv = np.std(list(heart_data['rate'])) if heart_data.get('rate', []) else None
    hrv_score = 5 if hrv and 20 <= hrv <= 50 else 0
    total_score = max(0, min(100, base_score + hr_score + hrv_score))
    if total_score >= 80: grade = "Excellent"
    elif total_score >= 65: grade = "Good"
    elif total_score >= 50: grade = "Fair"
    else: grade = "Needs Attention"
    return {'score': total_score, 'grade': grade}

def calculate_sim_health_score(risk_data: dict) -> dict:
    """Calculate health score for simulator (no live HR data)."""
    base_score = 100 - risk_data['risk_score_percent']
    total_score = max(0, min(100, base_score)) # No HR/HRV bonus
    if total_score >= 80: grade = "Excellent"
    elif total_score >= 65: grade = "Good"
    elif total_score >= 50: grade = "Fair"
    else: grade = "Needs Attention"
    return {'score': total_score, 'grade': grade}

def export_data_to_csv(data):
    """Export data to CSV."""
    df = pd.DataFrame(data)
    return df.to_csv(index=False)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="CardioFusion Pro",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🩺"
)

# ============================================================================
# ENHANCED CUSTOM CSS STYLING
# ============================================================================
st.markdown("""
    <style>
    /* Modern Website Styling with Sky Blue Theme */
    .stApp {
        background: linear-gradient(180deg, #E3F2FD 0%, #BBDEFB 100%) !important;
    }

    /* Navigation Bar */
    .stTabs {
        background: rgba(255, 255, 255, 0.9) !important;
        padding: 15px 20px 0 20px !important;
        border-radius: 15px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1) !important;
        margin-bottom: 20px !important;
    }

    /* Card containers */
    .card-container, .metric-card, .form-panel {
        background: rgba(255, 255, 255, 0.95) !important;
        border-radius: 15px !important;
        padding: 25px !important;
        border: 1px solid rgba(2, 136, 209, 0.06) !important;
        box-shadow: 0 4px 20px rgba(2, 136, 209, 0.06) !important;
        margin-bottom: 20px !important;
        backdrop-filter: blur(6px);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #2196F3, #1976D2) !important;
        color: #000000 !important;  /* force black text on buttons */
        border: none !important;
        padding: 12px 24px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(33, 150, 243, 0.08) !important;
    }

    /* Force ALL visible text to black for readability */
    :root { --force-black: #000000; }
    .card-title, p, h1, h2, h3, h4, h5, h6,
    .metric-value, .metric-label, .metric-display-label, .metric-display-value,
    .main-header, .sub-header, .card-container, .form-panel, .form-label,
    input, select, textarea, .stTextInput, .stSelectbox, .stMarkdown {
        color: var(--force-black) !important;
        fill: var(--force-black) !important;
    }

    /* Plotly text override */
    .js-plotly-plot svg text, .js-plotly-plot .main-svg text {
        fill: var(--force-black) !important;
        color: var(--force-black) !important;
    }

    /* Inputs and select placeholders */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select {
        color: var(--force-black) !important;
        background-color: white !important;
        border: 1px solid #90CAF9 !important;
        border-radius: 8px !important;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: rgba(255, 255, 255, 0.4); }
    ::-webkit-scrollbar-thumb { background: #90CAF9; border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: #64B5F6; }

    /* Hide Streamlit header/footer */
    #MainMenu, footer, header { visibility: hidden; }
    </style>
""", unsafe_allow_html=True)

# Theme color variables used by Python (prevent NameError) -> set to black
_text = "#000000"         # primary text / plot font color (black)
_muted_color = "#000000"  # muted UI text color used in markup (black)
_plot_bgcolor = 'rgba(0,0,0,0.03)'
_paper_bgcolor = 'rgba(0,0,0,0)'

# Load pipeline
DTWIN_PIPELINE = load_pipeline(PIPELINE_FILE)

# ============================================================================
# HEADER SECTION
# ============================================================================
st.markdown('<h1 class="main-header">🩺 CardioFusion Pro: Advanced Digital Health Platform</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Cardiovascular Health Intelligence & Predictive Analytics</p>', unsafe_allow_html=True)

# ============================================================================
# MAIN NAVIGATION TABS
# ============================================================================
tab1, tab2_sim, tab3_analytics, tab4_trends, tab5_profile, tab6_settings = st.tabs([
    "🏠 Dashboard", "🔬 Digital Twin Lab", "📊 Health Analytics", "📈 Trends & History", "👤 Profile", "⚙️ Settings"
])

# ============================================================================
# TAB 1: DASHBOARD
# ============================================================================
with tab1:
    
    # Key Metric Header
    top_col1, top_col2, top_col3 = st.columns(3)
    with top_col1:
        if 'current_assessment' in st.session_state:
            assmt = st.session_state.current_assessment
            st.markdown(f"""
                <div class="card-container metric-card" style="border-color: {assmt['color']}; background: {assmt['color']}10;">
                    <p style="font-size: 0.9rem; color: var(--muted-color);">Risk Score</p>
                    <h2 class="metric-value" style="color: {assmt['color']}; margin-top: 10px;">{assmt['risk_score_percent']}%</h2>
                    <p style="font-weight: 700; color: {assmt['color']};">{assmt['risk_category']}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="card-container metric-card"><p style="font-size: 0.9rem; color: var(--muted-color);">Risk Score</p><h2 class="metric-value" style="color: var(--muted-color); margin-top: 10px;">N/A</h2><p style="color: var(--muted-color);">Run Assessment</p></div>', unsafe_allow_html=True)

    with top_col2:
        if 'current_assessment' in st.session_state:
            score = calculate_health_score(st.session_state.current_assessment, st.session_state.heartrate_data)
            score_color = "#10b981" if score['score'] >= 70 else "#f59e0b" if score['score'] >= 50 else "#ef4444"
            st.markdown(f"""
                <div class="card-container metric-card" style="border-color: {score_color}; background: {score_color}10;">
                    <p style="font-size: 0.9rem; color: var(--muted-color);">Health Score</p>
                    <h2 class="metric-value" style="color: {score_color}; margin-top: 10px;">{score['score']:.0f}</h2>
                    <p style="font-weight: 700; color: {score_color};">{score['grade']}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="card-container metric-card"><p style="font-size: 0.9rem; color: var(--muted-color);">Health Score</p><h2 class="metric-value" style="color: var(--muted-color); margin-top: 10px;">N/A</h2><p style="color: var(--muted-color);">Run Assessment</p></div>', unsafe_allow_html=True)
            
    with top_col3:
        hr_avg = st.session_state.heartrate_data.get('average_rate')
        hr_val = f"{hr_avg:.1f}" if hr_avg else "N/A"
        hr_sub = "Avg. BPM" if hr_avg else "Start Monitor"
        hr_color = "var(--accent-1)" if hr_avg else "var(--muted-color)"
        st.markdown(f"""
            <div class="card-container metric-card" style="border-color: {hr_color}; background: {hr_color}10;">
                <p style="font-size: 0.9rem; color: var(--muted-color);">Heart Rate</p>
                <h2 class="metric-value" style="color: {hr_color}; margin-top: 10px;">{hr_val}</h2>
                <p style="font-weight: 700; color: {hr_color};">{hr_sub}</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True) 
    st.markdown("### 🎛️ Live Monitoring & Assessment")
    col1, col2, col3 = st.columns([1.5, 1, 1.5])
    
    with col1:
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="card-title">📊 Advanced Heart Rate Monitor</h3>', unsafe_allow_html=True)
        
        monitor_col1, monitor_col2 = st.columns([2, 1])
        with monitor_col1:
            if st.button("🎯 Start/Stop Monitoring", key="monitor_button", use_container_width=True):
                st.session_state.heartrate_data['is_monitoring'] = not st.session_state.heartrate_data['is_monitoring']
                if st.session_state.heartrate_data['is_monitoring']:
                    st.session_state.heartrate_data['start_time'] = time.time()
                    st.session_state.heartrate_data['time'].clear()
                    st.session_state.heartrate_data['rate'].clear()
                    st.session_state.heartrate_data['session_id'] = str(time.time())
                else:
                    if len(st.session_state.heartrate_data['rate']) > 5:
                        save_hr_session(
                            session_id=st.session_state.heartrate_data['session_id'],
                            start_time=st.session_state.heartrate_data['start_time'],
                            rate_data=list(st.session_state.heartrate_data['rate'])
                        )
                st.rerun()

        with monitor_col2:
            if st.session_state.heartrate_data['is_monitoring']:
                st.markdown('<div class="blinking-live">🔴 LIVE</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="idle-status">⚫ IDLE</div>', unsafe_allow_html=True)
        
        if st.session_state.heartrate_data['is_monitoring']:
            current_time = time.time() - st.session_state.heartrate_data['start_time']
            base_rate = 75 + np.sin(current_time / 10) * 5 + np.random.normal(0, 2)
            heart_rate = max(50, min(120, base_rate))
            st.session_state.heartrate_data['time'].append(current_time)
            st.session_state.heartrate_data['rate'].append(heart_rate)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(st.session_state.heartrate_data['time']), y=list(st.session_state.heartrate_data['rate']),
                mode='lines+markers', name='Heart Rate', line=dict(color='#667eea', width=3),
                marker=dict(size=6, color='#764ba2'), fill='tonexty', fillcolor='rgba(102, 126, 234, 0.15)'
            ))
            fig.add_hrect(y0=60, y1=100, fillcolor="rgba(16, 185, 129, 0.1)", 
                         layer="below", line_width=0, annotation_text="Normal Zone")
            fig.update_layout(
                title={'text': '<b>Real-Time Heart Rate Monitoring</b>', 'x': 0.5},
                xaxis_title='<b>Time (seconds)</b>', yaxis_title='<b>Heart Rate (BPM)</b>',
                height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0.03)',
                font=dict(color=_text, size=12), hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            if len(st.session_state.heartrate_data['rate']) > 0:
                st.session_state.heartrate_data['average_rate'] = np.mean(st.session_state.heartrate_data['rate'])
                current_rate = st.session_state.heartrate_data['rate'][-1]
                variability = np.std(list(st.session_state.heartrate_data['rate']))
                max_rate = max(st.session_state.heartrate_data['rate']); min_rate = min(st.session_state.heartrate_data['rate'])
                metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
                metrics = [(current_rate, "CURRENT", "#3b82f6"), (st.session_state.heartrate_data['average_rate'], "AVG", "#10b981"),
                           (variability, "HRV", "#f59e0b"), (max_rate - min_rate, "RANGE", "#8b5cf6")]
                for i, (val, label, color) in enumerate(metrics):
                    with [metrics_col1, metrics_col2, metrics_col3, metrics_col4][i]:
                        st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, {color}15 0%, {color}25 100%); border-color: {color};">
                                <p class="metric-label" style="color: {color}; font-size: 0.85em;">{label}</p>
                                <h2 class="metric-value" style="color: {color};">{val:.1f}</h2>
                                <p style="color: {color}; font-size: 0.8em; margin: 5px 0 0 0;">{'BPM' if i < 2 else 'ms' if i == 2 else 'BPM'}</p>
                            </div>
                        """, unsafe_allow_html=True)
            time.sleep(1)
            st.rerun() 
        else:
            st.info("💡 Click 'Start Monitoring' to begin real-time heart rate tracking")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="card-title">📋 Health Metrics</h3>', unsafe_allow_html=True)
        age = st.slider("Age", 29, 77, st.session_state.user_profile.get('age', 45), key='age')
        cp_map = {0: "Type 1: Typical Angina", 1: "Type 2: Atypical Angina", 2: "Type 3: Non-Anginal Pain", 3: "Type 4: Asymptomatic"}
        cp_value = st.selectbox("Chest Pain Type", options=list(cp_map.keys()), format_func=lambda x: cp_map[x], key='cp')
        
        if st.session_state.heartrate_data['is_monitoring'] and st.session_state.heartrate_data['average_rate'] is not None:
            thalach_default = st.session_state.heartrate_data['average_rate']
            st.success(f"✅ Auto-filled: {thalach_default:.1f} BPM")
        else:
            thalach_default = 150.0
        thalach = st.slider("Max Heart Rate", 70.0, 202.0, thalach_default, 0.1, key='thalach')
        oldpeak = st.slider("ST Depression", 0.0, 6.2, 0.0, 0.1, key='oldpeak')
        
        # --- MODIFIED THALLIUM TEST OPTIONS ---
        thal_map = {
            1: "Normal Blood Flow", 
            2: "Past Heart Damage (Fixed)", 
            3: "Blockage Detected (Reversible)"
        }
        thal_value = st.selectbox("Heart Blood Flow Test", options=list(thal_map.keys()), 
                                 format_func=lambda x: thal_map[x], key='thal')
        # --- END OF MODIFIED BLOCK ---
        
        raw_input = [age, cp_value, thalach, oldpeak, thal_value]
        if st.button("🔍 Assess Risk", type="primary", use_container_width=True):
            st.session_state.current_assessment = get_dtwin_risk_output(raw_input, DTWIN_PIPELINE)
            st.session_state.current_assessment['age'] = age; st.session_state.current_assessment['cp'] = cp_value
            st.session_state.current_assessment['thalach'] = thalach; st.session_state.current_assessment['oldpeak'] = oldpeak
            st.session_state.current_assessment['thal'] = thal_value
            save_assessment(st.session_state.current_assessment)
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col3:
        if 'current_assessment' in st.session_state:
            assessment = st.session_state.current_assessment
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown(f'<h3 class="card-title">{assessment["icon"]} Risk Assessment</h3>', unsafe_allow_html=True)
            health_score = calculate_health_score(assessment, st.session_state.heartrate_data)
            score_color = "#10b981" if health_score['score'] >= 70 else "#f59e0b" if health_score['score'] >= 50 else "#ef4444"
            st.markdown(f"""
                <div style="text-align: center; margin: 20px 0;">
                    <div class="health-score-circle" style="background: linear-gradient(135deg, {score_color} 0%, {score_color}dd 100%);">
                        {health_score['score']:.0f}
                    </div>
                    <h3 style="margin-top: 15px; color: {score_color}; font-weight: 700;">{health_score['grade']}</h3>
                    <p style="color: var(--muted-color);">Health Score</p>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background: {assessment['color']}15; padding: 24px; border-radius: 16px; border: 3px solid {assessment['color']}; text-align: center; margin: 20px 0;">
                    <h2 style="color: {assessment['color']}; font-size: 4em; font-weight: 800; margin: 0;">{assessment['risk_score_percent']}%</h2>
                    <p style="color: {assessment['color']}; font-size: 1.5em; font-weight: 700; margin: 10px 0 0 0;">{assessment['risk_category']}</p>
                </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">🎯 Risk Assessment</h3>', unsafe_allow_html=True)
            st.info("👆 Enter your health metrics and click 'Assess Risk' to see your results here.")
            st.markdown("</div>", unsafe_allow_html=True)
    
    if 'current_assessment' in st.session_state:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### 🔬 In-Depth Analysis & Recommendations")
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">📊 Risk Factor Breakdown</h3>', unsafe_allow_html=True)
            assessment = st.session_state.current_assessment
            for factor_name, factor_info in assessment['factors'].items():
                risk_class = 'factor-high' if factor_info['risk'] == 'High' else 'factor-moderate' if factor_info['risk'] == 'Moderate' else 'factor-low'
                st.markdown(f"""
                    <div style="padding: 15px; margin: 10px 0; background: var(--glass-bg); border-radius: 12px; border: 1px solid var(--glass-border);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 600; color: var(--text-color);">{factor_name}</span>
                            <span class="factor-pill {risk_class}">{factor_info['risk']} Risk</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col_right:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">🤖 AI Health Insights</h3>', unsafe_allow_html=True)
            if st.button("🔄 Get Fresh Recommendations", use_container_width=True):
                st.session_state.loading_recommendations = True
            if 'loading_recommendations' in st.session_state and st.session_state.loading_recommendations:
                with st.spinner("🤖 AI is analyzing your health data..."):
                    recommendation_result = get_health_recommendations(st.session_state.current_assessment, st.session_state.heartrate_data)
                    if recommendation_result.get("success", False):
                        st.session_state.recommendations = recommendation_result["recommendations"]
                    else:
                        st.session_state.recommendations = f"**Error:** {recommendation_result.get('error', 'Could not get recommendations.')}"
                    st.session_state.loading_recommendations = False
                    st.rerun()
            if 'recommendations' in st.session_state:
                st.markdown(f"""
                    <div style="background: var(--glass-bg); border: 1px solid var(--glass-border); padding: 20px; border-radius: 12px; line-height: 1.8; color: var(--text-color); max-height: 400px; overflow-y: auto;">
                        {st.session_state.recommendations.replace(chr(10), '<br>')}
                    </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# TAB 2: DIGITAL TWIN LAB (NEW FEATURE)
# ============================================================================
with tab2_sim:
    st.markdown("### 🔬 Digital Twin Risk Lab")
    st.markdown("Compare your current assessment to a 'Digital Twin' to see how changes could impact your health.")
    
    if 'current_assessment' not in st.session_state:
        st.warning("⚠️ Please complete a risk assessment on the **Dashboard** tab first to use the Digital Twin Lab.")
    else:
        # Get current assessment data
        assessment = st.session_state.current_assessment
        current_health_score = calculate_health_score(assessment, st.session_state.heartrate_data)
        
        cp_map = {0: "Type 1: Typical Angina", 1: "Type 2: Atypical Angina", 2: "Type 3: Non-Anginal Pain", 3: "Type 4: Asymptomatic"}
        thal_map = {1: "Normal Blood Flow", 2: "Past Heart Damage (Fixed)", 3: "Blockage Detected (Reversible)"}
        
        col1, col2 = st.columns(2)
        
        # --- LEFT COLUMN: CURRENT SELF ---
        with col1:
            st.markdown('<div class="card-container" style="background: var(--glass-bg);">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">👤 Current Self (Last Assessment)</h3>', unsafe_allow_html=True)
            
            # Display read-only metrics
            st.markdown(f"""
                <div class="metric-display"><span class="metric-display-label">Age: </span><span class="metric-display-value">{assessment['age']}</span></div>
                <div class="metric-display"><span class="metric-display-label">Chest Pain Type: </span><span class="metric-display-value">{cp_map.get(assessment['cp'], 'N/A')}</span></div>
                <div class="metric-display"><span class="metric-display-label">Max Heart Rate: </span><span class="metric-display-value">{assessment['thalach']:.1f}</span></div>
                <div class="metric-display"><span class="metric-display-label">ST Depression: </span><span class="metric-display-value">{assessment['oldpeak']:.1f}</span></div>
                <div class="metric-display"><span class="metric-display-label">Heart Blood Flow Test: </span><span class="metric-display-value">{thal_map.get(assessment['thal'], 'N/A')}</span></div>
            """, unsafe_allow_html=True)
            
            st.markdown("<hr>", unsafe_allow_html=True)
            
            # Current Risk
            score_color = "#10b981" if current_health_score['score'] >= 70 else "#f59e0b" if current_health_score['score'] >= 50 else "#ef4444"
            st.markdown(f"""
                <div style="text-align: center; margin: 10px 0;">
                    <div class="health-score-circle" style="background: linear-gradient(135deg, {score_color} 0%, {score_color}dd 100%); width: 120px; height: 120px; font-size: 2rem;">
                        {current_health_score['score']:.0f}
                    </div>
                    <h4 style="margin-top: 10px; color: {score_color}; font-weight: 700;">{current_health_score['grade']}</h4>
                    <p style="color: var(--muted-color); font-size: 0.9rem;">Health Score</p>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background: {assessment['color']}15; padding: 20px; border-radius: 16px; border: 2px solid {assessment['color']}; text-align: center; margin: 10px 0;">
                    <h3 style="color: {assessment['color']}; font-size: 2.5em; font-weight: 800; margin: 0;">{assessment['risk_score_percent']}%</h3>
                    <p style="color: {assessment['color']}; font-size: 1.1em; font-weight: 700; margin: 5px 0 0 0;">{assessment['risk_category']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)

        # --- RIGHT COLUMN: SIMULATED TWIN ---
        with col2:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">🤖 Simulated Twin (Adjust Me)</h3>', unsafe_allow_html=True)
            
            # Sliders for simulation
            sim_age = st.slider("Age", 29, 77, assessment['age'], key='sim_age')
            sim_cp = st.selectbox("Chest Pain Type", options=list(cp_map.keys()), 
                                 format_func=lambda x: cp_map[x], key='sim_cp', index=assessment['cp'])
            sim_thalach = st.slider("Max Heart Rate", 70.0, 202.0, assessment['thalach'], 0.1, key='sim_thalach')
            sim_oldpeak = st.slider("ST Depression", 0.0, 6.2, assessment['oldpeak'], 0.1, key='sim_oldpeak')
            sim_thal = st.selectbox("Heart Blood Flow Test", options=list(thal_map.keys()), 
                                  format_func=lambda x: thal_map[x], key='sim_thal', index=max(0, assessment['thal'] - 1))
            
            st.markdown("<hr>", unsafe_allow_html=True)
            
            # Run simulation live
            sim_input = [sim_age, sim_cp, sim_thalach, sim_oldpeak, sim_thal]
            sim_assessment = get_dtwin_risk_output(sim_input, DTWIN_PIPELINE)
            sim_health_score = calculate_sim_health_score(sim_assessment) # Use sim-specific function
            
            # Simulated Risk
            score_color = "#10b981" if sim_health_score['score'] >= 70 else "#f59e0b" if sim_health_score['score'] >= 50 else "#ef4444"
            st.markdown(f"""
                <div style="text-align: center; margin: 10px 0;">
                    <div class="health-score-circle" style="background: linear-gradient(135deg, {score_color} 0%, {score_color}dd 100%); width: 120px; height: 120px; font-size: 2rem;">
                        {sim_health_score['score']:.0f}
                    </div>
                    <h4 style="margin-top: 10px; color: {score_color}; font-weight: 700;">{sim_health_score['grade']}</h4>
                    <p style="color: var(--muted-color); font-size: 0.9rem;">Simulated Health Score</p>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background: {sim_assessment['color']}15; padding: 20px; border-radius: 16px; border: 2px solid {sim_assessment['color']}; text-align: center; margin: 10px 0;">
                    <h3 style="color: {sim_assessment['color']}; font-size: 2.5em; font-weight: 800; margin: 0;">{sim_assessment['risk_score_percent']}%</h3>
                    <p style="color: {sim_assessment['color']}; font-size: 1.1em; font-weight: 700; margin: 5px 0 0 0;">{sim_assessment['risk_category']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)

        # --- BOTTOM ROW: FACTOR BREAKDOWN COMPARISON ---
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### 🔬 Factor Breakdown Comparison")
        
        break_col1, break_col2 = st.columns(2)
        
        with break_col1:
            st.markdown('<div class="card-container" style="background: var(--glass-bg);">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">Current Factors</h3>', unsafe_allow_html=True)
            for factor_name, factor_info in assessment['factors'].items():
                risk_class = 'factor-high' if factor_info['risk'] == 'High' else 'factor-moderate' if factor_info['risk'] == 'Moderate' else 'factor-low'
                st.markdown(f"""
                    <div style="padding: 10px; margin: 8px 0; background: var(--glass-bg); border-radius: 12px; border: 1px solid var(--glass-border);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 600; color: var(--text-color);">{factor_name}</span>
                            <span class="factor-pill {risk_class}">{factor_info['risk']} Risk</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with break_col2:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">Simulated Factors</h3>', unsafe_allow_html=True)
            for factor_name, factor_info in sim_assessment['factors'].items():
                risk_class = 'factor-high' if factor_info['risk'] == 'High' else 'factor-moderate' if factor_info['risk'] == 'Moderate' else 'factor-low'
                st.markdown(f"""
                    <div style="padding: 10px; margin: 8px 0; background: var(--glass-bg); border-radius: 12px; border: 1px solid var(--glass-border);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 600; color: var(--text-color);">{factor_name}</span>
                            <span class="factor-pill {risk_class}">{factor_info['risk']} Risk</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# TAB 3: HEALTH ANALYTICS
# ============================================================================
with tab3_analytics:
    st.markdown("### 📊 Advanced Health Analytics")
    
    if 'current_assessment' not in st.session_state:
        st.warning("⚠️ Please complete a risk assessment on the Dashboard tab first to view analytics.")
    else:
        assessment = st.session_state.current_assessment
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">📈 Risk Factor Impact</h3>', unsafe_allow_html=True)
            factors_df = pd.DataFrame({
                'Factor': list(assessment['factors'].keys()),
                'Risk Level': [info['risk'] for info in assessment['factors'].values()],
                'Value': [info['value'] for info in assessment['factors'].values()]
            })
            risk_map = {'High': 3, 'Moderate': 2, 'Low': 1}
            factors_df['Risk Score'] = factors_df['Risk Level'].map(risk_map)
            fig = px.bar(
                factors_df, x='Factor', y='Risk Score', color='Risk Level',
                color_discrete_map={'High': '#ef4444', 'Moderate': '#f59e0b', 'Low': '#10b981'},
                title="Individual Risk Factor Analysis"
            )
            fig.update_layout(
                height=400, showlegend=False, paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0.03)', font_color=_text
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="card-container">', unsafe_allow_html=True)
            st.markdown('<h3 class="card-title">🎯 Risk Distribution</h3>', unsafe_allow_html=True)
            risk_counts = factors_df['Risk Level'].value_counts()
            fig = px.pie(
                values=risk_counts.values, names=risk_counts.index,
                color_discrete_map={'High': '#ef4444', 'Moderate': '#f59e0b', 'Low': '#10b981'},
                hole=0.4
            )
            fig.update_layout(height=400, paper_bgcolor='rgba(0,0,0,0)', font_color=_text)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="card-title">📊 Comparison with Population Norms</h3>', unsafe_allow_html=True)
        age = assessment['age']; thalach = assessment['thalach']
        normal_ranges = {
            'Age': {'user': age, 'normal_min': 30, 'normal_max': 70, 'optimal': 45},
            'Max Heart Rate': {'user': thalach, 'normal_min': 120, 'normal_max': 180, 'optimal': 150},
            'ST Depression': {'user': assessment['oldpeak'], 'normal_min': 0, 'normal_max': 1.0, 'optimal': 0}
        }
        comparison_data = []
        for metric, values in normal_ranges.items():
            status = 'Optimal' if values['normal_min'] <= values['user'] <= values['normal_max'] else 'Outside Range'
            comparison_data.append({
                'Metric': metric, 'Your Value': values['user'],
                'Normal Range': f"{values['normal_min']} - {values['normal_max']}",
                'Status': status
            })
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# TAB 4: TRENDS & HISTORY
# ============================================================================
with tab4_trends:
    st.markdown("### 📈 Historical Trends & Analysis")
    
    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    st.markdown('<h3 class="card-title">📊 Risk Assessments History</h3>', unsafe_allow_html=True)
    history = get_assessment_history(50)
    
    if len(history) == 0:
        st.info("📊 No assessment history yet. Complete assessments on the Dashboard to see trends here.")
    else:
        history_df = pd.DataFrame(history, columns=[
            'ID', 'Timestamp', 'Age', 'CP', 'Thalach', 'Oldpeak', 'Thal', 
            'Risk Score', 'Risk Category', 'Session ID'
        ])
        history_df['Timestamp'] = pd.to_datetime(history_df['Timestamp']).dt.tz_localize(None) # Ensure no timezone issues
        history_df = history_df.sort_values('Timestamp')
        
        fig = px.line(
            history_df, x='Timestamp', y='Risk Score', markers=True,
            title="Risk Score Over Time", color_discrete_sequence=['#667eea']
        )
        fig.add_hline(y=65, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
        fig.add_hline(y=35, line_dash="dash", line_color="orange", annotation_text="Medium Risk Threshold")
        fig.update_layout(
            height=400, paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0.03)', font_color=_text
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.markdown("#### Recent Assessments")
        recent_df = history_df[['Timestamp', 'Risk Score', 'Risk Category']].tail(10)
        recent_df['Timestamp'] = recent_df['Timestamp'].dt.strftime('%Y-%m-%d %H:%M')
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    st.markdown('<h3 class="card-title">💓 Recent Monitoring Sessions</h3>', unsafe_allow_html=True)
    sessions = get_hr_sessions(10)
    
    if len(sessions) == 0:
        st.info("⏱️ No monitoring sessions saved yet. Start and stop the monitor on the Dashboard to save a session.")
    else:
        sessions_df = pd.DataFrame(sessions, columns=[
            'Timestamp', 'Duration (s)', 'Avg HR', 'Max HR', 'Min HR', 'HRV (ms)'
        ])
        sessions_df['Timestamp'] = pd.to_datetime(sessions_df['Timestamp']).dt.strftime('%Y-%m-%d %H:%M')
        st.dataframe(sessions_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📥 Data Export")
    exp_col1, exp_col2 = st.columns(2)
    
    with exp_col1:
        if len(history) > 0:
            csv_data = export_data_to_csv(history_df)
            st.download_button(
                label="📥 Export Assessment History (CSV)",
                data=csv_data,
                file_name=f"heart_health_history_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.button("📥 Export Assessment History (CSV)", use_container_width=True, disabled=True)
    
    with exp_col2:
        if len(history) > 0:
            avg_risk = history_df['Risk Score'].mean()
            latest_risk = history_df['Risk Score'].iloc[-1]
            trend = "improving" if latest_risk < avg_risk else "worsening"
            report = f"""
# Heart Health Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
## Summary Statistics
- Total Assessments: {len(history_df)}
- Average Risk Score: {avg_risk:.1f}%
- Latest Risk Score: {latest_risk:.1f}%
- Trend: {trend}
"""
            st.download_button(
                label="📊 Generate Summary Report (TXT)",
                data=report,
                file_name=f"health_report_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        else:
            st.button("📊 Generate Summary Report (TXT)", use_container_width=True, disabled=True)


# ============================================================================
# TAB 5: PROFILE
# ============================================================================
with tab5_profile:
    st.markdown("### 👤 User Profile")
    col_left, col_right = st.columns([1.1, 1])

    # LEFT: editable profile form
    with col_left:
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="card-title">👤 Personal Information</h3>', unsafe_allow_html=True)

        name = st.text_input("Name", value=st.session_state.user_profile['name'], key="profile_name")
        gender = st.selectbox(
            "Gender",
            ["Not specified", "Male", "Female", "Other"],
            index=["Not specified", "Male", "Female", "Other"].index(st.session_state.user_profile['gender']),
            key="profile_gender"
        )
        age_input = st.number_input("Age", min_value=18, max_value=100, value=st.session_state.user_profile['age'], key="profile_age")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        if st.button("💾 Save Profile", use_container_width=True, key="save_profile_btn"):
            st.session_state.user_profile.update({'name': name, 'gender': gender, 'age': age_input})
            st.success("✅ Profile saved successfully!")
            st.experimental_rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    # RIGHT: health statistics, blocks and downloads
    with col_right:
        st.markdown('<div class="card-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="card-title">📊 Health Statistics</h3>', unsafe_allow_html=True)

        # Last refreshed time
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        st.markdown(f"<div style='color:{_text}; font-weight:600; margin-bottom:8px;'>Last refreshed: {now_str}</div>", unsafe_allow_html=True)

        history = get_assessment_history(100)
        if history:
            total_assessments = len(history)
            avg_risk = np.mean([h[7] for h in history])
            last_assessment_ts = pd.to_datetime(history[0][1]).strftime('%Y-%m-%d %H:%M')
            last_risk = history[0][7]

            # Metric blocks row
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Assessments", total_assessments)
            m2.metric("Average Risk Score", f"{avg_risk:.1f}%")
            m3.metric("Latest Risk", f"{last_risk:.1f}")

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # Removed color swatches block as requested
            # (previously displayed Primary / Muted / Accent color swatches)

            # Small table of most recent entries and CSV download
            recent_df = pd.DataFrame(history, columns=[
                'ID', 'Timestamp', 'Age', 'CP', 'Thalach', 'Oldpeak', 'Thal',
                'Risk Score', 'Risk Category', 'Session ID'
            ])
            recent_df['Timestamp'] = pd.to_datetime(recent_df['Timestamp']).dt.strftime('%Y-%m-%d %H:%M')
            st.markdown("**Recent Assessments**")
            st.dataframe(recent_df.head(6), use_container_width=True)

            csv_data = export_data_to_csv(recent_df)
            st.download_button(
                label="📥 Export Recent Assessments (CSV)",
                data=csv_data,
                file_name=f"assessments_recent_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:
            st.info("Complete assessments to see statistics here")

        st.markdown("</div>", unsafe_allow_html=True)

    # Below profile: reports & downloads full-width
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    st.markdown('<h3 class="card-title">📄 Medical Reports & Documents</h3>', unsafe_allow_html=True)

    # Generate full text medical report and provide downloads (TXT + simple PDF via text->bytes)
    if 'current_assessment' in st.session_state:
        if st.button("🔄 Generate Medical Report", key="gen_report_btn", use_container_width=False):
            report_text = generate_detailed_medical_report(
                st.session_state.user_profile,
                st.session_state.current_assessment,
                st.session_state.heartrate_data
            )
            st.session_state._latest_report = report_text

        if ' _latest_report' in st.session_state:
            # ensure we use consistent key (trim leading space if accidentally set)
            pass

    # Use stored report if present, else generate preview on demand
    report_text = st.session_state.get('_latest_report', None)
    if not report_text and 'current_assessment' in st.session_state:
        report_text = generate_detailed_medical_report(
            st.session_state.user_profile,
            st.session_state.current_assessment,
            st.session_state.heartrate_data
        )
        st.session_state['_latest_report'] = report_text

    if report_text:
        col_txt, col_pdf = st.columns([1,1])
        with col_txt:
            st.markdown("**Preview (plain text)**")
            with st.expander("👀 Preview Report"):
                st.code(report_text)

            st.download_button(
                label="📥 Download Medical Report (TXT)",
                data=report_text,
                file_name=f"medical_report_{st.session_state.user_profile.get('name','user')}_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col_pdf:
            # simple PDF-like download: convert text to bytes and serve with .txt mime (true PDF generation would need reportlab/weasy)
            pdf_bytes = report_text.encode('utf-8')
            st.markdown("**Quick Download**")
            st.download_button(
                label="📥 Download Medical Report (TXT copy)",
                data=pdf_bytes,
                file_name=f"medical_report_{st.session_state.user_profile.get('name','user')}_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="application/octet-stream",
                use_container_width=True
            )
    else:
        st.info("Generate a medical report after running an assessment to enable downloads.")

    # Profile summary download
    profile_summary = f"""HEALTH PROFILE SUMMARY
Name: {st.session_state.user_profile['name']}
Age: {st.session_state.user_profile['age']}
Gender: {st.session_state.user_profile['gender']}
Last Refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    st.download_button(
        label="📥 Download Profile Summary",
        data=profile_summary,
        file_name=f"profile_summary_{st.session_state.user_profile.get('name','user')}_{datetime.now().strftime('%Y%m%d')}.txt",
        mime="text/plain",
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)
# ============================================================================
# TAB 6: SETTINGS
# ============================================================================
with tab6_settings:
    st.markdown("### ⚙️ Application Settings")
    
    st.markdown('<div class="card-container">', unsafe_allow_html=True)
    st.markdown('<h3 class="card-title">🔧 Preferences</h3>', unsafe_allow_html=True)
    
    theme_options = ['Light', 'Dark', 'Auto']
    current_theme_index = theme_options.index(st.session_state.get('app_theme', 'Light'))
    theme = st.selectbox("Theme", theme_options, index=current_theme_index)
    
    if theme != st.session_state.app_theme:
        st.session_state.app_theme = theme
        st.rerun()
    
    notifications = st.checkbox("Enable Notifications", value=True)
    auto_save = st.checkbox("Auto-save Assessments", value=True)
    
    st.markdown("---")
    st.markdown("### ⚠️ Danger Zone")
    
    if st.button("🗑️ Clear All History", type="secondary", use_container_width=True):
        if st.button("Are you sure? This cannot be undone.", type="primary", use_container_width=True, key="confirm_delete"):
            cursor = DB_CONN.cursor()
            cursor.execute("DELETE FROM assessments")
            cursor.execute("DELETE FROM heart_rate_sessions") # Also clear the new table
            DB_CONN.commit()
            st.success("✅ All history cleared")
            if 'current_assessment' in st.session_state:
                del st.session_state['current_assessment']
            if 'recommendations' in st.session_state:
                del st.session_state['recommendations']
            st.rerun()
    
    st.markdown("</div>", unsafe_allow_html=True)

import time

def safe_rerun():
    """Rerun Streamlit across versions. Fallbacks to changing query params + stop."""
    try:
        st.experimental_rerun()
    except Exception:
        try:
            st.experimental_set_query_params(_refresh=int(time.time()))
        except Exception:
            pass
        st.stop()