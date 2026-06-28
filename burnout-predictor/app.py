

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os



st.set_page_config(
    page_title="Student Burnout Predictor",
    page_icon="🧠",
    layout="centered"
)


st.markdown("""
<style>


@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');


html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}


#MainMenu, footer, header { visibility: hidden; }


.stApp {
    background: #0A0A0A;
}


.hero {
    background: #111111;           
    border: 1px solid #2A2A2A;     
    border-radius: 16px;           
    padding: 2.2rem 2rem;          
    text-align: center;            
    margin-bottom: 1.5rem;         
}

.hero-badge {
    display: inline-block;
    background: #1A1A1A;
    border: 1px solid #333;
    border-radius: 99px;           
    padding: 5px 16px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;        
    text-transform: uppercase;
    color: #AAAAAA;
    margin-bottom: 1rem;
}


.hero h1 {
    font-size: 2rem;
    font-weight: 800;              
    color: #FFFFFF;
    margin: 0 0 0.5rem;
    letter-spacing: -0.02em;       
    line-height: 1.2;
}


.hero p {
    font-size: 0.9rem;
    color: #666666;
    margin: 0;
}

.section-card {
    background: #111111;
    border: 1px solid #222222;
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    margin-bottom: 1rem;
}


.section-title {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #FFFFFF;
    margin-bottom: 1.1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #222; 
}


.stSlider label {
    font-size: 0.82rem !important; 
    font-weight: 700 !important;
    color: #CCCCCC !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

.stSlider [data-testid="stThumbValue"] {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}


.stSlider [data-baseweb="slider"] [role="slider"] {
    background: #FFFFFF !important;
    border: 2px solid #FFFFFF !important;
}


.stProgress > div > div > div {
    background: #FFFFFF !important;
    border-radius: 99px;
}

.stButton > button {
    width: 100%;
    background: #FFFFFF !important;
    color: #000000 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.85rem !important;
    font-size: 1rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    transition: all 0.15s ease;   
}
.stButton > button:hover {
    background: #E0E0E0 !important;
    transform: translateY(-1px);   
}


.result-box {
    border-radius: 14px;
    padding: 2rem 1.5rem;
    text-align: center;
    margin-top: 1.5rem;
    border: 1px solid #333;
}


.result-emoji { font-size: 2.8rem; }

.result-title {
    font-size: 1.6rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0.5rem 0 0.3rem;
}

.result-msg {
    font-size: 0.88rem;
    color: #888888;
}

.metrics-row {
    display: flex;               /* lay items side by side */
    gap: 10px;                   /* space between boxes */
    margin-top: 1.4rem;
}

/* Individual metric box */
.metric-box {
    flex: 1;                     /* all boxes share equal width */
    background: #0A0A0A;
    border-radius: 10px;
    padding: 0.8rem 0.5rem;
    border: 1px solid #222;
}

/* Big number inside metric box */
.metric-val {
    font-size: 1.3rem;
    font-weight: 800;
    color: #FFFFFF;
}

/* Small label below the number */
.metric-lbl {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #555555;
    margin-top: 3px;
}

</style>
""", unsafe_allow_html=True)




BASE_DIR = os.path.dirname(os.path.abspath(__file__))



@st.cache_resource
def load_artifacts():
    model         = joblib.load(os.path.join(BASE_DIR, 'burnout_model.pkl'))
    scaler        = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
    le            = joblib.load(os.path.join(BASE_DIR, 'label_encoder.pkl'))
    feature_names = joblib.load(os.path.join(BASE_DIR, 'feature_names.pkl'))
    return model, scaler, le, feature_names

model, scaler, le, feature_names = load_artifacts()



st.markdown("""
<div class="hero">
    <div class="hero-badge">⚡ ML-Powered Assessment</div>
    <h1>Student Burnout<br>Predictor</h1>
    <p>Rate each factor from 0 (none) to 5 (extreme) to assess your risk</p>
</div>
""", unsafe_allow_html=True)



groups = {
    "🧠  Mental Health": [
        "anxiety_level",          # how anxious the student feels
        "depression",             # depression score
        "mental_health_history",  # past mental health issues (0 or 1)
        "self_esteem",            # confidence level (higher = better)
    ],
    "😴  Lifestyle & Body": [
        "sleep_quality",          # quality of sleep
        "headache",               # frequency of headaches
        "blood_pressure",         # blood pressure level
        "breathing_problem",      # breathing issues
    ],
    "🎓  Academic Pressure": [
        "academic_performance",   # current grades/performance
        "study_load",             # how much studying they do
        "future_career_concerns", # worry about future career
    ],
    "🏠  Environment": [
        "noise_level",            # noise in living/study space
        "living_conditions",      # quality of where they live
        "safety",                 # feeling of personal safety
        "basic_needs",            # food, water, shelter coverage
    ],
    "👥  Social Factors": [
        "social_support",               # support from friends/family
        "peer_pressure",                # pressure from peers
        "teacher_student_relationship", # relationship with teachers
        "extracurricular_activities",   # involvement in activities
        "bullying",                     # experience of bullying
    ],
}



user_input = {}  # will store {feature_name: slider_value} for all 20
filled     = 0   # counts how many sliders have been moved from 0

for group_name, features in groups.items():

    # Only include features that actually exist in our model
    # (safety check in case feature_names.pkl differs)
    active = [f for f in features if f in feature_names]
    if not active:
        continue

    # Open the section card div with the title
    st.markdown(
        f'<div class="section-card"><div class="section-title">{group_name}</div>',
        unsafe_allow_html=True
    )

    # Create 2 columns for side-by-side sliders
    col1, col2 = st.columns(2)

    for i, feat in enumerate(active):
        # Convert "anxiety_level" → "ANXIETY LEVEL" for display
        label = feat.replace("_", " ").upper()

        # Even index → left column, Odd index → right column
        col = col1 if i % 2 == 0 else col2

        with col:
            val = st.slider(
                label,
                min_value=0,
                max_value=5,
                value=0,
                key=feat           # unique key = feature name
            )
            user_input[feat] = val # store the value

            if val > 0:
                filled += 1        # track how many are rated

    # Close the section card div
    st.markdown('</div>', unsafe_allow_html=True)



st.caption(f"**{filled} / {len(feature_names)} features rated**")
st.progress(min(filled / len(feature_names), 1.0))
st.markdown("<br>", unsafe_allow_html=True)



if st.button("PREDICT BURNOUT RISK →"):

    # Step 9a: Build input DataFrame in EXACT training column order
    input_df = pd.DataFrame([user_input])[feature_names]

    # Step 9b: Scale using the saved scaler
    # scaler.transform() — NOT fit_transform()!
    # fit_transform() learns new stats. transform() uses saved stats.
    input_scaled = scaler.transform(input_df)

    # Step 9c: Get prediction and confidence
    prediction = model.predict(input_scaled)
    proba      = model.predict_proba(input_scaled)[0]

    # Step 9d: Extract raw integer label (0, 1, or 2)
    # int() converts numpy int to Python int
    raw_label  = int(prediction[0])
    confidence = round(float(max(proba)) * 100)

    
    risk_map = {
        0: (
            "LOW RISK",
            "#0D1A0D",             # very dark green background
            "#00FF88",             # bright green accent
            "🟢",
            "You're managing well! Keep maintaining your healthy habits and routines."
        ),
        1: (
            "HIGH RISK",
            "#1A0A00",             # very dark orange background
            "#FF5C00",             # bright orange accent
            "🔴",
            "Please prioritize rest and consider speaking to a counselor or trusted person."
        ),
        2: (
            "MEDIUM RISK",
            "#1A1400",             # very dark yellow background
            "#FFD600",             # bright yellow accent
            "🟡",
            "Worth monitoring. Small changes in sleep and social support can help."
        ),
    }

    # Unpack the tuple for this prediction
    title, card_bg, accent, emoji, msg = risk_map[raw_label]

    # Step 9e: Render the result card using HTML
    # f-string lets us inject Python variables into HTML strings
    # {accent} → the color hex, {confidence} → the number, etc.
    st.markdown(f"""
    <div class="result-box" style="background:{card_bg}; border-color:{accent}40;">
        <div class="result-emoji">{emoji}</div>
        <div class="result-title" style="color:{accent}">{title}</div>
        <div class="result-msg">{msg}</div>
        <div class="metrics-row">
            <div class="metric-box">
                <div class="metric-val" style="color:{accent}">{confidence}%</div>
                <div class="metric-lbl">Confidence</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{user_input.get('sleep_quality', 0)}/5</div>
                <div class="metric-lbl">Sleep quality</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{user_input.get('anxiety_level', 0)}/5</div>
                <div class="metric-lbl">Anxiety level</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{user_input.get('social_support', 0)}/5</div>
                <div class="metric-lbl">Social support</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Show balloons animation only for low risk — a fun reward!
    if raw_label == 0:
        st.balloons()

