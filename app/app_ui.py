import streamlit as st
import requests
import json

# Page Configuration
st.set_page_config(page_title="Brain Rot Detector", page_icon="🧠", layout="centered")

st.title("🧠 Brain Rot & Digital Addiction Detector")
st.markdown("### Discover the impact of social media on your mental health")

# --- Input Form ---
with st.form("prediction_form"):
    st.header("Personal Information")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=10, max_value=100, value=25)
        gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
        education = st.selectbox("Education Level", options=[1, 2, 3, 4], format_func=lambda x: {1:"High School", 2:"Bachelor's", 3:"Master's", 4:"PhD"}.get(x, x))
    
    with col2:
        social_hours = st.number_input("Daily Social Media Hours", 0.0, 24.0, 3.0)
        screen_hours = st.number_input("Total Daily Screen Time", 0.0, 24.0, 6.0)
        tech_pref = st.selectbox("Tech Preference", [0, 1], format_func=lambda x: "Work" if x == 0 else "Entertainment")

    st.markdown("---")
    st.header("  Psychological & Behavioral Assessment")
    
    col3, col4 = st.columns(2)
    with col3:
        excessive = st.slider("Do you feel your usage is excessive? (1-5)", 1, 5, 3)
        mood_change = st.slider("Do you notice mood changes? (1-5)", 1, 5, 3)
        focus_level = st.slider("Focus Level (1=Very Poor, 5=Excellent)", 1, 5, 3)
        concern_level = st.slider("Anxiety level regarding technology", 1, 5, 2)

    with col4:
        social_effect = st.slider("Impact on social relationships", 1, 5, 2)
        concentration_diff = st.slider("Difficulty concentrating?", 1, 5, 3)
        distraction_freq = st.slider("Frequency of distraction", 1, 5, 3)
        mental_concern = st.slider("Impact on mental health", 1, 5, 3)

    st.markdown("---")
    st.header("  Platforms")
    
    platforms_text = st.text_input("Platforms used (comma separated)", "facebook, tiktok, instagram")
    strategies_text = st.text_input("Coping strategies (if any)", "reading, gym")
    
    # Default/Hidden values
    apps_fatigue = 0 
    uses_strategies = 1 if strategies_text.strip() else 0

    # Submit Button
    submit_button = st.form_submit_button("🔍 Analyze Result")

# --- On Button Click ---
if submit_button:
    # Prepare payload matches API structure
    payload = {
        "age": age,
        "gender": gender,
        "education_level": education,
        "social_media_hours": social_hours,
        "tech_use_preference": tech_pref,
        "screen_time_hours": screen_hours,
        "excessive_use": excessive,
        "social_relationship_effect": social_effect,
        "mood_change": mood_change,
        "focus_level": focus_level,
        "concentration_difficulty": concentration_diff,
        "distraction_frequency": distraction_freq,
        "concern_level": concern_level,
        "mental_health_concern_score": mental_concern,
        "apps_reduce_fatigue": apps_fatigue,
        "uses_strategies": uses_strategies,
        "platforms_primary": platforms_text,
        "strategies_description": strategies_text
    }

    try:
        # Send request to local API
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            
            st.success("Analysis Successful! ✅")
            
            # Display metrics
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.metric("Prediction", result["prediction"])
            with col_res2:
                st.metric("Risk Percentage", result["risk_percentage"])
            
            if result["prediction"] == "Possible Digital Addiction":
                st.error("Result indicates potential digital addiction. Reducing usage hours is recommended.")
            else:
                st.balloons()
                st.info(" Your usage appears healthy and balanced. Keep it up!")
                
        else:
            st.error(f"Error connecting to server: {response.text}")
            
    except Exception as e:
        st.error(f"Ensure main.py is running in the background! \nError: {e}")