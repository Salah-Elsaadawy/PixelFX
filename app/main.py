from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np
import re
from pathlib import Path

# --- 1. (Load Artifacts) ---
# Get project root (parent of app directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

try:
    with open(ARTIFACTS_DIR / "best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ARTIFACTS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(ARTIFACTS_DIR / "feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    with open(ARTIFACTS_DIR / "threshold_info.pkl", "rb") as f:
        threshold_info = pickle.load(f)
        OPTIMAL_THRESHOLD = threshold_info['optimal_threshold']
except FileNotFoundError as e:
    raise RuntimeError(f" Error loading artifacts: {e}. Make sure the 'artifacts' folder exists at the project root.")

app = FastAPI(title="Brain Rot Prediction API", version="1.0")

# --- 2.  UI (Input Schema) ---
class UserInput(BaseModel):
    age: int
    gender: int  # 0 or 1
    education_level: int
    social_media_hours: float
    tech_use_preference: int
    screen_time_hours: float
    excessive_use: int
    social_relationship_effect: int
    mood_change: int
    focus_level: int  
    concentration_difficulty: int
    distraction_frequency: int
    concern_level: int
    mental_health_concern_score: int
    apps_reduce_fatigue: int
    uses_strategies: int
    platforms_primary: str  
    strategies_description: str 

# --- 3. (Helper Functions) ---


PLATFORM_KEYWORDS = {
    "facebook": ("facebook",),
    "instagram": ("instagram",),
    "telegram": ("telegram", "telegr"),
    "tiktok": ("tiktok", "tik tok"),
    "youtube": ("youtube", "youtu", "googel", "google"),
    "snapchat": ("snapchat",),
    "x": ("x", "twitter"),
    "whatsapp": ("whatsapp", "wats"),
}

STRATEGY_KEYWORDS = {
    "reading": ["read"], "exercise": ["exercise"], "family_time": ["family"],
    "friends": ["friend"], "sleep": ["sleep"], "time_limits": ["time limit"],
    "religion": ["quran"], "housework": ["housework", "relax", "personal matters"],
}

def extract_platforms(text: str) -> set[str]:
    text = str(text).lower()
    hits = set()
    for platform, keywords in PLATFORM_KEYWORDS.items():
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", text):
                hits.add(platform)
    return hits

def map_strategy(text: str) -> str:
    text_lower = str(text).lower().strip()
    if not text_lower or text_lower in {"0", "nan", ""}: return "none"
    for label, keywords in STRATEGY_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords): return label
    if "all" in text_lower: return "all"
    return "other"

# --4.(Prediction Endpoint) ---
@app.post("/predict")
def predict_addiction(input_data: UserInput):
    try:
        # convert input to DataFrame
        data = input_data.dict()
        
        # create DataFrame
        df = pd.DataFrame([data])
        
        # 1. Focus Level Inversion
        df['focus_level'] = 6 - df['focus_level']

        # 2. Platform Features
        platform_sets = df["platforms_primary"].fillna("").apply(extract_platforms)
        for platform in PLATFORM_KEYWORDS:
            df[f"platform_{platform}"] = platform_sets.apply(lambda s: int(platform in s))
        
        df["platform_other"] = (
            (df["platforms_primary"].fillna("").str.strip() != "") & 
            (platform_sets.apply(len) == 0)
        ).astype(int)

        # 3. Strategy Features
        df["strategy_category"] = df["strategies_description"].apply(map_strategy)
        possible_strategies = ['reading', 'exercise', 'family_time', 'friends', 'sleep', 
                               'time_limits', 'religion', 'housework', 'none', 'all', 'other']
        
        for strategy in possible_strategies:
            col_name = f"strategy_{strategy}"
            df[col_name] = (df["strategy_category"] == strategy).astype(int)

        # 4. Ratios & Interactions
        epsilon = 1e-9
        df['social_screen_ratio'] = (df['social_media_hours'] / (df['screen_time_hours'] + epsilon)).clip(upper=1.0)
        df['age_usage_interaction'] = df['social_media_hours'] / (df['age'] + epsilon)
        
        high_dopamine_platforms = ['platform_tiktok', 'platform_instagram', 'platform_snapchat']
        df['high_dopamine_count'] = df[[c for c in high_dopamine_platforms if c in df.columns]].sum(axis=1)

        # --- Final Data Preparation ---
        final_input = pd.DataFrame(columns=feature_names)
        for col in feature_names:
            if col in df.columns:
                final_input.at[0, col] = df.at[0, col]
            else:
                final_input.at[0, col] = 0 # Default value
        
        final_input = final_input.fillna(0)

        # --- Scaling ---
        scaled_data = scaler.transform(final_input)

        # --- Prediction ---
        probability = model.predict_proba(scaled_data)[0][1]
        
        # use optimal threshold to determine class
        prediction_class = 1 if probability >= OPTIMAL_THRESHOLD else 0
        
        result = {
            "prediction": "Possible Digital Addiction" if prediction_class == 1 else "Healthy Usage",
            "probability_score": float(round(probability, 4)),
            "risk_percentage": f"{round(probability * 100, 2)}%",
            "optimal_threshold_used": float(OPTIMAL_THRESHOLD)
        }

        return result

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# for local testing
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
