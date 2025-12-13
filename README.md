# FeedFever-ML

A machine learning pipeline for detecting digital addiction and "brain rot" through analysis of social media usage patterns and psychological indicators.

## Overview

FeedFever-ML is an end-to-end ML project that predicts the likelihood of digital addiction based on user survey data. The system analyzes various factors including:
- Social media usage patterns
- Screen time habits
- Psychological indicators (focus, mood, concentration)
- Platform preferences
- Coping strategies

## Features

- **Comprehensive Data Preprocessing**: Handles missing values, text-to-numeric conversion, and feature engineering
- **Multiple ML Models**: Implements Logistic Regression, Random Forest, and K-Nearest Neighbors classifiers
- **Class Imbalance Handling**: Uses SMOTE for oversampling
- **Feature Engineering**: Extracts platform usage patterns, strategy categories, and interaction features
- **RESTful API**: FastAPI backend for real-time predictions
- **Interactive UI**: Streamlit web interface for easy interaction
- **Model Comparison**: Automated evaluation and comparison of multiple models

## Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Salah-Tamer/FeedFever-ML.git
cd FeedFever-ML
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
FeedFever-ML/
├── notebooks/
│   ├── brain-rot-ml-pipeline.ipynb   # Main ML pipeline notebook
│   └── Brain Rot Cases.csv           # Dataset
├── app/
│   ├── main.py                       # FastAPI backend
│   └── app_ui.py                     # Streamlit UI
├── artifacts/                        # Generated model artifacts (created after training)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── threshold_info.pkl
├── requirements.txt
└── README.md
```

## Usage

### 1. Training the Model

Run the Jupyter notebook to train and evaluate models:

```bash
jupyter notebook notebooks/brain-rot-ml-pipeline.ipynb
```

The notebook will:
- Load and preprocess the survey data
- Perform feature engineering
- Train multiple models (Logistic Regression, Random Forest, KNN)
- Compare model performance
- Save the best model and artifacts to `artifacts/` (project root)

### 2. Running the API Server

Start the FastAPI backend:

**Option 1: Using Python 3.13 (recommended)**
```bash
cd app
py -3.13 main.py
```

Or from the project root:
```bash
py -3.13 app/main.py
```

**Option 2: Using virtual environment**
```bash
# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Or (Windows CMD)
venv\Scripts\activate.bat

# Then run
cd app
python main.py
```

The API will be available at `http://127.0.0.1:8000`

#### API Endpoints

**POST `/predict`**

Predicts digital addiction risk based on user input.

Request body:
```json
{
  "age": 25,
  "gender": 1,
  "education_level": 2,
  "social_media_hours": 5.0,
  "tech_use_preference": 1,
  "screen_time_hours": 8.0,
  "excessive_use": 4,
  "social_relationship_effect": 3,
  "mood_change": 3,
  "focus_level": 3,
  "concentration_difficulty": 4,
  "distraction_frequency": 4,
  "concern_level": 3,
  "mental_health_concern_score": 3,
  "apps_reduce_fatigue": 0,
  "uses_strategies": 1,
  "platforms_primary": "facebook, instagram, tiktok",
  "strategies_description": "reading, exercise"
}
```

Response:
```json
{
  "prediction": "Possible Digital Addiction",
  "probability_score": 0.8234,
  "risk_percentage": "82.34%",
  "optimal_threshold_used": 0.4567
}
```

### 3. Running the Web UI

Start the Streamlit interface:

**Option 1: Using Python 3.13 (recommended)**
```bash
cd app
py -3.13 -m streamlit run app_ui.py
```

Or from the project root:
```bash
py -3.13 -m streamlit run app/app_ui.py
```

**Option 2: Using virtual environment**
```bash
# Activate virtual environment first (see above)
cd app
streamlit run app_ui.py
```

The UI will open in your browser at `http://localhost:8501`

**Note**: Make sure the API server (`main.py`) is running before using the UI.

## Model Details

### Models Implemented

1. **Logistic Regression**: Baseline linear model
2. **Random Forest**: Ensemble method with feature importance analysis
3. **K-Nearest Neighbors**: Instance-based learning with optimal K selection

### Feature Engineering

- **Platform Features**: Binary indicators for Facebook, Instagram, TikTok, YouTube, etc.
- **Strategy Categories**: Categorizes coping strategies (reading, exercise, family time, etc.)
- **Interaction Features**:
  - `social_screen_ratio`: Ratio of social media hours to total screen time
  - `high_dopamine_count`: Count of high-engagement platforms
  - `age_usage_interaction`: Interaction between age and usage patterns

### Data Preprocessing

- Text-to-numeric conversion for survey responses
- Standard scaling for numerical features
- SMOTE oversampling for class imbalance
- Train/Validation/Test split (64%/16%/20%)

## Dataset

The project uses survey data (`Brain Rot Cases.csv`) containing responses about:
- Demographics (age, gender, education)
- Social media usage patterns
- Psychological indicators
- Platform preferences
- Coping strategies

## Model Evaluation

Models are evaluated using:
- Accuracy
- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix
- ROC Curve and AUC
- Feature Importance (Random Forest)

The best model is automatically selected based on test accuracy and saved for deployment.

## Technologies Used

- **Python 3.8+**
- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **scikit-learn**: Machine learning models and preprocessing
- **imbalanced-learn**: SMOTE for handling class imbalance
- **matplotlib & seaborn**: Data visualization
- **FastAPI**: REST API framework
- **Streamlit**: Web UI framework
- **pickle**: Model serialization

## Notes

- The model artifacts must be generated by running the notebook before using the API
- Ensure all dependencies are installed before running any component
- The API expects the `artifacts/` folder to be at the project root (same level as `app/` and `notebooks/`)
- Artifacts are shared between the notebook (which generates them) and the application (which uses them)

---

**Disclaimer**: This tool is for educational and research purposes. It should not be used as a substitute for professional mental health diagnosis or treatment.