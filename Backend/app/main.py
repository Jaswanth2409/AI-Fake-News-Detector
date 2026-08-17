from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="AI Fake News Detection API",
    description="API for AI-powered fake news detection and credibility analysis.",
    version="1.0.0"
)


# ============================================================
# CORS Configuration
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# Load Trained ML Model
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "fake_news_model.pkl"
)


VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "model",
    "tfidf_vectorizer.pkl"
)


try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    MODEL_LOADED = True

except Exception as e:
    model = None
    vectorizer = None
    MODEL_LOADED = False

    print("Error loading ML model:", e)


# ============================================================
# Configuration
# ============================================================

# Minimum confidence required for a definite Fake/Real result
CONFIDENCE_THRESHOLD = 60.0


# ============================================================
# Request Schema
# ============================================================

class NewsRequest(BaseModel):
    text: str


# ============================================================
# Root Endpoint
# ============================================================

@app.get("/")
def root():

    return {
        "message": "AI Fake News Detection API is running",
        "status": "success"
    }


# ============================================================
# Health Check
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": MODEL_LOADED
    }


# ============================================================
# Fake News Prediction Endpoint
# ============================================================

@app.post("/predict")
def predict_news(request: NewsRequest):

    # --------------------------------------------------------
    # Check Model
    # --------------------------------------------------------

    if not MODEL_LOADED:

        raise HTTPException(
            status_code=500,
            detail="ML model could not be loaded."
        )


    # --------------------------------------------------------
    # Input Validation
    # --------------------------------------------------------

    news_text = request.text.strip()


    if not news_text:

        raise HTTPException(
            status_code=400,
            detail="News article text cannot be empty."
        )


    if len(news_text) < 20:

        raise HTTPException(
            status_code=400,
            detail="Please enter at least 20 characters for analysis."
        )


    if len(news_text) > 10000:

        raise HTTPException(
            status_code=400,
            detail="News article is too long. Maximum allowed length is 10,000 characters."
        )


    # --------------------------------------------------------
    # Machine Learning Prediction
    # --------------------------------------------------------

    try:

        # Convert article text into TF-IDF features
        transformed_text = vectorizer.transform([news_text])


        # Get predicted class
        prediction = model.predict(transformed_text)[0]


        # Get class probabilities
        probabilities = model.predict_proba(transformed_text)[0]


        # Dataset mapping:
        # 0 = Fake
        # 1 = Real

        fake_probability = float(probabilities[0]) * 100
        real_probability = float(probabilities[1]) * 100


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = max(
            fake_probability,
            real_probability
        )


        # ----------------------------------------------------
        # Prediction With Confidence Threshold
        # ----------------------------------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            label = "Uncertain"

        elif prediction == 0:

            label = "Fake"

        else:

            label = "Real"


        # ----------------------------------------------------
        # Credibility Score
        # ----------------------------------------------------
        #
        # This represents the model's estimated probability
        # that the article belongs to the Real class.
        #
        # Example:
        #
        # Fake = 80%
        # Real = 20%
        #
        # Credibility = 20/100
        #
        # ----------------------------------------------------

        credibility_score = real_probability


        # ----------------------------------------------------
        # Risk Level
        # ----------------------------------------------------
        #
        # Risk is based on estimated Fake probability.
        #
        # Uncertain predictions are treated as Medium risk
        # because the model does not have enough confidence.
        #
        # ----------------------------------------------------

        if label == "Uncertain":

            risk_level = "Medium"

        elif fake_probability >= 80:

            risk_level = "High"

        elif fake_probability >= 60:

            risk_level = "Medium"

        else:

            risk_level = "Low"


        # ----------------------------------------------------
        # Return API Response
        # ----------------------------------------------------

        return {

            "prediction": label,

            "confidence": round(
                confidence,
                2
            ),

            "credibility_score": round(
                credibility_score,
                2
            ),

            "risk_level": risk_level
        }


    # --------------------------------------------------------
    # Error Handling
    # --------------------------------------------------------

    except Exception as e:

        print("Prediction error:", e)

        raise HTTPException(
            status_code=500,
            detail="An error occurred while analyzing the news article."
        )