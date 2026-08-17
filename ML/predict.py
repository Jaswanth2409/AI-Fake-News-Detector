import joblib
import re


# ============================================================
# Load trained model and TF-IDF vectorizer
# ============================================================

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ============================================================
# Text cleaning
# ============================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# Input validation
# ============================================================

def validate_input(text):

    cleaned_text = clean_text(text)

    words = cleaned_text.split()


    if not cleaned_text:

        return False, "Please enter a news article."


    if len(words) < 10:

        return False, (
            "Please enter a longer and meaningful news article."
        )


    unique_words = set(words)


    if len(unique_words) < 5:

        return False, (
            "The input does not appear to contain meaningful news content."
        )


    return True, cleaned_text


# ============================================================
# Prediction
# ============================================================

def predict_news(news_text):

    is_valid, result = validate_input(news_text)


    if not is_valid:

        return {
            "status": "invalid",
            "message": result
        }


    cleaned_text = result


    # --------------------------------------------------------
    # TF-IDF transformation
    # --------------------------------------------------------

    text_vector = vectorizer.transform(
        [cleaned_text]
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = model.predict(
        text_vector
    )[0]


    # --------------------------------------------------------
    # Probabilities
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        text_vector
    )[0]


    fake_probability = probabilities[0] * 100

    real_probability = probabilities[1] * 100


    confidence = max(
        fake_probability,
        real_probability
    )


    # --------------------------------------------------------
    # Confidence threshold
    # --------------------------------------------------------

    CONFIDENCE_THRESHOLD = 60.0


    if confidence < CONFIDENCE_THRESHOLD:

        label = "Uncertain"

    elif prediction == 0:

        label = "Fake"

    else:

        label = "Real"


    # --------------------------------------------------------
    # Credibility
    # --------------------------------------------------------

    credibility_score = real_probability


    # --------------------------------------------------------
    # Risk
    # --------------------------------------------------------

    if label == "Uncertain":

        risk_level = "Medium"

    elif label == "Fake":

        if confidence >= 85:

            risk_level = "High"

        else:

            risk_level = "Medium"

    else:

        if confidence >= 85:

            risk_level = "Low"

        else:

            risk_level = "Medium"


    return {

        "status": "success",

        "prediction": label,

        "confidence": round(
            confidence,
            2
        ),

        "fake_probability": round(
            fake_probability,
            2
        ),

        "real_probability": round(
            real_probability,
            2
        ),

        "credibility_score": round(
            credibility_score,
            2
        ),

        "risk_level": risk_level

    }


# ============================================================
# Command-line testing
# ============================================================

if __name__ == "__main__":

    news = input(
        "\nEnter a news article: "
    )


    result = predict_news(news)


    print("\nResult:")


    if result["status"] == "invalid":

        print(
            "Status:",
            result["status"]
        )

        print(
            "Message:",
            result["message"]
        )

    else:

        print(
            "Prediction:",
            result["prediction"]
        )

        print(
            "Confidence:",
            f"{result['confidence']}%"
        )

        print(
            "Fake Probability:",
            f"{result['fake_probability']}%"
        )

        print(
            "Real Probability:",
            f"{result['real_probability']}%"
        )

        print(
            "Credibility Score:",
            f"{result['credibility_score']}/100"
        )

        print(
            "Risk Level:",
            result["risk_level"]
        )