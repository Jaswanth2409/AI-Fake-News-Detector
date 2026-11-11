# AI Fake News Detection System

An end-to-end machine learning application that analyzes news article text and predicts whether it is likely to be **Fake**, **Real**, or **Uncertain**. The system uses Natural Language Processing (NLP), TF-IDF feature extraction, and Logistic Regression to generate predictions along with confidence, credibility, and misinformation-risk indicators.

## Features

- **Fake News Classification:** Classifies news articles as Fake or Real.
- **Uncertainty Detection:** Returns an Uncertain result when prediction confidence is below the configured threshold.
- **Prediction Confidence:** Displays the model's confidence in its prediction.
- **Fake and Real Probabilities:** Shows the estimated probability for both classes.
- **Credibility Score:** Provides a model-based credibility indicator from 0 to 100.
- **Misinformation Risk Level:** Displays Low, Medium, or High risk.
- **Text Validation:** Checks whether the submitted article contains meaningful text before prediction.
- **Interactive Web Interface:** React-based interface for entering news articles and viewing results.
- **REST API:** FastAPI backend for model inference.
- **Model Evaluation:** Includes classification reports, confusion matrices, and error analysis.
- **Confidence Threshold Analysis:** Evaluates the relationship between prediction accuracy and coverage.
- **External Validation:** Tests model performance on a separate external dataset.

## System Architecture

```text
              User
               |
               v
        React Frontend
               |
          HTTP POST
               |
               v
         FastAPI Backend
               |
               v
       Input Validation
               |
               v
        Text Cleaning
               |
               v
       TF-IDF Vectorizer
               |
               v
       Logistic Regression
               |
               v
      Prediction Probabilities
               |
               v
      Confidence Threshold
               |
               v
     Prediction + Credibility
          + Risk Level
               |
               v
        React Results UI
```

## Machine Learning Approach

### 1. Dataset Preparation

The project uses two news datasets:

- `Fake.csv`
- `True.csv`

The preprocessing pipeline:
- Assigns labels to fake and real articles.
- Combines the datasets.
- Removes duplicate articles.
- Handles missing titles and article text.
- Combines the title and article content.
- Cleans text by converting it to lowercase and removing URLs, HTML tags, special characters, and extra spaces.
- Removes empty cleaned articles.
- Shuffles the processed dataset.

The processed data is saved as `processed_news.csv`.

### 2. TF-IDF Feature Extraction

The system uses **Term Frequency–Inverse Document Frequency (TF-IDF)** to convert news text into numerical feature vectors.

The vectorizer is configured with:
- Maximum features: 50,000
- N-gram range: (1, 2)
- English stop-word removal
- Sublinear term frequency scaling

This allows the model to use both individual words and two-word combinations as features.

### 3. Logistic Regression

The classification model is trained using Scikit-learn's Logistic Regression.

Training configuration:
- Maximum iterations: 1,000
- Random state: 42
- Train-test split: 80:20
- Stratified sampling

The trained model and TF-IDF vectorizer are saved as reusable `.pkl` files.

## Prediction Workflow

1. The user enters or pastes a news article.
2. The frontend sends the article text to the FastAPI backend.
3. The backend validates the input.
4. The text is cleaned using the preprocessing logic.
5. The TF-IDF vectorizer converts the text into numerical features.
6. Logistic Regression predicts the class probabilities.
7. The system calculates prediction confidence and credibility score.
8. A confidence threshold determines whether the prediction is Fake, Real, or Uncertain.
9. The backend calculates the misinformation-risk level.
10. The frontend displays the results.

## Prediction Logic

The current prediction implementation uses a **60% confidence threshold**.

| Condition | Result |
|---|---|
| Confidence below 60% | Uncertain |
| Confidence at least 60%, predicted class Fake | Fake |
| Confidence at least 60%, predicted class Real | Real |

Risk-level logic:

| Prediction | Confidence | Risk Level |
|---|---:|---|
| Uncertain | Below 60% | Medium |
| Fake | 85% or above | High |
| Fake | Below 85%, but at least 60% | Medium |
| Real | 85% or above | Low |
| Real | Below 85%, but at least 60% | Medium |

The credibility score is based on the model's estimated probability for the Real class.

## Model Performance

The model was evaluated on a separate test split containing **7,731 samples**.

| Metric | Result |
|---|---:|
| Accuracy | **98.97%** |
| Precision | **98.64%** |
| Recall | **99.48%** |
| F1 Score | **99.06%** |

### Confusion Matrix

| Actual / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 3,434 | 58 |
| Real | 22 | 4,217 |

The evaluation identified:
- 58 fake articles predicted as real.
- 22 real articles predicted as fake.

These results describe performance on the internal test split and should not be interpreted as guaranteed real-world accuracy.

## Confidence Threshold Analysis

The project evaluates how changing the confidence threshold affects accuracy and the number of predictions retained.

### Internal Validation Results

| Threshold | Samples Retained | Accuracy |
|---:|---:|---:|
| 50% | 7,731 | 98.97% |
| 55% | 7,684 | 99.26% |
| 60% | 7,626 | 99.55% |
| 65% | 7,579 | 99.64% |
| 70% | 7,486 | 99.76% |
| 75% | 7,394 | 99.80% |
| 80% | 7,226 | 99.83% |
| 85% | 6,928 | 99.88% |
| 90% | 6,313 | 99.92% |
| 95% | 4,818 | 99.98% |

Increasing the threshold improves accuracy among retained predictions, but reduces prediction coverage.

For example, at a 70% threshold:
- Retained predictions: 7,486
- Uncertain predictions: 245
- Accuracy among retained predictions: 99.76%

This demonstrates why accuracy and coverage should be evaluated together.

## External Validation

To evaluate performance beyond the internal test data, the project uses an external validation dataset containing:

- 20 fake articles
- 20 real articles
- 40 articles in total

### Results at a 70% Confidence Threshold

| Metric | Result |
|---|---:|
| Confident Predictions | 14 |
| Uncertain Predictions | 26 |
| Coverage | 35.00% |
| Uncertainty Rate | 65.00% |
| Accuracy | 92.86% |
| Precision | 66.67% |
| Recall | 100.00% |
| F1 Score | 80.00% |

These classification metrics are calculated on the 14 confident predictions, not all 40 articles.

The external validation results show that internal validation performance does not necessarily translate directly to unseen news articles.

### External Threshold Analysis

| Threshold | Retained | Uncertain | Accuracy | Precision | Recall | F1 Score |
|---:|---:|---:|---:|---:|---:|---:|
| 50% | 40 | 0 | 82.50% | 80.95% | 85.00% | 82.93% |
| 55% | 31 | 9 | 93.55% | 87.50% | 100.00% | 93.33% |
| 60% | 25 | 15 | **96.00%** | **90.00%** | **100.00%** | **94.74%** |
| 65% | 19 | 21 | 94.74% | 85.71% | 100.00% | 92.31% |
| 70% | 14 | 26 | 92.86% | 66.67% | 100.00% | 80.00% |

The 60% threshold achieved 96% accuracy on the retained external predictions, with 25 of the 40 articles retained. This is an experimental result on a small external dataset, not a guarantee of future performance.

## Technology Stack

### Machine Learning and NLP
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Joblib

### Backend
- FastAPI
- Uvicorn
- Pydantic
- Python

### Frontend
- React.js
- JavaScript
- HTML
- CSS
- Vite

### Development Tools
- Git
- GitHub
- Visual Studio Code

## Project Structure

```text
AI-Fake-News-Detector/
│
├── Backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   │
│   ├── model/
│   │   ├── fake_news_model.pkl
│   │   └── tfidf_vectorizer.pkl
│   │
│   └── requirements.txt
│
├── ML/
│   ├── dataset/
│   │   ├── Fake.csv
│   │   ├── True.csv
│   │   └── processed_news.csv
│   │
│   ├── confidence_analysis.py
│   ├── eda.py
│   ├── evaluate_model.py
│   ├── external_threshold_analysis.py
│   ├── external_validation.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── App.css
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

Install the following before running the application:

- Python 3.x
- Node.js
- npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Jaswanth2409/AI-Fake-News-Detector.git
cd AI-Fake-News-Detector
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd Backend
```

Create a virtual environment:

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Start the Backend

From the `Backend` directory, run:

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Frontend Setup

Open a new terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

The frontend will normally be available at:

```text
http://localhost:5173
```

## API Usage

### Prediction Endpoint

```http
POST /predict
```

### Request Body

```json
{
  "text": "The government announced a new education policy that will provide additional funding to public schools."
}
```

### Example Successful Response

```json
{
  "status": "success",
  "prediction": "Real",
  "confidence": 87.42,
  "fake_probability": 12.58,
  "real_probability": 87.42,
  "credibility_score": 87.42,
  "risk_level": "Low"
}
```

The values above are illustrative. Actual results depend on the submitted article and model output.

The API can also return an invalid-input response when the article does not meet the input-validation requirements.

## Model Development and Evaluation Scripts

The `ML` directory contains dedicated scripts for model development and analysis.

| Script | Purpose |
|---|---|
| `preprocessing.py` | Cleans and prepares the news datasets |
| `eda.py` | Performs exploratory data analysis |
| `train.py` | Trains the TF-IDF and Logistic Regression pipeline |
| `predict.py` | Performs standalone news prediction |
| `evaluate_model.py` | Evaluates classification performance |
| `confidence_analysis.py` | Evaluates different confidence thresholds |
| `external_validation.py` | Tests the model on external articles |
| `external_threshold_analysis.py` | Compares external results across thresholds |

Run these scripts from the `ML` directory, using the dataset and model file paths expected by each script.

## Limitations

1. **Not a fact-checking service:** The system classifies textual patterns; it does not independently verify claims against trusted sources.
2. **Dataset dependency:** Prediction quality depends on the training data and the patterns learned by the model.
3. **Domain generalization:** Unfamiliar topics, writing styles, and new forms of misinformation may affect performance.
4. **Confidence interpretation:** Model confidence is not the same as the actual probability that a news article is true.
5. **External validation:** The external dataset contains only 40 articles, so its results are useful as an initial experiment rather than conclusive evidence of generalization.
6. **Human verification:** Important news claims should always be checked against reliable and authoritative sources.

## Future Enhancements

- Integration with trusted news and fact-checking sources.
- Evidence retrieval and claim verification.
- Source credibility analysis.
- Explainable AI for prediction interpretation.
- Transformer-based NLP models.
- Multilingual fake-news detection.
- Larger and more diverse external validation datasets.
- Improved confidence calibration.
- Real-time news analysis.

## Author

**Jaswanth Jasthi**

GitHub: [Jaswanth2409](https://github.com/Jaswanth2409)

Project Repository: [AI Fake News Detection System](https://github.com/Jaswanth2409/AI-Fake-News-Detector)

## Disclaimer

This project is intended for educational, research, and demonstration purposes. Its predictions are machine-learning-based estimates and should not be treated as definitive proof that an article is true or false. Always verify important claims using reliable sources.
