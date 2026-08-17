# AI Fake News Detection System

An NLP-based machine learning application that analyzes news articles and predicts whether they are **Fake, Real, or Uncertain** based on model confidence.

The system combines a **TF-IDF text vectorization pipeline, Logistic Regression classifier, FastAPI backend, and React frontend** to provide an interactive fake-news analysis platform.

---

## 🚀 Features

- Fake vs. Real news classification using Machine Learning
- NLP-based text preprocessing and TF-IDF feature extraction
- Logistic Regression classification model
- Confidence-based prediction threshold
- `Fake`, `Real`, and `Uncertain` classification states
- Estimated Real Probability / Credibility Score
- Misinformation Risk Level
- FastAPI REST API
- Interactive React frontend
- Input validation and error handling
- External validation testing
- Confidence-threshold analysis
- Responsive and professional user interface

---

## 🏗️ System Architecture

```text
                         USER
                           |
                           v
                  React Frontend
                           |
                           | HTTP POST
                           v
                    FastAPI Backend
                           |
                           v
                   Input Validation
                           |
                           v
                    TF-IDF Vectorizer
                           |
                           v
                 Logistic Regression
                           |
                 +---------+---------+
                 |                   |
                 v                   v
          Fake Probability    Real Probability
                 |                   |
                 +---------+---------+
                           |
                           v
                      Confidence
                           |
                           v
                    60% Threshold
                           |
              +------------+------------+
              |            |            |
              v            v            v
           Fake         Real       Uncertain
              |            |            |
              +------------+------------+
                           |
                           v
              Credibility + Risk Level
                           |
                           v
                     JSON Response
                           |
                           v
                    React Frontend