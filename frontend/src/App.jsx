import { useState } from "react";
import "./App.css";

function App() {
  const [newsText, setNewsText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const analyzeNews = async () => {
    if (!newsText.trim()) {
      setError("Please enter a news article before analyzing.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          text: newsText,
        }),
      });

      if (!response.ok) {
        throw new Error("Prediction request failed");
      }

      const data = await response.json();

      // Keep the loading state visible briefly
      await new Promise((resolve) => setTimeout(resolve, 1000));

      setResult(data);
    } catch (error) {
      setError(
        "Unable to analyze the article. Please make sure the AI server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const clearAll = () => {
    setNewsText("");
    setResult(null);
    setError("");
  };

  const prediction = result?.prediction?.toLowerCase();
  const riskLevel = result?.risk_level?.toLowerCase();

 const getPredictionClass = () => {
  if (prediction === "fake") {
    return "fake-result";
  }

  if (prediction === "real") {
    return "real-result";
  }

  if (prediction === "uncertain") {
    return "uncertain-result";
  }

  return "";
};

  const getRiskClass = () => {
    if (!riskLevel) {
      return "";
    }

    return riskLevel.replace(/\s+/g, "-");
  };

  const getAssessment = () => {
    if (!result) {
      return "";
    }

    if (prediction === "fake") {
      return "The model detected patterns that are commonly associated with potentially misleading or unreliable news.";
    }

    return "The model detected patterns that are more consistent with credible news content.";
  };

  return (
    <div className="app">
      <div className="container">

        {/* ================= HEADER ================= */}

        <header className="header">
          <div className="badge">
            AI • NLP • Machine Learning
          </div>

          <h1>AI Fake News Detector</h1>

          <p>
            Analyze news articles using AI-powered machine learning
            and natural language processing.
          </p>
        </header>


        {/* ================= INPUT SECTION ================= */}

        <div className="main-card">

          <div className="section-heading">
            <h2>Analyze a News Article</h2>

            <p>
              Paste a news article below to check its authenticity,
              credibility, and potential risk.
            </p>
          </div>

          <textarea
            value={newsText}
            onChange={(e) => {
              setNewsText(e.target.value);
              setError("");
            }}
            placeholder="Paste the complete news article here..."
            disabled={loading}
          />

          <div className="input-info">
            <span>
              {newsText.length} characters
            </span>

            <span>
              AI-powered analysis
            </span>
          </div>

          <div className="button-container">

            <button
              className="analyze-btn"
              onClick={analyzeNews}
              disabled={newsText.trim().length < 20 || loading}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Analyzing...
                </>
              ) : (
                "Analyze News"
              )}
            </button>

            {newsText && !loading && (
              <button
                className="clear-btn"
                onClick={clearAll}
              >
                Clear
              </button>
            )}

          </div>

          {error && (
            <div className="error-message">
              ⚠️ {error}
            </div>
          )}

        </div>


        {/* ================= RESULT SECTION ================= */}

        {result && (
          <div className="result-card">

            <div className="result-heading">
              <h2>Analysis Result</h2>

              <p>
                AI-generated assessment based on the submitted article.
              </p>
            </div>


            {/* Prediction Banner */}

            <div
              className={`prediction-banner ${getPredictionClass()}`}
            >

              <div className="prediction-icon">
                {prediction === "fake" ? "!" : "✓"}
              </div>

              <div>
                <span>AI Prediction</span>

                <h3>
                  {result.prediction}
                </h3>
              </div>

            </div>


            {/* Result Grid */}

            <div className="result-grid">

              {/* Confidence */}

              <div className="result-box">

                <div className="result-box-header">
                  <span>Confidence</span>

                  <strong>
                    {result.confidence}%
                  </strong>
                </div>

                <div className="progress-bar">
                  <div
                    className="progress-fill confidence-fill"
                    style={{
                      width: `${Math.min(
                        Math.max(result.confidence, 0),
                        100
                      )}%`,
                    }}
                  ></div>
                </div>

                <small>
                  Model prediction confidence
                </small>

              </div>


              {/* Credibility */}

              <div className="result-box">

                <div className="result-box-header">
                  <span>Credibility Score</span>

                  <strong>
                    {result.credibility_score}/100
                  </strong>
                </div>

                <div className="progress-bar">
                  <div
                    className="progress-fill credibility-fill"
                    style={{
                      width: `${Math.min(
                        Math.max(result.credibility_score, 0),
                        100
                      )}%`,
                    }}
                  ></div>
                </div>

                <small>
                  Estimated news credibility
                </small>

              </div>


              {/* Risk Level */}

              <div
                className={`result-box risk-card ${getRiskClass()}`}
              >

                <span className="result-label">
                  Risk Level
                </span>

                <div className="risk-value">
                  {result.risk_level}
                </div>

                <small>
                  Potential misinformation risk
                </small>

              </div>

            </div>


            {/* Assessment */}

            <div className="assessment-box">

              <h3>Assessment</h3>

              <p>
                {getAssessment()}
              </p>

            </div>


            {/* Disclaimer */}

            <div className="disclaimer">
              <strong>Note:</strong>{" "}
              This result is generated by a machine learning model
              and should be used as an informational assessment,
              not as definitive verification of news authenticity.
            </div>

          </div>
        )}


        {/* ================= FOOTER ================= */}

        <footer className="footer">
          <p>
            AI Fake News Detector
          </p>

          <span>
            Powered by Machine Learning &amp; NLP
          </span>
        </footer>

      </div>
    </div>
  );
}

export default App;