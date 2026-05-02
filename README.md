# Fake News Detection System

A machine learning project that classifies news articles as REAL or FAKE using Natural Language Processing and a Logistic Regression model. The project includes a trained ML model, a FastAPI backend, and a simple frontend interface for real-time predictions.

---

## Project Overview

This system detects whether a given news article is real or fake based on text patterns learned from a labeled dataset. It demonstrates a full end-to-end machine learning pipeline including data processing, model training, API deployment, and user interaction.

---

## Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- FastAPI
- HTML
- JavaScript

---

## How It Works

1. Load dataset containing real and fake news articles
2. Convert text into numerical features using TF-IDF
3. Train a Logistic Regression model
4. User submits a news article through the interface or API
5. The model returns a prediction (REAL or FAKE)

---

## API Endpoint

### POST `/predict`

Request:
```json
{
  "text": "Your news article here"
}

{
  "prediction": "FAKE"
}

Limitations
The model detects writing patterns, not factual truth
Performance depends on dataset distribution and style
May misclassify news from different sources with different writing styles
Future Improvements
Replace TF-IDF with transformer-based models (BERT)
Improve generalization across different news sources
Add confidence score for predictions
Deploy the project as a public web application
Author

Ahmed Jabari
Software Engineering Student
GitHub: https://github.com/AhmadJabarri