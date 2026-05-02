from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from fastapi.middleware.cors import CORSMiddleware

# -------------------------
# FastAPI app (ONCE only)
# -------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# File paths
# -------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fake_path = os.path.join(BASE_DIR, "data", "Fake.csv")
real_path = os.path.join(BASE_DIR, "data", "True.csv")

fake = pd.read_csv(fake_path)
real = pd.read_csv(real_path)

# -------------------------
# Labels
# -------------------------
fake["label"] = 0
real["label"] = 1

# -------------------------
# Combine dataset
# -------------------------
data = pd.concat([fake, real])[["text", "label"]]
X = data["text"]
y = data["label"]

# -------------------------
# Vectorization
# -------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# -------------------------
# Train model
# -------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_vec, y)

# -------------------------
# Request schema
# -------------------------
class NewsRequest(BaseModel):
    text: str

# -------------------------
# API endpoint
# -------------------------
@app.post("/predict")
def predict_news(request: NewsRequest):
    text = [request.text]
    text_vec = vectorizer.transform(text)
    prediction = model.predict(text_vec)[0]
    proba = model.predict_proba(text_vec)[0]
    confidence = max(proba)

    label = "FAKE" if prediction == 0 else "REAL"
    return {
        "prediction": label,
        "confidence": float(confidence)
    }

# -------------------------
# Test route
# -------------------------
@app.get("/")
def home():
    return {"status": "API is running"}