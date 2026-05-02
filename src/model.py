import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")
print("Fake news rows:", len(fake))
print("Real news rows:", len(real))

print("\nFake sample:\n", fake.head(1))
print("\nReal sample:\n", real.head(1))

# supervised learning: we need labels

fake["label"] = 0
real["label"] = 1

# combine datasets
data = pd.concat([fake, real])

# Keep only the important columns (text + label)
data = data[["text", "label"]]

#show results
print("\nCombined dataset shape:", data.shape)
print(data.head())

X = data["text"] #input (news text)
y = data["label"] #output (0 or 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
accuracy = model.score(X_test_vec, y_test)
print("Accuracy:", accuracy)


sample = ["Breaking news: scientists discovered miracle cure"]

sample_vec = vectorizer.transform(sample)
prediction = model.predict(sample_vec)

print("Prediction:", prediction)
