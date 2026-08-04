import joblib

# Load trained model and TF-IDF vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Take review from user
review = input("Enter your movie review: ")

# Convert review into TF-IDF features
review_vector = vectorizer.transform([review])

# Predict sentiment
prediction = model.predict(review_vector)[0]

# Get confidence
probabilities = model.predict_proba(review_vector)[0]
confidence = max(probabilities) * 100

print("\nSentiment:", prediction.capitalize())
print("Confidence:", round(confidence, 2), "%")