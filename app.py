from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained ML model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    # Get movie information
    movie_name = request.form["movie_name"]
    review = request.form["review"]

    # Get ratings
    story = int(request.form["story"])
    acting = int(request.form["acting"])
    music = int(request.form["music"])
    visuals = int(request.form["visuals"])
    entertainment = int(request.form["entertainment"])

    # -------------------------
    # Sentiment Analysis
    # -------------------------

    review_vector = vectorizer.transform([review])

    sentiment = model.predict(review_vector)[0]

    probabilities = model.predict_proba(review_vector)[0]
    confidence = round(max(probabilities) * 100, 2)

    # -------------------------
    # Overall Movie Score
    # -------------------------

    ratings = [
        story,
        acting,
        music,
        visuals,
        entertainment
    ]

    average_rating = sum(ratings) / len(ratings)

    # Convert 5-point rating to 10
    overall_score = round(average_rating * 2, 1)

    # -------------------------
    # Movie Quality
    # -------------------------

    if overall_score >= 8:
        quality = "Excellent"

    elif overall_score >= 6:
        quality = "Good"

    elif overall_score >= 4:
        quality = "Average"

    else:
        quality = "Poor"

    # Send everything to result page
    return render_template(
        "result.html",
        movie_name=movie_name,
        review=review,
        sentiment=sentiment.capitalize(),
        confidence=confidence,
        overall_score=overall_score,
        quality=quality,
        story=story,
        acting=acting,
        music=music,
        visuals=visuals,
        entertainment=entertainment
    )


if __name__ == "__main__":
    app.run(debug=True)