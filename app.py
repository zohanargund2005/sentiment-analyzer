from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

# Load model once at startup
sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    score = None
    emoji = None

    if request.method == "POST":
        user_text = request.form["user_input"]
        result = sentiment_pipeline(user_text)[0]

        sentiment = result["label"]
        score = round(result["score"] * 100, 2)

        # Emoji logic
        if sentiment == "POSITIVE":
            emoji = "😊"
        elif sentiment == "NEGATIVE":
            emoji = "😞"
        else:
            emoji = "😐"

    return render_template("index.html", sentiment=sentiment, score=score, emoji=emoji)

if __name__ == "__main__":
    app.run(debug=True)
