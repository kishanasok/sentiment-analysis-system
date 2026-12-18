from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("model/sentiment_model.pkl")
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        text = request.form["text"]
        if text.strip():
            prediction = model.predict([text])[0]
    return render_template("website.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)