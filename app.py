from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("salary_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    experience = float(request.form["experience"])

    prediction = model.predict(np.array([[experience]]))

    return render_template(
        "index.html",
        prediction_text="Predicted Salary: Rs. {:.2f}".format(prediction[0])
    )

if __name__ == "__main__":
    app.run(debug=True)