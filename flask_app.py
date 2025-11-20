from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("trained_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def predict_survival():
    if request.method == "POST":

        pclass = int(request.form["pclass"])
        gender = int(request.form["gender"])  # 0=Male, 1=Female
        age = float(request.form["age"])
        sibsp = int(request.form["sibsp"])
        parch = int(request.form["parch"])
        fare = float(request.form["fare"])
        embarked = request.form["embarked"]  # 'C', 'Q', or 'S'

        # Convert Embarked to one-hot encoding
        embarked_q = 1 if embarked == 'Q' else 0
        embarked_s = 1 if embarked == 'S' else 0

        # Prepare features for prediction
        features = np.array([[pclass, gender, age, sibsp, parch, fare, embarked_q, embarked_s]])

        # Predict class and probability
        prediction = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]  # Probability of survival

        return render_template("prediction_result.html", pred=prediction, prob=round(prob*100, 2))

    return render_template("titanic.html")

if __name__ == "__main__":
    app.run(debug=True)
