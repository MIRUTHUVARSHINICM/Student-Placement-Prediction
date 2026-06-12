from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("placement_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    cgpa = float(request.form["cgpa"])
    aptitude = float(request.form["aptitude"])
    communication = float(request.form["communication"])
    internships = float(request.form["internships"])
    projects = float(request.form["projects"])
    backlogs = float(request.form["backlogs"])

    data = np.array([[cgpa,
                      aptitude,
                      communication,
                      internships,
                      projects,
                      backlogs]])

    result = model.predict(data)[0]

    if result == 1:
        prediction = "Student Likely To Be Placed"
    else:
        prediction = "Student Not Likely To Be Placed"

    return render_template(
        "index.html",
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)