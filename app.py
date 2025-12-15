from flask import Flask, render_template, request
import pandas as pd
import pickle
app = Flask(__name__)
rf_model = pickle.load(open("RandomForest_pipeline.pkl", "rb"))
svm_model = pickle.load(open("SVM_pipeline.pkl", "rb"))
lr_model = pickle.load(open("LogisticRegression_pipeline.pkl", "rb"))
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    description = None
    if request.method == "POST":
        data = {
            'Age': int(request.form['Age']),
            'DistanceFromHome': int(request.form['DistanceFromHome']),
            'MonthlyIncome': int(request.form['MonthlyIncome']),
            'NumCompaniesWorked': int(request.form['NumCompaniesWorked']),
            'PercentSalaryHike': int(request.form['PercentSalaryHike']),
            'TotalWorkingYears': int(request.form['TotalWorkingYears']),
            'YearsAtCompany': int(request.form['YearsAtCompany']),
            'YearsSinceLastPromotion': int(request.form['YearsSinceLastPromotion']),
            'YearsWithCurrManager': int(request.form['YearsWithCurrManager']),
            'BusinessTravel': request.form['BusinessTravel'],
            'Department': request.form['Department'],
            'Gender': request.form['Gender'],
            'JobRole': request.form['JobRole'],
            'MaritalStatus': request.form['MaritalStatus'],
            'OverTime': request.form['OverTime']
        }
        df = pd.DataFrame([data])
        models = {
            "RandomForest": rf_model,
            "SVM": svm_model,
            "LogisticRegression": lr_model
        }
        best_prob = 0
        best_pred = ""
        for name, model in models.items():
            prob = model.predict_proba(df)[0][1]
            if prob > best_prob:
                best_prob = prob
                best_pred = "Yes" if prob >= 0.5 else "No"
        description = "Employee likely to leave" if best_pred=="Yes" else "Employee likely to stay"
        prediction = best_pred
        probability = round(best_prob, 2)
    return render_template("index.html",
                           prediction=prediction,
                           probability=probability,
                           description=description)
if __name__ == "__main__":
    app.run(debug=True)
