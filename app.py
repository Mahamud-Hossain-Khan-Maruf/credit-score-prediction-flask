from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

from sklearn.base import BaseEstimator, TransformerMixin
app = Flask(__name__)   # <-- ADD THIS
# ==========================================================
# Custom Transformer
# ==========================================================

class LoanFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        X = X.copy()

        X["Loan_Count"] = (

            X["Type_of_Loan"]

            .fillna("")

            .apply(

                lambda x: len(

                    [

                        loan

                        for loan in str(x).split(",")

                        if loan.strip()

                    ]

                )

            )

        )

        X.drop(

            columns=["Type_of_Loan"],

            inplace=True

        )

        return X


# ==========================================================
# NOW load the model
# ==========================================================

MODEL_PATH = os.path.join(
    "models",
    "Stacking_Model.pkl"
)

LABEL_PATH = os.path.join(
    "models",
    "Label_Encoder.pkl"
)

model = joblib.load(MODEL_PATH)

label_encoder = joblib.load(LABEL_PATH)


# ==========================================================
# Home Page
# ==========================================================

@app.route("/")

def home():

    return render_template("index.html")

# ==========================================================
# Prediction
# ==========================================================

@app.route("/predict", methods=["POST"])

def predict():

    try:

        data = {

            "Month": request.form["Month"],

            "Age": float(request.form["Age"]),

            "Occupation": request.form["Occupation"],

            "Annual_Income": float(request.form["Annual_Income"]),

            "Monthly_Inhand_Salary": float(
                request.form["Monthly_Inhand_Salary"]
            ),

            "Num_Bank_Accounts": int(
                request.form["Num_Bank_Accounts"]
            ),

            "Num_Credit_Card": int(
                request.form["Num_Credit_Card"]
            ),

            "Interest_Rate": float(
                request.form["Interest_Rate"]
            ),

            "Num_of_Loan": int(
                request.form["Num_of_Loan"]
            ),

            "Type_of_Loan": request.form["Type_of_Loan"],

            "Delay_from_due_date": int(
                request.form["Delay_from_due_date"]
            ),

            "Num_of_Delayed_Payment": int(
                request.form["Num_of_Delayed_Payment"]
            ),

            "Changed_Credit_Limit": float(
                request.form["Changed_Credit_Limit"]
            ),

            "Num_Credit_Inquiries": int(
                request.form["Num_Credit_Inquiries"]
            ),

            "Credit_Mix": request.form["Credit_Mix"],

            "Outstanding_Debt": float(
                request.form["Outstanding_Debt"]
            ),

            "Credit_Utilization_Ratio": float(
                request.form["Credit_Utilization_Ratio"]
            ),

            "Credit_History_Age": float(
                request.form["Credit_History_Age"]
            ),

            "Payment_of_Min_Amount":
                request.form["Payment_of_Min_Amount"],

            "Total_EMI_per_month": float(
                request.form["Total_EMI_per_month"]
            ),

            "Amount_invested_monthly": float(
                request.form["Amount_invested_monthly"]
            ),

            "Payment_Behaviour":
                request.form["Payment_Behaviour"],

            "Monthly_Balance": float(
                request.form["Monthly_Balance"]
            )

        }

        df = pd.DataFrame([data])

        prediction = model.predict(df)

        prediction = label_encoder.inverse_transform(
            prediction
        )[0]

        return render_template(

            "index.html",

            prediction=prediction

        )

    except Exception as e:

        print(traceback.format_exc())

        return render_template(

            "index.html",

            prediction="Prediction Error",

            error=str(e)

        )

# ==========================================================
# Run
# ==========================================================

if __name__ == "__main__":

    app.run(

        debug=True

    )