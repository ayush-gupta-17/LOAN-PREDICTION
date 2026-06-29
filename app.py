import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

MODEL_FILE = "loan_model.pkl"

# ==========================
# Train Model (First Time)
# ==========================
if not os.path.exists(MODEL_FILE):

    df = pd.read_csv("loan_data.csv")

    # Drop Customer ID
    df.drop("Customer_ID", axis=1, inplace=True)

    # Label Encoding
    encoders = {}

    categorical_cols = [
        "Gender",
        "Marital_Status",
        "Education",
        "Loan_Status",
        "Property_Area",
        "Loan_Approval"
    ]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop("Loan_Approval", axis=1)
    y = df["Loan_Approval"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("\nModel Trained Successfully!")
    print("Accuracy :", round(accuracy_score(y_test, pred) * 100, 2), "%")

    joblib.dump((model, encoders), MODEL_FILE)

else:
    model, encoders = joblib.load(MODEL_FILE)

# ==========================
# Prediction
# ==========================

print("\n========== Loan Approval Predictor ==========\n")

gender = input("Gender (Male/Female): ")
marital = input("Marital Status (Yes/No): ")
dependents = int(input("Number of Dependents: "))
education = input("Education (Graduate/Not Graduate): ")
loan_status = input("Existing Loan Status (Yes/No): ")
income = float(input("Annual Income: "))
credit = int(input("Credit Score: "))
loan_amount = float(input("Loan Amount: "))
term = int(input("Loan Term (months): "))
property_area = input("Property Area (Urban/Semiurban/Rural): ")

gender = encoders["Gender"].transform([gender])[0]
marital = encoders["Marital_Status"].transform([marital])[0]
education = encoders["Education"].transform([education])[0]
loan_status = encoders["Loan_Status"].transform([loan_status])[0]
property_area = encoders["Property_Area"].transform([property_area])[0]

sample = [[
    gender,
    marital,
    dependents,
    education,
    loan_status,
    income,
    credit,
    loan_amount,
    term,
    property_area
]]

prediction = model.predict(sample)[0]

result = encoders["Loan_Approval"].inverse_transform([prediction])[0]

print("\n==============================")
print("Loan Prediction :", result)
print("==============================")