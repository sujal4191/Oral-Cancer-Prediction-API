from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import pickle

# ===========================
# Load Model
# ===========================

model = pickle.load(open("oral_cancer_model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

# ===========================
# FastAPI App
# ===========================

app = FastAPI(
    title="Oral Cancer Prediction API",
    description="""
    Machine Learning API that predicts Oral Cancer using a
    Random Forest Classifier.

    Features
    ✔ Prediction
    ✔ Confidence Score
    ✔ Risk Level
    ✔ Recommendation
    """,
    version="1.0.0",
)

# ===========================
# Input Model
# ===========================

class Patient(BaseModel):
    Country: str
    Age: int
    Gender: str
    Tobacco_Use: str
    Alcohol_Consumption: str
    HPV_Infection: str
    Betel_Quid_Use: str
    Chronic_Sun_Exposure: str
    Poor_Oral_Hygiene: str
    Diet: str
    Family_History_of_Cancer: str
    Compromised_Immune_System: str
    Oral_Lesions: str
    Unexplained_Bleeding: str
    Difficulty_Swallowing: str
    White_or_Red_Patches_in_Mouth: str
    Tumor_Size_cm: float
    Cancer_Stage: int
    Treatment_Type: str
    Survival_Rate_5_Year: float
    Cost_of_Treatment_USD: float
    Economic_Burden: float
    Early_Diagnosis: str


# ===========================
# Home Endpoint
# ===========================

@app.get("/")
def home():

    return {
        "Project": "Oral Cancer Prediction API",
        "Version": "1.0.0",
        "Developer": "Sujal Gupta",
        "Status": "Running"
    }


# ===========================
# Health Check
# ===========================

@app.get("/health")
def health():

    return {
        "API": "Healthy",
        "Model": "Loaded",
        "Status": "Running"
    }


# ===========================
# Prediction Endpoint
# ===========================

@app.post("/predict")
def predict(data: Patient):

    try:

        input_data = {
            "Country": data.Country,
            "Age": data.Age,
            "Gender": data.Gender,
            "Tobacco Use": data.Tobacco_Use,
            "Alcohol Consumption": data.Alcohol_Consumption,
            "HPV Infection": data.HPV_Infection,
            "Betel Quid Use": data.Betel_Quid_Use,
            "Chronic Sun Exposure": data.Chronic_Sun_Exposure,
            "Poor Oral Hygiene": data.Poor_Oral_Hygiene,
            "Diet (Fruits & Vegetables Intake)": data.Diet,
            "Family History of Cancer": data.Family_History_of_Cancer,
            "Compromised Immune System": data.Compromised_Immune_System,
            "Oral Lesions": data.Oral_Lesions,
            "Unexplained Bleeding": data.Unexplained_Bleeding,
            "Difficulty Swallowing": data.Difficulty_Swallowing,
            "White or Red Patches in Mouth": data.White_or_Red_Patches_in_Mouth,
            "Tumor Size (cm)": data.Tumor_Size_cm,
            "Cancer Stage": data.Cancer_Stage,
            "Treatment Type": data.Treatment_Type,
            "Survival Rate (5-Year, %)": data.Survival_Rate_5_Year,
            "Cost of Treatment (USD)": data.Cost_of_Treatment_USD,
            "Economic Burden (Lost Workdays per Year)": data.Economic_Burden,
            "Early Diagnosis": data.Early_Diagnosis
        }

        df = pd.DataFrame([input_data])

        # Encode categorical columns
        for column in df.columns:
            if column in encoders:
                df[column] = encoders[column].transform(df[column])

        # Prediction
        prediction = model.predict(df)[0]

        # Probability
        probability = model.predict_proba(df)[0]

        confidence = round(max(probability) * 100, 2)

        # Decode prediction(Convert Back to Text)
        prediction_label = encoders["Oral Cancer (Diagnosis)"].inverse_transform([prediction])[0]

        # Risk Level
        if confidence >= 90:
            risk_level = "High"

        elif confidence >= 70:
            risk_level = "Medium"

        else:
            risk_level = "Low"

        # Recommendation
        if prediction_label == "Yes":

            recommendation = (
                "Consult an oncologist or oral specialist immediately."
            )

        else:

            recommendation = (
                "Maintain good oral hygiene and schedule regular dental check-ups."
            )

        # Final Response
        return {

            "Prediction": prediction_label,

            "Confidence Score": f"{confidence}%",

            "Risk Level": risk_level,

            "Recommendation": recommendation,

            "Patient Details": {
                "Country": data.Country,
                "Age": data.Age,
                "Gender": data.Gender
            },

            "Model": {
                "Algorithm": "Random Forest Classifier",
                "Framework": "FastAPI",
                "Version": "1.0"
            }

        }

    except Exception as e:
# This code is called exception handling. It is used to return a proper error message to the client instead of crashing the API.
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )