
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import pickle

import pandas as pd
df=pd.read_csv("oral_cancer_prediction_dataset.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

df.drop("ID", axis=1, inplace=True)

encoders = {}

for column in df.select_dtypes(include=["object", "string"]).columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column].astype(str))
    encoders[column] = le
print("\nColumn Data Types:")
print(df.dtypes)

print("\nObject Columns:")
print(df.select_dtypes(include="object").columns.tolist())
X=df.drop("Oral Cancer (Diagnosis)", axis=1)
y=df["Oral Cancer (Diagnosis)"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model=RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred=model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

pickle.dump(model, open("oral_cancer_model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))
import pandas as pd

df = pd.read_csv("oral_cancer_prediction_dataset.csv")

for col in df.select_dtypes(include=["object", "string"]).columns:
    print(f"\n{col}")
    print(df[col].unique())
print(df["Cancer Stage"].unique())    
print("\nModel Saved Successfully ")
print("Encoders Saved Successfully ")


