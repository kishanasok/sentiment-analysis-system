import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

model = joblib.load("model/sentiment_model.pkl")
test_data = pd.read_csv("dataset/test_all_cleaned.csv")

X_test = test_data["sentence"]
y_test = test_data["label"]
predictions = model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))