import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

train_data = pd.read_csv("dataset/train_all_cleaned.csv")
val_data = pd.read_csv("dataset/val_all_cleaned.csv")
X_train = train_data["sentence"]
y_train = train_data["label"]
X_val = val_data["sentence"]
y_val = val_data["label"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=100000,
    min_df=2
    )),

    ("classifier", LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
    ))  
])

model.fit(X_train, y_train)
print("Training completed!")

predictions = model.predict(X_val)
accuracy = accuracy_score(y_val, predictions)
print("\nValidation Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_val, predictions))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sentiment_model.pkl")
print("\nModel saved successfully!")