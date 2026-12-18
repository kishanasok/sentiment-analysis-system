# Sentiment Analysis System

A machine learning project that classifies text into three sentiment categories: Positive, Negative and Neutral.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Joblib
- Flask
- HTML

## Methodology
1. Cleaned and preprocessed the text datasets.
2. Converted text into numerical features using TF-IDF.
3. Trained a Logistic Regression model.
4. Evaluated the model using a test dataset.
5. Developed a web application using Flask and HTML.

## Model Performance
- **Test Accuracy:** 66.41%

## Project Structure
- `dataset/` – Training, validation and test datasets.
- `model/` – Saved trained model.
- `src/` – Preprocessing, training and evaluation scripts.
- `templates/` – HTML website interface.
- `app.py` – Flask application.
- `requirements.txt` – Required Python libraries.

## How to Run

1. Install the required libraries:
   `pip install -r requirements.txt`

2. Run the application:
   `python app.py`

3. Open the local Flask URL in your browser.

## Screenshots

### Main Website
![Main Website](screenshots/home.png)

### Positive Sentiment
![Positive Prediction](screenshots/positive.png)

### Negative Sentiment
![Negative Prediction](screenshots/negative.png)

### Neutral Sentiment
![Neutral Prediction](screenshots/neutral.png)

## Sentiment Categories
- Positive
- Negative
- Neutral
