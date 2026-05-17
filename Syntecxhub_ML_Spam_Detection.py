import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Sample dataset (replace with your own CSV if needed)
data = {
    "message": [
        "Congratulations! You won a free lottery ticket",
        "Hello friend, how are you?",
        "Claim your free prize now",
        "Let's meet tomorrow",
        "Win cash now!!!",
        "Are you coming to class?"
    ],
    "label": ["spam", "ham", "spam", "ham", "spam", "ham"]
}

df = pd.DataFrame(data)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df["message"] = df["message"].apply(clean_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

# Pipeline: TF-IDF + Naive Bayes
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "spam_detection_model.pkl")

print("\nModel saved as spam_detection_model.pkl")

# CLI Prediction
while True:
    user_input = input("\nEnter a message to classify (or type 'exit'): ")

    if user_input.lower() == "exit":
        print("Exiting Spam Detector.")
        break

    cleaned_input = clean_text(user_input)
    prediction = model.predict([cleaned_input])[0]

    print("Prediction:", prediction.upper())