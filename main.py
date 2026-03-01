# 📧 SMART SPAM SYSTEM (AUTO TRAIN + SAFE FEEDBACK)

# pip install pandas scikit-learn mysql-connector-python joblib
# python main.py

import os
import pandas as pd
import re
import mysql.connector
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("\n📧 Smart Spam Detection System\n")


# DB CONNECTION
def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Paavan@278",
        database="spam_db",
    )


# TEXT CLEANING
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# TRAIN MODEL
def train_model():
    # Load CSV
    data = pd.read_csv("spam.csv", encoding="latin-1")
    data = data.rename(columns={"v1": "label", "v2": "text"})
    data = data[["label", "text"]]
    data["label"] = data["label"].map({"ham": 0, "spam": 1})

    # Load DB data (only labeled)
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT message, actual_label FROM emails WHERE actual_label IS NOT NULL"
    )
    db_data = cursor.fetchall()
    conn.close()

    # Merge DB + CSV
    if db_data:
        db_df = pd.DataFrame(db_data, columns=["text", "label"])
        data = pd.concat([data, db_df], ignore_index=True)

    # Clean text
    data["text"] = data["text"].apply(clean_text)

    # Split input/output
    X = data["text"]
    y = data["label"]

    # Vectorization
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), max_features=5500
    )
    X_vec = vectorizer.fit_transform(X)

    # Train model
    model = LogisticRegression(max_iter=200)
    model.fit(X_vec, y)

    # Save
    joblib.dump(model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")

    return model, vectorizer


# LOAD / TRAIN
if os.path.exists("model.pkl"):
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    print("✅ Model Loaded")
else:
    print("⚙ Training Model...")
    model, vectorizer = train_model()


# SAVE EMAIL
def save_email(msg, pred, label):
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO emails (message, prediction, actual_label) VALUES (%s, %s, %s)",
        (msg, int(pred), int(label)),
    )

    conn.commit()
    conn.close()


# SAFE FEEDBACK
def safe_feedback(pred, prob, user_label):
    """
    Filters incorrect user feedback.
    """

    # High confidence → trust model
    if prob >= 0.90:
        return pred

    if prob <= 0.10:
        return pred

    # If user agrees → accept
    if user_label == pred:
        return user_label

    # Else → ignore user
    return pred


# MAIN LOOP
counter = 0

while True:
    msg = input("\n💬 Enter email (exit to stop): ")

    if msg.lower() == "exit":
        break

    # Clean & transform
    clean_msg = clean_text(msg)
    vec = vectorizer.transform([clean_msg])

    # Prediction
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    # Output
    if pred == 1:
        print(f"🚫 SPAM ({prob*100:.2f}%)")
    else:
        print(f"✅ HAM ({(1-prob)*100:.2f}%)")

    # Default label = model
    label = pred

    # User feedback
    user = input("❓ Feedback (0=ham,1=spam, skip=enter): ")

    if user in ["0", "1"]:
        label = safe_feedback(pred, prob, int(user))
        print("🤖 Safe feedback applied")

    # Save to DB
    save_email(msg, pred, label)

    counter += 1
    print(f"Total Emails Processed: {counter}")

    # Auto retrain after 10 inputs
    if counter % 10 == 0:
        print("\n🔄 Auto Retraining...")
        model, vectorizer = train_model()
