
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

data = {
    'text': [
        # Phishing emails
        "Congratulations! You've won a lottery. Click here to claim.",
        "Urgent! Verify your bank account immediately.",
        "Your account is blocked. Update your password now.",
        "You have won a free iPhone. Claim your prize today.",
        "Click this link to receive your reward.",
        "Your bank account needs immediate verification.",
        "You won a cash prize. Submit your details now.",
        "Your account will be suspended. Verify immediately.",
        "Update your payment information to avoid cancellation.",
        "Congratulations! Claim your free gift now.",

        # Safe emails
        "Your meeting is scheduled for tomorrow.",
        "Please find the attached project report.",
        "Hello, how are you doing today?",
        "Your assignment submission was successful.",
        "The college library will close at 5 PM.",
        "Thank you for attending the meeting.",
        "Your order has been delivered successfully.",
        "Please review the attached document.",
        "The team meeting starts at 10 AM.",
        "Your examination timetable is available."
    ],

    'label': [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ]
}


df = pd.DataFrame(data)

print("Dataset:")
print(df)

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

model = MultinomialMD()

model.fit(X_train_vectorized, y_train)

y_pred = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, y_pred)

report = classification_report(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.2f}")

print("Classification Report:")
print(report)
