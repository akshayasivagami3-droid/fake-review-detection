import pandas as pd
from preprocessing import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("reviews.csv")

# Preprocess text
df["clean_review"] = df["review_text"].apply(clean_text)

# Vectorize
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_review"])
y = df["label"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test custom review
def predict_review(review_text):
    cleaned = clean_text(review_text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)
    return prediction[0]

if __name__ == "__main__":
    new_review = "This product is very bad and waste of money"
    result = predict_review(new_review)
    if result == 0:
        print("Genuine Review")
    else:
        print("Fake Review")
if __name__ == "__main__":
    new_review = "This product is very bad and waste of money"
    result = predict_review(new_review)
    print(result)