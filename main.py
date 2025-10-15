# main.py
# Simple Movie Review Sentiment Classifier (Beginner version)

import nltk
from nltk.corpus import movie_reviews
from random import shuffle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def ensure_nltk_data():
    """
    Downloads the small NLTK resources we need (only once).
    Safe to run multiple times; it will skip if already present.
    """
    try:
        nltk.data.find("corpora/movie_reviews")
    except LookupError:
        nltk.download("movie_reviews")
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

def load_data():
    """
    Loads raw text and labels ('pos'/'neg') from NLTK movie_reviews.
    Returns: texts (list[str]), labels (list[str])
    """
    documents = [
        (movie_reviews.raw(fileid), category)
        for category in movie_reviews.categories()
        for fileid in movie_reviews.fileids(category)
    ]
    shuffle(documents)
    texts = [doc for doc, label in documents]
    labels = [label for doc, label in documents]
    return texts, labels

def vectorize_train(texts, labels):
    """
    Splits data, builds TF-IDF features, trains a Logistic Regression model.
    Returns: vectorizer, model, X_test_tfidf, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    return vectorizer, model, X_test_tfidf, y_test

def evaluate(model, X_test_tfidf, y_test):
    """
    Prints accuracy and a simple metrics report.
    """
    y_pred = model.predict(X_test_tfidf)
    print("\n=== Evaluation ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

def try_samples(vectorizer, model):
    """
    Try a few custom sentences to see predictions.
    """
    samples = [
        "The movie was surprisingly amazing and emotional!",
        "I hated every minute of it. Boring and predictable.",
        "Not bad, some parts were good but it was too long.",
    ]
    X = vectorizer.transform(samples)
    preds = model.predict(X)
    print("\n=== Sample Predictions ===")
    for s, p in zip(samples, preds):
        print(f"[{p}] {s}")

if __name__ == "__main__":
    print("Setting up…")
    ensure_nltk_data()
    print("Loading data…")
    texts, labels = load_data()
    print("Training model…")
    vectorizer, model, X_test_tfidf, y_test = vectorize_train(texts, labels)
    evaluate(model, X_test_tfidf, y_test)
    try_samples(vectorizer, model)
    print("\nDone ✅")
