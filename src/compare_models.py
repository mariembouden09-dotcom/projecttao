from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

from preprocessing import clean_texts, remove_duplicates


def load_and_prepare_data():
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    texts, labels = clean_texts(data.data, data.target)
    texts, labels = remove_duplicates(texts, labels)
    return texts, labels


def split_and_vectorize(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return X_train_tfidf, X_test_tfidf, y_train, y_test


def evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test):
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        rows.append({
            "Modèle": name,
            "Accuracy": accuracy_score(y_test, y_pred) * 100,
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
            "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100,
        })
    return pd.DataFrame(rows).round(2)


def main():
    X, y = load_and_prepare_data()
    print("Documents après preprocessing :", len(X), len(y))
    X_train_tfidf, X_test_tfidf, y_train, y_test = split_and_vectorize(X, y)
    print("Shape X_train :", X_train_tfidf.shape)
    print("Shape X_test :", X_test_tfidf.shape)
    results = evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()