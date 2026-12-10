from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from compare_models import load_and_prepare_data

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def main():
    X, y = load_and_prepare_data()

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(MODELS_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    class_names = joblib.load(MODELS_DIR / "class_names.pkl")

    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)

    print("Taille X_test :", len(X_test))
    print("Taille du vocabulaire TF-IDF :", len(vectorizer.vocabulary_))
    print("Nombre de classes :", len(class_names))
    print("Accuracy du modèle sauvegardé :", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("F1-score du modèle sauvegardé :", round(f1_score(y_test, y_pred, average="weighted") * 100, 2), "%")


if __name__ == "__main__":
    main()