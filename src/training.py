import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

model = joblib.load(MODELS_DIR / "best_model.pkl")
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
class_names = joblib.load(MODELS_DIR / "class_names.pkl")

print("Models loaded successfully!")
print("Model:", type(model).__name__)
print("Vectorizer:", type(vectorizer).__name__)
print("Number of classes:", len(class_names))