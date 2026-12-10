from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(page_title="Classif'Actu", page_icon="📰", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    class_names = joblib.load(MODELS_DIR / "class_names.pkl")
    return model, vectorizer, class_names


try:
    model, vectorizer, class_names = load_artifacts()
except Exception as error:
    st.error(f"Impossible de charger les modèles : {error}")
    st.stop()

st.title("📰 Classif'Actu")
st.write(
    "Collez le contenu d'un article (en anglais) et l'application prédit "
    "sa catégorie parmi les 20 catégories du dataset 20 Newsgroups."
)
st.caption("Modèle : Logistic Regression · Représentation : TF-IDF (10 000 caractéristiques)")

article = st.text_area(
    "Contenu de l'article",
    height=250,
    placeholder="Collez ici le texte de l'article...",
)

if st.button("Classifier l'article", type="primary"):
    if not article.strip():
        st.warning("Veuillez saisir le texte d'un article avant de classifier.")
    else:
        article_tfidf = vectorizer.transform([article])

        if article_tfidf.nnz == 0:
            st.warning(
                "Aucun mot connu du modèle n'a été trouvé dans ce texte. "
                "La prédiction ne serait pas fiable."
            )
        else:
            probabilities = model.predict_proba(article_tfidf)[0]
            best_index = probabilities.argmax()
            predicted_class = class_names[int(model.classes_[best_index])]

            st.success(f"Catégorie prédite : **{predicted_class}**")
            st.metric("Probabilité estimée", f"{probabilities[best_index] * 100:.1f} %")

            top_indices = probabilities.argsort()[::-1][:5]
            top = pd.DataFrame({
                "Catégorie": [class_names[int(model.classes_[i])] for i in top_indices],
                "Probabilité (%)": [round(float(probabilities[i]) * 100, 2) for i in top_indices],
            })

            st.subheader("Top 5 des catégories")
            st.bar_chart(top.set_index("Catégorie"))
            st.dataframe(top, hide_index=True)