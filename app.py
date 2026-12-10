from datetime import datetime
from html import escape
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGO_PATH = BASE_DIR / "assets" / "logo_crop.png"

# Accuracy mesurée avec src/verify_saved_model.py (jeu de test de 3 655 documents)
MODEL_ACCURACY = 74.2

st.set_page_config(page_title="Classif'Actu", page_icon="📰", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@500;600;700&display=swap');
.stApp { background: #F4F7FD; font-family: 'Inter', sans-serif; color: #111418; }
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display: none; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1120px; padding: 0 32px 24px; }
.st-key-header_bar { background: #fff; padding: 14px 0; box-shadow: 0 0 0 100vmax #fff, 0 1px 0 100vmax #E3E9F5; clip-path: inset(0 -100vmax -1px -100vmax); }[data-testid="stImage"] img { mix-blend-mode: multiply; }

.pill-wrap { text-align: right; padding-top: 12px; }
.pill { display: inline-block; padding: 8px 14px; border-radius: 999px; background: #EAF1FF; color: #1553CC; font-size: 14px; font-weight: 500; }

.hero { display: flex; flex-direction: column; align-items: center; gap: 14px; text-align: center; margin: 36px 0 28px; }
.hero-tag { padding: 6px 14px; border-radius: 999px; background: #fff; border: 1px solid #D5DEF0; color: #1553CC; font-size: 13px; font-weight: 600; letter-spacing: 0.04em; }
.hero-title { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 52px; line-height: 1.1; letter-spacing: -0.02em; color: #111418; }
.hero-title span { color: #1B5FE6; }
.hero-text { max-width: 640px; font-size: 18px; line-height: 1.55; color: #4A5568; }

.st-key-input_card { background: #fff; border: 1px solid #E3E9F5; border-radius: 24px; padding: 28px; box-shadow: 0 8px 30px rgba(27,95,230,0.08); }
[data-testid="stWidgetLabel"] p { font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 18px; color: #111418; }
[data-testid="stTextArea"] textarea { min-height: 150px; border-radius: 16px; border: 1.5px solid #D5DEF0; background: #FAFBFF; font-size: 16px; line-height: 1.6; }
.hint { font-size: 14px; color: #5B6475; padding-top: 12px; }
.st-key-input_card button { border-radius: 999px; min-height: 48px; padding: 0 24px; width: 100%; }
.st-key-input_card button p { color: inherit; font-size: 16px; font-weight: 600; }
.st-key-input_card [data-testid="stBaseButton-primary"] { background: #1B5FE6; color: #fff; border: 0; box-shadow: 0 6px 16px rgba(27,95,230,0.35); }
.st-key-input_card [data-testid="stBaseButton-secondary"] { background: #fff; color: #111418; border: 1.5px solid #D5DEF0; }

.result-card { display: flex; flex-wrap: wrap; gap: 32px; margin-top: 28px; background: #fff; border: 1px solid #E3E9F5; border-radius: 24px; padding: 28px; box-shadow: 0 8px 30px rgba(27,95,230,0.08); }
.result-left { flex: 1 1 320px; min-width: 0; display: flex; flex-direction: column; gap: 14px; }
.result-right { flex: 1.3 1 420px; min-width: 0; display: flex; flex-direction: column; gap: 16px; }
.eyebrow { font-size: 13px; font-weight: 600; letter-spacing: 0.06em; color: #1553CC; }
.result-class { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 30px; line-height: 1.2; overflow-wrap: anywhere; }
.muted { margin-top: 8px; font-size: 15px; color: #4A5568; }
.result-prob { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 56px; line-height: 1; color: #1B5FE6; }
.result-title { font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 20px; }
.bar-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; }
.bar-name { flex: 1 1 220px; font-size: 14px; font-weight: 500; }
.bar-track { flex: 2 1 160px; height: 10px; border-radius: 999px; background: #E8EEFB; overflow: hidden; }
.bar-track.big { height: 12px; flex: none; width: 100%; }
.bar-fill { height: 100%; border-radius: 999px; background: #8FB0F3; }
.bar-fill.main { background: #1B5FE6; }
.bar-val { width: 70px; text-align: right; font-size: 14px; font-weight: 600; }

.stats { display: flex; flex-wrap: wrap; gap: 20px; margin-top: 28px; }
.stat { flex: 1 1 240px; background: #fff; border: 1px solid #E3E9F5; border-radius: 20px; padding: 22px 24px; }
.stat-num { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 34px; color: #1B5FE6; }
.stat-label { margin-top: 4px; font-size: 15px; color: #4A5568; }

.site-footer { text-align: center; font-size: 14px; line-height: 1.5; color: #5B6475; padding: 36px 0 16px; }
.site-footer strong { color: #111418; font-weight: 500; }
</style>
"""


def fr(value, decimals=1):
    return f"{value:.{decimals}f}".replace(".", ",")


def clear_text():
    st.session_state["article"] = ""


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    class_names = joblib.load(MODELS_DIR / "class_names.pkl")
    return model, vectorizer, class_names


st.markdown(CSS, unsafe_allow_html=True)

try:
    model, vectorizer, class_names = load_artifacts()
except Exception as error:
    st.error(f"Impossible de charger les modèles : {error}")
    st.stop()

# En-tête : logo
with st.container(key="header_bar"):
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=210)
    else:
        st.markdown("### Classif'Actu")

# Présentation
st.markdown(
    '<div class="hero">'
    '<div class="hero-title">Classifiez un article <span>en un clic</span></div>'
    '<div class="hero-text">Collez le texte d\'un article en anglais : Classif\'Actu prédit sa catégorie '
    'parmi 20 thèmes grâce à TF-IDF et à la Logistic Regression.</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Zone de saisie
with st.container(key="input_card"):
    article = st.text_area(
        "Contenu de l'article",
        key="article",
        height=170,
        placeholder="Collez ici le texte de l'article...",
    )
    col_hint, col_clear, col_go = st.columns([3, 1.2, 2])
    with col_hint:
        st.markdown('<div class="hint">Texte en anglais recommandé</div>', unsafe_allow_html=True)
    with col_clear:
        st.button("Effacer", on_click=clear_text)
    with col_go:
        classify = st.button("Classifier l'article", type="primary")

# Résultat
if classify:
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
            top_indices = probabilities.argsort()[::-1][:5]

            names = [escape(str(class_names[int(model.classes_[i])])) for i in top_indices]
            percents = [float(probabilities[i]) * 100 for i in top_indices]

            rows = ""
            for rank, (name, pct) in enumerate(zip(names, percents)):
                fill_class = "bar-fill main" if rank == 0 else "bar-fill"
                rows += (
                    f'<div class="bar-row"><span class="bar-name">{name}</span>'
                    f'<div class="bar-track"><div class="{fill_class}" style="width:{pct:.2f}%"></div></div>'
                    f'<span class="bar-val">{fr(pct, 2)} %</span></div>'
                )

            st.markdown(
                '<div class="result-card">'
                '<div class="result-left">'
                '<span class="eyebrow">CATÉGORIE PRÉDITE</span>'
                f'<div class="result-class">{names[0]}</div>'
                '<span class="muted">Probabilité estimée</span>'
                f'<div class="result-prob">{fr(percents[0])} %</div>'
                f'<div class="bar-track big"><div class="bar-fill main" style="width:{percents[0]:.1f}%"></div></div>'
                '</div>'
                '<div class="result-right">'
                '<div class="result-title">Top 5 des catégories</div>'
                f'{rows}'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

# Statistiques du modèle
vocabulary_size = f"{len(vectorizer.vocabulary_):,}".replace(",", " ")
st.markdown(
    '<div class="stats">'
    f'<div class="stat"><div class="stat-num">{len(class_names)}</div>'
    '<div class="stat-label">catégories du dataset 20 Newsgroups</div></div>'
    f'<div class="stat"><div class="stat-num">{fr(MODEL_ACCURACY)} %</div>'
    '<div class="stat-label">Accuracy du modèle sur le jeu de test</div></div>'
    f'<div class="stat"><div class="stat-num">{vocabulary_size}</div>'
    '<div class="stat-label">caractéristiques TF-IDF</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

# Pied de page
st.markdown(
    '<div class="site-footer">'
    f'<strong>© {datetime.now().year} Classif\'Actu. Tous droits réservés.</strong><br>'
    'Projet universitaire de Machine Learning · Modèle entraîné sur des textes en anglais'
    '</div>',
    unsafe_allow_html=True,
)