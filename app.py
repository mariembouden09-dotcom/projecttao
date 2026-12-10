from datetime import datetime
from html import escape
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGO_PATH = BASE_DIR / "assets" / "logo_crop.png"
FAVICON_PATH = BASE_DIR / "assets" / "favicon.png"

# Accuracy mesurée avec src/verify_saved_model.py (jeu de test de 3 655 documents)
MODEL_ACCURACY = 74.2

st.set_page_config(
    page_title="Classif'Actu",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "📰",
    layout="wide",
)

# Palettes de couleurs : mode clair et mode sombre
LIGHT = {
    "scheme": "light", "bg": "#F4F7FD", "page-bg": "#F4F7FD", "surface": "#FFFFFF",
    "card": "#FFFFFF", "header": "#FFFFFF", "border": "#E3E9F5", "border-strong": "#D5DEF0",
    "text": "#111418", "muted": "#4A5568", "subtle": "#5B6475", "accent": "#1B5FE6",
    "accent-text": "#1553CC", "num-bg": "none", "num-fill": "#1B5FE6", "track": "#E8EEFB",
    "bar": "#8FB0F3", "bar-main": "#1B5FE6", "input": "#FAFBFF", "btn-bg": "#1B5FE6",
    "btn-shadow": "0 6px 16px rgba(27,95,230,0.35)", "card-shadow": "0 8px 30px rgba(27,95,230,0.08)",
    "hover-glow": "rgba(27,95,230,0.18)", "logo-filter": "none", "logo-blend": "multiply",
}
DARK = {
    "scheme": "dark", "bg": "#090A12",
    "page-bg": "radial-gradient(900px 520px at 12% -8%, rgba(79,116,255,0.20), transparent 60%), "
               "radial-gradient(760px 520px at 92% 6%, rgba(143,123,255,0.14), transparent 60%), #090A12",
    "surface": "#12141F", "card": "linear-gradient(160deg, #181B2E 0%, #0F111C 100%)",
    "header": "#0B0C16", "border": "#232842", "border-strong": "#2D3354",
    "text": "#F3F5FF", "muted": "#A3A9C4", "subtle": "#8A90AC", "accent": "#5B7CFF",
    "accent-text": "#8FA6FF", "num-bg": "linear-gradient(90deg, #6A8CFF, #A58BFF)", "num-fill": "transparent",
    "track": "#1B1F35", "bar": "#3B4C99", "bar-main": "linear-gradient(90deg, #4F74FF, #8F7BFF)",
    "input": "#0C0E1A", "btn-bg": "linear-gradient(90deg, #4F74FF, #7A6BFF)",
    "btn-shadow": "0 8px 28px rgba(91,124,255,0.45)", "card-shadow": "0 10px 40px rgba(0,0,0,0.55)",
    "hover-glow": "rgba(91,124,255,0.25)", "logo-filter": "invert(1) hue-rotate(180deg)", "logo-blend": "screen",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@500;600;700&display=swap');

@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes fillbar { from { width: 0; } to { width: var(--w); } }

html, body { background: var(--bg); }
.stApp { background: var(--page-bg); background-attachment: fixed; font-family: 'Inter', sans-serif; color: var(--text); }
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display: none; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1120px; padding: 0 32px 24px; }

.st-key-header_bar { background: var(--header); padding: 14px 0; box-shadow: 0 0 0 100vmax var(--header), 0 1px 0 100vmax var(--border); clip-path: inset(0 -100vmax -1px -100vmax); }
.st-key-dark_mode { display: flex; justify-content: flex-end; padding-top: 10px; }
.st-key-dark_mode p { color: var(--text); font-weight: 500; }
[data-testid="stImage"] img { filter: var(--logo-filter); mix-blend-mode: var(--logo-blend); }

.hero { display: flex; flex-direction: column; align-items: center; gap: 14px; text-align: center; margin: 48px 0 28px; animation: fadeUp 0.7s ease both; }
.hero-title { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 52px; line-height: 1.1; letter-spacing: -0.02em; color: var(--text); }
.hero-title span, .result-prob, .stat-num { background: var(--num-bg); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: var(--num-fill); color: var(--num-fill); }
.hero-text { max-width: 640px; font-size: 18px; line-height: 1.55; color: var(--muted); }

.st-key-input_card { background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 28px; box-shadow: var(--card-shadow); animation: fadeUp 0.7s 0.1s ease both; }
[data-testid="stWidgetLabel"] p { font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 18px; color: var(--text); }
[data-testid="stTextArea"] [data-baseweb="textarea"] { background: var(--input); border-color: var(--border-strong); border-radius: 16px; }
[data-testid="stTextArea"] textarea { min-height: 150px; border-radius: 16px; border: 1.5px solid var(--border-strong); background: var(--input); color: var(--text); font-size: 16px; line-height: 1.6; }
.hint { font-size: 14px; color: var(--subtle); padding-top: 12px; }
.st-key-input_card button { border-radius: 999px; min-height: 48px; padding: 0 24px; width: 100%; transition: transform 0.15s ease, filter 0.15s ease; }
.st-key-input_card button:hover { transform: translateY(-2px); }
.st-key-input_card button p { color: inherit; font-size: 16px; font-weight: 600; }
.st-key-input_card [data-testid="stBaseButton-primary"],
.st-key-input_card [data-testid="stBaseButton-primary"]:hover,
.st-key-input_card [data-testid="stBaseButton-primary"]:focus { background: var(--btn-bg); color: #fff; border: 0; box-shadow: var(--btn-shadow); }
.st-key-input_card [data-testid="stBaseButton-primary"]:hover { filter: brightness(1.1); }
.st-key-input_card [data-testid="stBaseButton-secondary"] { background: var(--surface); color: var(--text); border: 1.5px solid var(--border-strong); }

.result-card { display: flex; flex-wrap: wrap; gap: 32px; margin-top: 28px; background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 28px; box-shadow: var(--card-shadow); animation: fadeUp 0.6s ease both; }
.result-left { flex: 1 1 320px; min-width: 0; display: flex; flex-direction: column; gap: 14px; }
.result-right { flex: 1.3 1 420px; min-width: 0; display: flex; flex-direction: column; gap: 16px; }
.eyebrow { font-size: 13px; font-weight: 600; letter-spacing: 0.06em; color: var(--accent-text); }
.result-class { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 30px; line-height: 1.2; overflow-wrap: anywhere; color: var(--text); }
.muted { margin-top: 8px; font-size: 15px; color: var(--muted); }
.result-prob { width: fit-content; font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 56px; line-height: 1; }
.result-title { font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 20px; color: var(--text); }
.bar-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; }
.bar-name { flex: 1 1 220px; font-size: 14px; font-weight: 500; color: var(--text); }
.bar-track { flex: 2 1 160px; height: 10px; border-radius: 999px; background: var(--track); overflow: hidden; }
.bar-track.big { height: 12px; flex: none; width: 100%; }
.bar-fill { height: 100%; width: var(--w); border-radius: 999px; background: var(--bar); animation: fillbar 0.9s cubic-bezier(0.2, 0.7, 0.2, 1) both; }
.bar-fill.main { background: var(--bar-main); }
.bar-val { width: 70px; text-align: right; font-size: 14px; font-weight: 600; color: var(--text); }

.stats { display: flex; flex-wrap: wrap; gap: 20px; margin-top: 28px; }
.stat { flex: 1 1 240px; background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 22px 24px; animation: fadeUp 0.6s ease both; transition: transform 0.2s ease, box-shadow 0.2s ease; }
.stat:nth-child(2) { animation-delay: 0.1s; }
.stat:nth-child(3) { animation-delay: 0.2s; }
.stat:hover { transform: translateY(-4px); box-shadow: 0 12px 32px var(--hover-glow); }
.stat-num { width: fit-content; font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 34px; }
.stat-label { margin-top: 4px; font-size: 15px; color: var(--muted); }

.site-footer { text-align: center; font-size: 14px; line-height: 1.5; color: var(--subtle); padding: 36px 0 16px; }
.site-footer strong { color: var(--text); font-weight: 500; }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def fr(value, decimals=1):
    return f"{value:.{decimals}f}".replace(".", ",")


def clear_text():
    st.session_state["article"] = ""


def theme_css(dark):
    palette = DARK if dark else LIGHT
    variables = "".join(f"--{name}: {value};" for name, value in palette.items() if name != "scheme")
    return f"<style>:root {{ {variables} color-scheme: {palette['scheme']}; }}</style>"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    class_names = joblib.load(MODELS_DIR / "class_names.pkl")
    return model, vectorizer, class_names


# Le mode sombre est lu avant l'affichage pour appliquer les bonnes couleurs
dark_mode = st.session_state.get("dark_mode", False)
st.markdown(theme_css(dark_mode), unsafe_allow_html=True)
st.markdown(CSS, unsafe_allow_html=True)

try:
    model, vectorizer, class_names = load_artifacts()
except Exception as error:
    st.error(f"Impossible de charger les modèles : {error}")
    st.stop()

# En-tête : logo + interrupteur du mode sombre
with st.container(key="header_bar"):
    header_left, header_right = st.columns([3, 1])
    with header_left:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=210)
        else:
            st.markdown("### Classif'Actu")
    with header_right:
        st.toggle("Mode sombre", key="dark_mode")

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
                delay = 0.15 + rank * 0.1
                rows += (
                    f'<div class="bar-row"><span class="bar-name">{name}</span>'
                    f'<div class="bar-track"><div class="{fill_class}" '
                    f'style="--w:{pct:.2f}%;animation-delay:{delay:.2f}s"></div></div>'
                    f'<span class="bar-val">{fr(pct, 2)} %</span></div>'
                )

            st.markdown(
                '<div class="result-card">'
                '<div class="result-left">'
                '<span class="eyebrow">CATÉGORIE PRÉDITE</span>'
                f'<div class="result-class">{names[0]}</div>'
                '<span class="muted">Probabilité estimée</span>'
                f'<div class="result-prob">{fr(percents[0])} %</div>'
                f'<div class="bar-track big"><div class="bar-fill main" style="--w:{percents[0]:.1f}%"></div></div>'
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