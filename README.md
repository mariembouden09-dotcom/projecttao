# Classif'Actu

Classification automatique d'articles d'actualité avec le Machine Learning.
🔗 **Application en ligne :** https://projecttao-wigre7cmkryna3eufzjswj.streamlit.app

Classif'Actu analyse le texte d'un article (en anglais) et prédit sa catégorie parmi les 20 catégories du dataset **20 Newsgroups**, grâce à une représentation **TF-IDF** et un modèle **Logistic Regression**.

## Dataset

- **20 Newsgroups** (fourni par Scikit-learn), chargé sans en-têtes, pieds de page ni citations.
- 20 catégories (par exemple `comp.graphics`, `rec.sport.hockey`, `sci.med`, `talk.politics.guns`).

| Étape | Nombre de documents |
|---|---:|
| Dataset initial | 18 846 |
| Après suppression des textes vides | 18 331 |
| Après suppression des doublons | 18 271 |

Séparation Training / Testing : 80 % / 20 % (`random_state=42`, `stratify=y`), soit 14 616 documents pour l'entraînement et 3 655 pour le test.

## Méthode

1. Nettoyage : suppression des textes vides puis des doublons (`src/preprocessing.py`).
2. Séparation Training / Testing.
3. Vectorisation **TF-IDF** (`max_features=10000`, `stop_words='english'`).
4. Entraînement et comparaison de trois modèles : Naive Bayes, Logistic Regression, Linear SVM (`src/compare_models.py`).
5. Sauvegarde du modèle retenu et du vectorizer avec Joblib (dossier `models/`).
6. Application Streamlit (`app.py`) qui charge le modèle et le vectorizer pour classifier un nouvel article.

## Résultats

Résultats obtenus en exécutant `src/compare_models.py` sur le jeu de test (3 655 documents). Precision, Recall et F1-score sont des moyennes pondérées (`average='weighted'`).

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 73.63 % | 74.95 % | 73.63 % | 72.59 % |
| Logistic Regression | 74.20 % | 74.23 % | 74.20 % | 73.93 % |
| Linear SVM | 74.12 % | 74.05 % | 74.12 % | 73.99 % |

Logistic Regression a la meilleure Accuracy et a été retenue pour l'application. Les écarts entre Logistic Regression et Linear SVM sont très faibles.

Le script `src/verify_saved_model.py` recharge le modèle et le vectorizer sauvegardés dans `models/` et les évalue sur le même jeu de test : il retrouve une Accuracy de 74.2 % et un F1-score de 73.93 %.

## Structure du projet

```text
projecttao/
├── app.py                  # Application Streamlit
├── requirements.txt        # Dépendances
├── assets/                 # Logo et icône de l'application
├── models/                 # Modèle, vectorizer et noms des classes (.pkl)
├── notebooks/              # Notebooks (travail original d'exploration et de comparaison)
└── src/
    ├── preprocessing.py        # Nettoyage des textes
    ├── compare_models.py       # Comparaison des 3 modèles
    ├── training.py             # Chargement des modèles sauvegardés
    └── verify_saved_model.py   # Vérification des modèles sauvegardés
```

## Installation

Python 3.13 a été utilisé pour développer le projet.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Utilisation

Lancer la comparaison des modèles :

```powershell
python src/compare_models.py
```

Vérifier les modèles sauvegardés :

```powershell
python src/verify_saved_model.py
```

Lancer l'application :

```powershell
python -m streamlit run app.py
```

Puis ouvrir `http://localhost:8501` dans le navigateur, coller le texte d'un article et cliquer sur « Classifier l'article ». L'application affiche la catégorie prédite, sa probabilité estimée et les 5 catégories les plus probables. L'interface propose un mode clair et un mode sombre (interrupteur « Mode sombre » en haut à droite) ainsi que de légères animations.

## Limites

- Le modèle est entraîné sur des textes **en anglais** : les articles dans une autre langue ne donnent pas de prédiction fiable.
- Les catégories sont celles des 20 groupes de discussion du dataset (par exemple `comp.sys.ibm.pc.hardware`), et non des rubriques générales comme « Sport » ou « Politique ».
- L'Accuracy globale est d'environ 74 % : certaines prédictions sont erronées, surtout entre catégories proches (par exemple les catégories `comp.*` ou `talk.politics.*`).
- La probabilité affichée est une estimation du modèle, pas une garantie que la prédiction est correcte.

## Technologies

Python, Scikit-learn, Pandas, NumPy, Joblib, Streamlit.