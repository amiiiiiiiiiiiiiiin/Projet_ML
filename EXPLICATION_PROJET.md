### Fichier d'explication du projet NLP (Reddit Sentiment)

Ce fichier résume **l'organisation du projet**, **le pipeline ML/DL** et **le lien avec le cahier des charges**.

---

## 1. Objectif du projet

- **Tâche** : analyse de sentiments de commentaires Reddit (classement en 3 catégories : négatif, neutre, positif).
- **Type de projet** : NLP supervisé + analyses non supervisées.
- **Technos** : Python, scikit-learn, TensorFlow/Keras, PyTorch (optionnel), Gensim, Transformers.

Le projet respecte les points demandés dans le sujet :
- Prétraitement complet du texte
- Baselines ML (Logistic Regression + autres modèles)
- Modèles Deep Learning (RNN, LSTM/GRU, Transformers)
- Gestion du déséquilibre des classes
- Analyse non supervisée (clustering + topic modeling)

---

## 2. Organisation des fichiers

- `Data/`
  - `Reddit_Data.csv` : dataset brut (colonnes `clean_comment`, `category`).
  - `reddit_preprocessed.csv` / `reddit_preprocessed.parquet` : dataset prétraité (généré par le notebook 01).

- `Notebooks/`
  - `01_EDA_preprocessing.ipynb`  
    Exploration des données, nettoyage, prétraitement, feature engineering.
  - `02_ML_models.ipynb`  
    Modèles de Machine Learning (Logistic Regression, SVM, Random Forest) avec TF‑IDF.
  - `03_DL_models.ipynb`  
    Modèles Deep Learning (RNN, LSTM, GRU) + fine‑tuning BERT.
  - `04_Unsupervised_analysis.ipynb`  
    Clustering (K‑means, DBSCAN), PCA/t‑SNE, LDA (sklearn + Gensim).

- `src/`
  - `preprocessing.py` : fonctions de nettoyage + classe `TextPreprocessor`.
  - `features.py` : extraction TF‑IDF, BoW, Word2Vec.
  - `models.py` : entraînement + tuning des modèles ML.
  - `dl_models.py` : modèles RNN/LSTM/GRU + BERT.
  - `evaluation.py` : métriques, matrices de confusion, courbes, comparaison de modèles.

- `outputs/` : figures (`.png`), résultats (`.csv`), visualisation LDA (`.html`).

- `requirements.txt` : dépendances Python.
- `README.md` : guide d’installation et d’exécution.
- `Rapport_Projet_NLP.md` : rapport à rendre (structure détaillée).

---

## 3. Pipeline complet (du brut au modèle)

### 3.1 Chargement & EDA (Notebook 01)

1. Chargement de `Data/Reddit_Data.csv`.
2. Renommage des colonnes en `text` et `label`.
3. Analyse exploratoire :
   - shape, types, aperçu des premières lignes
   - distribution des classes (comptes + pourcentages)
   - longueur des textes (mots, caractères) et différence par classe
   - nuages de mots par classe + top mots fréquents.

### 3.2 Prétraitement du texte (Notebook 01 + `src/preprocessing.py`)

- Suppression des doublons et des valeurs manquantes.
- Filtrage des textes trop courts (< 3 mots) ou trop longs (> 500 mots).
- Nettoyage du texte :
  - suppression des URLs, mentions, hashtags, emails, caractères spéciaux
  - passage en minuscules, normalisation des espaces.
- Prétraitement linguistique :
  - tokenisation
  - suppression des stopwords anglais
  - lemmatisation (via NLTK).

Colonnes créées :
- `text_cleaned` : texte nettoyé.
- `text_processed` : texte final prêt pour les modèles.

### 3.3 Feature engineering

Ajout de variables simples :
- `text_length` : nombre de mots
- `uppercase_count` : nombre de majuscules
- `punctuation_count` : nombre de ponctuations fortes
- `digit_count` : nombre de chiffres
- `has_emoji` : présence d’emojis (0/1)

Le dataset prétraité est ensuite sauvegardé dans `Data/reddit_preprocessed.*`.

---

## 4. Partie Machine Learning (Notebook 02)

1. Chargement de `reddit_preprocessed.*`.
2. Séparation train/test (stratifiée).
3. **Représentation TF‑IDF** : unigrammes + bigrammes, max 5000 features.
4. **Gestion du déséquilibre** : RandomOverSampler sur le train.
5. Modèles entraînés :
   - Logistic Regression (baseline) avec GridSearchCV.
   - SVM (LinearSVC) avec RandomizedSearchCV.
   - Random Forest avec RandomizedSearchCV.
6. Évaluation :
   - accuracy, précision, rappel, F1 (macro et weighted), AUC si proba dispo.
   - matrices de confusion.
   - comparaison graphique des modèles.

---

## 5. Partie Deep Learning (Notebook 03)

1. Tokenisation Keras (vocabulaire ~10 000 mots).
2. Padding/truncation à une longueur fixe (ex : 128 tokens).
3. Séparation train / validation / test.
4. Modèles :
   - RNN simple.
   - LSTM bidirectionnel.
   - GRU bidirectionnel.
   - BERT (`bert-base-uncased`) en fine‑tuning sur un sous‑ensemble des données.
5. Entraînement :
   - optimiseur Adam, loss `sparse_categorical_crossentropy`.
   - callbacks : EarlyStopping, ReduceLROnPlateau.
6. Évaluation :
   - mêmes métriques que pour la partie ML.
   - courbes accuracy / loss train vs val.
   - matrices de confusion.

---

## 6. Analyse non supervisée (Notebook 04)

1. TF‑IDF + PCA (100 dimensions).
2. Clustering :
   - K‑means : choix de k par méthode du coude + silhouette.
   - DBSCAN : test de plusieurs `eps` et `min_samples`.
3. Visualisation 2D :
   - t‑SNE des données projetées (clusters K‑means, DBSCAN, vraies classes).
4. Topic Modeling :
   - LDA sklearn sur Bag of Words (CountVectorizer).
   - LDA Gensim + visualisation interactive avec pyLDAvis.
5. Analyse :
   - distribution des vraies classes dans les clusters.
   - distribution des topics par classe (Négatif / Neutre / Positif).

---

## 7. Comment utiliser ce fichier pour rédiger le rapport

- S’appuyer sur les sections ci‑dessus pour remplir :
  - **Introduction & Contexte** : objectifs, description du dataset.
  - **Méthodologie** : prétraitement, features, modèles ML & DL.
  - **Résultats** : copier les métriques et figures générées dans `outputs/`.
  - **Analyse non supervisée** : commenter les clusters et topics.
  - **Limites & Pistes d’amélioration** : partir des idées listées dans `Rapport_Projet_NLP.md`.

Ce fichier est un **guide rapide** pour expliquer le projet à l’oral et structurer le rapport écrit.

PLACEHOLDER