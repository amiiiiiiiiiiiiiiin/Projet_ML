# Projet NLP - Analyse de Sentiments Reddit

Projet complet de Machine Learning et Deep Learning pour l'analyse de sentiments sur des commentaires Reddit.

## 📋 Description

Ce projet implémente un pipeline complet de traitement du langage naturel (NLP) pour la classification de sentiments, incluant :
- Exploration et prétraitement des données
- Modèles de Machine Learning classiques (Régression Logistique, SVM, Forêt Aléatoire)
- Modèles de Deep Learning (RNN, LSTM, GRU, BERT)
- Analyse non supervisée (Clustering K-means, DBSCAN, Topic Modeling LDA)

## 🗂️ Structure du Projet

```
Projet_ML/
├── Data/
│   ├── Reddit_Data.csv              # Dataset original
│   └── reddit_preprocessed.csv       # Dataset prétraité
├── Notebooks/
│   ├── 01_EDA_preprocessing.ipynb    # Exploration et prétraitement
│   ├── 02_ML_models.ipynb            # Modèles Machine Learning
│   ├── 03_DL_models.ipynb           # Modèles Deep Learning
│   └── 04_Unsupervised_analysis.ipynb  # Analyse non supervisée
├── src/
│   ├── preprocessing.py              # Fonctions de prétraitement
│   ├── features.py                   # Extraction de features
│   ├── models.py                     # Modèles ML
│   ├── dl_models.py                  # Modèles DL
│   └── evaluation.py                 # Évaluation des modèles
├── outputs/                          # Résultats et visualisations
├── requirements.txt                  # Dépendances Python
└── README.md                         # Ce fichier
```

## 🚀 Installation

### 1. Cloner le projet

```bash
git clone <repository_url>
cd Projet_ML
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les ressources NLTK

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 5. Télécharger le modèle spaCy (optionnel)

```bash
python -m spacy download en_core_web_sm
```

## 📊 Utilisation

### Exécution des notebooks

Les notebooks doivent être exécutés dans l'ordre suivant :

1. **01_EDA_preprocessing.ipynb**
   - Exploration des données
   - Nettoyage et prétraitement
   - Feature engineering
   - Génère `Data/reddit_preprocessed.csv`

2. **02_ML_models.ipynb**
   - Extraction de features TF-IDF
   - Entraînement des modèles ML (Régression Logistique, SVM, Forêt Aléatoire)
   - Optimisation des hyperparamètres avec GridSearch/RandomizedSearch
   - Évaluation et comparaison des modèles

3. **03_DL_models.ipynb**
   - Préparation des séquences pour RNN/LSTM/GRU
   - Entraînement des modèles RNN, LSTM, GRU
   - Fine-tuning BERT
   - Comparaison des performances

4. **04_Unsupervised_analysis.ipynb**
   - Clustering K-means et DBSCAN
   - Visualisation avec t-SNE
   - Topic Modeling avec LDA
   - Analyse des clusters et topics

### Exécution depuis la ligne de commande

```bash
# Démarrer Jupyter
jupyter notebook

# Ou utiliser JupyterLab
jupyter lab
```

## 📈 Résultats

Les résultats sont sauvegardés dans le dossier `outputs/` :
- Graphiques de visualisation (PNG)
- Matrices de confusion
- Courbes d'apprentissage
- Résultats CSV des métriques
- Visualisations interactives (HTML pour LDA)

## 🔧 Configuration

### Paramètres principaux

Les paramètres peuvent être ajustés dans chaque notebook :

- **Prétraitement** : `max_length`, `vocab_size`, `min_df`, `max_df`
- **ML** : `max_features` TF-IDF, paramètres de GridSearch
- **DL** : `embedding_dim`, `rnn_units`, `lstm_units`, `epochs`, `batch_size`
- **Clustering** : nombre de clusters, `eps`, `min_samples` pour DBSCAN
- **LDA** : nombre de topics

## 📝 Métriques d'évaluation

Les modèles sont évalués avec :
- **Accuracy** : Précision globale
- **Precision** : Précision par classe (macro et weighted)
- **Recall** : Rappel par classe (macro et weighted)
- **F1-score** : Score F1 par classe (macro et weighted)
- **AUC-ROC** : Aire sous la courbe ROC
- **Matrice de confusion** : Visualisation des erreurs

## 🎯 Fonctionnalités

### Prétraitement
- Nettoyage du texte (URLs, mentions, hashtags)
- Tokenisation et lemmatisation
- Suppression des stopwords
- Gestion des valeurs manquantes et doublons
- Feature engineering (longueur, ponctuation, etc.)

### Machine Learning
- TF-IDF vectorization
- Bag of Words
- Word2Vec (optionnel)
- Optimisation des hyperparamètres
- Gestion du déséquilibre des classes (SMOTE, RandomOverSampler)

### Deep Learning
- RNN simple
- LSTM bidirectionnel
- GRU bidirectionnel
- BERT fine-tuning (bert-base-uncased)
- Callbacks (EarlyStopping, ReduceLROnPlateau)

### Analyse non supervisée
- Clustering K-means avec optimisation du nombre de clusters
- Clustering DBSCAN
- Réduction de dimensionnalité (PCA, t-SNE)
- Topic Modeling LDA (sklearn et Gensim)
- Visualisation interactive avec pyLDAvis

## 🐛 Dépannage

### Problèmes courants

1. **Erreur NLTK** : Télécharger les ressources manquantes
2. **Erreur spaCy** : Installer le modèle `en_core_web_sm`
3. **Mémoire insuffisante** : Réduire la taille des échantillons dans les notebooks
4. **BERT ne se charge pas** : Vérifier l'installation de `transformers` et la connexion internet pour le téléchargement

## 📚 Références

- [scikit-learn Documentation](https://scikit-learn.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Transformers (Hugging Face)](https://huggingface.co/transformers/)
- [Gensim Documentation](https://radimrehurek.com/gensim/)

## 👥 Auteurs

Équipe de 5 étudiants - Projet Machine Learning & Deep Learning

## 📄 Licence

Ce projet est réalisé dans le cadre académique.

## 🔄 Mises à jour

- Version 1.0 : Pipeline complet ML/DL avec analyse non supervisée








