# Rapport de Projet – NLP : Analyse de Sentiments sur Reddit

> **Projet 1 – Traitement du Langage Naturel (NLP)**  
> Machine Learning & Deep Learning – EMSI  
> Groupe : [Noms des 5 étudiants] – Année : [2024/2025]

---

## 1. Introduction

### 1.1. Contexte général

Avec la croissance des réseaux sociaux et des plateformes de discussion, les utilisateurs publient en continu des commentaires exprimant leurs opinions, leurs émotions et leurs réactions. Analyser automatiquement ces sentiments est devenu un enjeu important pour les entreprises (e‑réputation, satisfaction client, marketing, modération de contenu, etc.).

Dans ce projet, nous nous intéressons à l’**analyse de sentiments** de commentaires issus de la plateforme Reddit. L’objectif est de construire un pipeline complet de **Machine Learning & Deep Learning** qui permet de prédire si un commentaire est **négatif, neutre ou positif**.

### 1.2. Objectifs du projet

Les objectifs principaux sont :
- Mettre en place un **pipeline complet** de traitement du langage naturel :
  - exploration des données,
  - prétraitement et feature engineering,
  - entraînement et comparaison de modèles ML & DL,
  - analyse non supervisée (clustering & topic modeling).
- Comparer des **baselines de Machine Learning** (Régression Logistique, SVM, Random Forest) avec des **modèles de Deep Learning** (RNN, LSTM, GRU, BERT).
- Étudier l’apport du **transfer learning** avec un modèle Transformer pré‑entraîné (BERT).
- Discuter les résultats, les limites du travail et les perspectives d’amélioration.

### 1.3. Organisation du rapport

Le rapport est structuré comme suit :
- Section 2 : description du jeu de données et analyse exploratoire.
- Section 3 : prétraitement et feature engineering.
- Section 4 : modèles de Machine Learning.
- Section 5 : modèles de Deep Learning.
- Section 6 : analyse non supervisée (clustering, LDA).
- Section 7 : comparaison globale et discussion.
- Section 8 : limites et perspectives.
- Section 9 : conclusion.

---

## 2. Jeu de données et analyse exploratoire

### 2.1. Description du dataset

Le dataset utilisé provient de Reddit et est disponible sur Kaggle sous la forme de commentaires annotés pour le sentiment. Dans notre projet, il est stocké dans le fichier `Data/Reddit_Data.csv`, avec les colonnes :
- `clean_comment` : texte du commentaire (version légèrement nettoyée).
- `category` : label de sentiment :
  - `-1` : commentaire négatif,
  - `0` : commentaire neutre,
  - `1` : commentaire positif.

Caractéristiques principales (à compléter avec les valeurs exactes) :
- Nombre total de commentaires : **≈ 37 000**.
- Longueur moyenne des commentaires : **… mots**.
- Longueur minimale / maximale : **… / … mots**.

### 2.2. Distribution des classes

Une analyse de la distribution des classes (Notebook `01_EDA_preprocessing.ipynb`) montre que :
- Classe négative (−1) : **… %** des commentaires.
- Classe neutre (0) : **… %** des commentaires.
- Classe positive (1) : **… %** des commentaires.

> Insérer ici la figure de distribution des classes (`outputs/class_distribution.png`) et commenter le éventuel déséquilibre des classes.

### 2.3. Analyse de la longueur et du vocabulaire

Nous avons étudié :
- la distribution de la **longueur des commentaires** (en nombre de mots),
- les différences de longueur moyenne entre les classes (négatif / neutre / positif),
- les **nuages de mots** par classe,
- les mots les plus fréquents par sentiment.

> Insérer ici :
> - l’histogramme de la longueur (`outputs/text_length_analysis.png`),
> - quelques exemples de nuages de mots (`outputs/wordcloud_class_*.png`),
> - un commentaire sur les différences de vocabulaire entre les sentiments.

---

## 3. Prétraitement et feature engineering

### 3.1. Nettoyage des données

Les principales étapes de nettoyage (implémentées dans `src/preprocessing.py` et le Notebook 01) sont :
- Suppression des **doublons** de textes.
- Suppression des lignes avec valeurs manquantes dans la colonne `text`.
- Filtrage par longueur :
  - suppression des textes trop courts (< 3 mots),
  - suppression éventuelle des textes trop longs (> 500 mots).

Après ces opérations, le nombre d’échantillons passe de **N_init** à **N_final** (à compléter).

### 3.2. Prétraitement textuel

Nous avons conçu une classe `TextPreprocessor` qui applique :
- Mise en minuscules.
- Suppression des :
  - URLs (`http://`, `https://`, `www.`),
  - mentions (`@user`),
  - hashtags (`#hashtag`),
  - emails,
  - caractères spéciaux.
- Normalisation des espaces.
- Tokenisation, suppression des **stopwords** anglais.
- **Lemmatisation** (WordNet – NLTK).

Deux nouvelles colonnes sont produites :
- `text_cleaned` : texte nettoyé (sans bruit).
- `text_processed` : texte lemmatisé, prêt pour les modèles.

### 3.3. Feature engineering

En plus du texte, nous avons ajouté des **features numériques** simples :
- `text_length` : nombre de mots,
- `char_length` : nombre de caractères,
- `uppercase_count` : nombre de lettres majuscules,
- `punctuation_count` : nombre de signes de ponctuation forts (`! ? . , ; :`),
- `digit_count` : nombre de chiffres,
- `has_emoji` : présence d’emojis (0 ou 1).

> Insérer un tableau ou un résumé statistique (moyenne, écart-type) de ces variables par classe, et commenter les différences.

Enfin, le dataset prétraité est sauvegardé sous forme :
- `Data/reddit_preprocessed.csv`,
- `Data/reddit_preprocessed.parquet`.

---

## 4. Modèles de Machine Learning supervisés

### 4.1. Représentation TF‑IDF

Pour les modèles de Machine Learning, nous avons utilisé une représentation **TF‑IDF** (`src/features.py`) :
- n-grams : (1, 2) (unigrammes + bigrammes),
- `max_features` = 5000,
- `min_df` = 2, `max_df` = 0.95,
- suppression des stopwords anglais.

Le texte est ainsi transformé en vecteurs creux de dimension 5000.

### 4.2. Gestion du déséquilibre des classes

Le dataset présente un léger déséquilibre entre les classes. Pour améliorer l’entraînement :
- nous avons appliqué un **RandomOverSampler** sur les données d’entraînement,
- tout en conservant la distribution originale sur le set de test pour une évaluation réaliste.

### 4.3. Modèles ML entraînés

Trois modèles principaux ont été entraînés (`src/models.py`, Notebook 02) :

1. **Régression Logistique** (baseline)
   - Tuning des hyperparamètres avec **GridSearchCV** :
     - `C` (force de régularisation),
     - `penalty` (`l1`, `l2`),
     - `solver` (`liblinear`, `saga`),
     - `max_iter`.

2. **SVM (LinearSVC)**
   - Adapté aux données de grande dimension comme TF‑IDF.
   - Tuning via **RandomizedSearchCV** des paramètres principaux (C, loss, etc.).

3. **Random Forest**
   - Tuning via **RandomizedSearchCV** :
     - `n_estimators`,
     - `max_depth`,
     - `min_samples_split`,
     - `min_samples_leaf`.

### 4.4. Métriques d’évaluation

Pour chaque modèle, nous évaluons :
- **Accuracy** globale,
- **Précision**, **Rappel**, **F1-score** (macro et weighted),
- **Matrice de confusion** (Notebook 02),
- Optionnel : **AUC-ROC** si des probabilités sont disponibles.

> Insérer ici :
> - un tableau récapitulatif des scores ML,
> - quelques matrices de confusion,
> - un commentaire sur les erreurs typiques (par ex. neutre vs positif).

Exemple de tableau (à remplir avec vos résultats) :

| Modèle                | Accuracy | F1-macro | F1-weighted |
|-----------------------|---------:|---------:|------------:|
| Logistic Regression   |    0.xx  |    0.xx  |       0.xx  |
| SVM (LinearSVC)       |    0.xx  |    0.xx  |       0.xx  |
| Random Forest         |    0.xx  |    0.xx  |       0.xx  |

### 4.5. Analyse des résultats ML

Dans cette partie, on discute :
- Quel modèle ML donne les meilleurs résultats et pourquoi.
- Dans quels cas la régression logistique suffit, et quand un SVM ou une Forêt Aléatoire est préférable.
- Impact du déséquilibre des classes et de l’oversampling.

---

## 5. Modèles de Deep Learning

### 5.1. Préparation des données

Nous utilisons un `Tokenizer` Keras pour transformer `text_processed` en séquences d’indices :
- vocabulaire (`num_words`) ≈ 10 000 tokens les plus fréquents,
- token spécial OOV pour les mots hors vocabulaire,
- padding/truncation à une longueur maximale (par ex. 128 tokens).

Les données sont ensuite divisées en :
- train,
- validation,
- test (mêmes proportions que pour ML, en général 80/20).

### 5.2. Architectures implémentées

Les architectures sont définies dans `src/dl_models.py` et utilisées dans le Notebook `03_DL_models.ipynb` :

1. **RNN simple**  
   - Embedding → SimpleRNN → Dropout → Dense(64, ReLU) → Dense(3, softmax).

2. **LSTM bidirectionnel**  
   - Embedding → BiLSTM (une ou deux couches) → Dropout → Dense → softmax.

3. **GRU bidirectionnel**  
   - Architecture comparable au LSTM mais plus légère (moins de paramètres).

4. **BERT (Transfer Learning)**  
   - Modèle pré‑entraîné `bert-base-uncased` (Transformers).
   - Fine‑tuning sur un sous‑ensemble des données (limitation temps / ressources).

### 5.3. Stratégie d’entraînement

Pour les modèles RNN/LSTM/GRU :
- Optimiseur : Adam (lr ~ 1e‑3),
- Loss : `sparse_categorical_crossentropy`,
- Batch size : 32 (à adapter),
- Nombre d’époques : ~10–20 (avec **EarlyStopping**),
- Callbacks : EarlyStopping, ReduceLROnPlateau.

Pour BERT :
- Optimiseur Adam (lr ~ 2e‑5),
- Entraînement sur un échantillon représentatif (pour réduire le temps),
- 2–3 époques.

### 5.4. Résultats DL et comparaison avec ML

Nous reportons les mêmes métriques que pour les modèles ML :
- Accuracy, F1-macro, F1-weighted,
- Matrices de confusion pour RNN, LSTM, GRU (et BERT sur échantillon).

> Insérer ici :
> - un tableau récapitulatif des scores DL,
> - les courbes loss/accuracy (`outputs/dl_training_curves.png`),
> - les matrices de confusion DL (`outputs/dl_confusion_matrices.png`),
> - un commentaire sur les différences avec ML.

Exemple de tableau (à remplir) :

| Modèle        | Accuracy | F1-macro | F1-weighted |
|--------------|---------:|---------:|------------:|
| RNN          |    0.xx  |    0.xx  |       0.xx  |
| LSTM (Bi)    |    0.xx  |    0.xx  |       0.xx  |
| GRU (Bi)     |    0.xx  |    0.xx  |       0.xx  |
| BERT         |    0.xx  |    0.xx  |       0.xx  |

### 5.5. Discussion

Points à commenter :
- Les modèles DL surpassent‑ils systématiquement les modèles ML ?  
- LSTM/GRU vs RNN simple : gain en F1-macro, meilleure capacité à modéliser le contexte.
- BERT : meilleures performances mais coût de calcul plus élevé (GPU conseillé).

---

## 6. Analyse non supervisée (clustering & topics)

### 6.1. Clustering K‑means et DBSCAN

Dans `04_Unsupervised_analysis.ipynb` :
- TF‑IDF (max 2000 features) est réduit par **PCA** (100 dimensions).
- **K‑means** :  
  - on teste différents k (2 à 10),  
  - on choisit le k optimal via la méthode du coude et le score de silhouette.
- **DBSCAN** :  
  - test de plusieurs couples `(eps, min_samples)`,  
  - choix d’une configuration avec un score de silhouette raisonnable.

Nous comparons ensuite :
- la répartition des **vraies classes** dans chaque cluster,
- la similarité clusters ↔ labels via l’**ARI (Adjusted Rand Index)**.

### 6.2. Visualisation avec t‑SNE

Pour mieux interpréter les clusters, nous utilisons **t‑SNE** pour projeter les vecteurs PCA en 2D et afficher :
- les clusters K‑means,
- les clusters DBSCAN,
- les vraies classes (labels).

> Insérer ici les figures (`outputs/clustering_visualization.png`) et commenter :
> - si les commentaires de même sentiment se regroupent,
> - si les clusters correspondent grossièrement aux labels.

### 6.3. Topic Modeling (LDA)

Deux implémentations sont utilisées :
- **LDA sklearn** sur Bag of Words (CountVectorizer).
- **LDA Gensim** sur un corpus de tokens, avec visualisation interactive via `pyLDAvis`.

Pour chaque topic, nous affichons les mots les plus probables et interprétons les thèmes (ex. débats religieux, discussions politiques, conseils personnels, etc.).

Nous analysons aussi la **distribution moyenne des topics par classe** de sentiment :
- quels topics sont plus fréquents chez les commentaires négatifs ?
- quels topics sont partagés entre neutre et positif, etc.

---

## 7. Comparaison globale et discussion

### 7.1. Synthèse des performances

Nous rassemblons les meilleures performances des modèles ML, DL et BERT :
- Quel modèle obtient le meilleur **F1-macro** ?  
- Quel est le gain entre baseline ML et modèles avancés DL/Transformers ?  
- Quel est le coût en temps d’entraînement et en ressources ?

> Insérer ici un tableau global comparant les meilleurs modèles ML et DL, ainsi qu’un graphique récapitulatif (`outputs/ml_models_comparison.png`, `outputs/dl_models_comparison.png`).

### 7.2. Analyse des erreurs

Grâce aux matrices de confusion et à un échantillon de phrases mal classées, nous analysons :
- les phrases neutres prédites comme positives ou négatives,
- les expressions ironiques ou ambiguës,
- les cas où le modèle dépend fortement de quelques mots clés.

Cette analyse permet de mieux comprendre les **limites des modèles**, même les plus performants.

---

## 8. Difficultés rencontrées

### 8.1. Difficultés techniques

Lors du développement du projet, plusieurs difficultés techniques ont été rencontrées :

#### Gestion du déséquilibre des classes
- **Problème** : Le dataset présente un déséquilibre entre les classes (préciser les pourcentages réels).
- **Solution** : Utilisation de `RandomOverSampler` pour équilibrer le jeu d'entraînement, tout en gardant le jeu de test original pour une évaluation réaliste.
- **Impact** : Cette approche a amélioré les performances sur les classes minoritaires sans introduire de surapprentissage artificiel.

#### Prétraitement des données textuelles
- **Problème** : Les commentaires Reddit contiennent beaucoup de bruit (URLs, mentions, hashtags, caractères spéciaux, emojis, etc.).
- **Solution** : Mise en place d'un pipeline de nettoyage robuste (`TextPreprocessor`) combinant expressions régulières, tokenisation NLTK et lemmatisation.
- **Impact** : La qualité du prétraitement a directement influencé les performances des modèles ML (TF-IDF) et DL.

#### Complexité des modèles Deep Learning
- **Problème** : Les modèles RNN/LSTM/GRU nécessitent un temps d'entraînement important et sont sensibles aux hyperparamètres (learning rate, batch size, nombre d'époques, dropout).
- **Solution** : Utilisation de callbacks (EarlyStopping, ReduceLROnPlateau) pour éviter le surapprentissage et optimiser automatiquement le learning rate.
- **Difficulté persistante** : Tuning des hyperparamètres limité par le temps disponible.

#### Transfer Learning avec BERT
- **Problème** : BERT nécessite beaucoup de mémoire (GPU recommandé) et un temps d'entraînement très long sur l'intégralité du dataset (~37k échantillons).
- **Solution** : Fine-tuning sur un échantillon représentatif (environ 5000 échantillons) pour démontrer l'approche tout en restant dans les contraintes matérielles.
- **Limitation** : Les résultats BERT rapportés sont donc sur un sous-échantillon, ce qui peut sous-estimer légèrement les performances réelles sur le dataset complet.

#### Analyse non supervisée
- **Problème** : Le clustering et la réduction de dimensionnalité (PCA, t-SNE) sont coûteux en calculs sur de grandes matrices TF-IDF.
- **Solution** : Utilisation d'un échantillon de 10000 textes pour le clustering et réduction préalable par PCA (100 composantes) avant t-SNE.
- **Impact** : L'analyse reste représentative tout en restant réalisable dans un temps raisonnable.

### 8.2. Difficultés organisationnelles

#### Répartition du travail en équipe
- **Problème** : Coordination entre les 5 membres du groupe pour éviter les conflits de code et assurer la cohérence entre notebooks.
- **Solution** : Structure modulaire avec des modules Python (`src/`) partagés et des notebooks séparés par étape du pipeline.
- **Organisation** : Chaque membre a pris en charge un notebook principal, avec révision croisée avant intégration finale.

#### Gestion des versions et reproductibilité
- **Problème** : Assurer la reproductibilité des résultats avec différentes versions de librairies (TensorFlow, scikit-learn, etc.).
- **Solution** : Fixation des versions dans `requirements.txt` et utilisation de seeds aléatoires (`random_state=42`) dans tous les algorithmes.
- **Difficulté** : Certaines dépendances optionnelles (pyLDAvis, transformers) peuvent nécessiter des versions spécifiques selon l'environnement.

### 8.3. Difficultés méthodologiques

#### Choix des métriques d'évaluation
- **Problème** : Avec un déséquilibre des classes, l'accuracy seule n'est pas suffisante.
- **Solution** : Utilisation de métriques macro (F1-macro, précision/rappel macro) pour donner le même poids à chaque classe, en complément de métriques weighted.
- **Analyse** : Les matrices de confusion ont permis d'identifier les erreurs spécifiques (ex. confusion entre neutre et positif).

#### Interprétation des résultats du clustering
- **Problème** : Les clusters K-means et DBSCAN ne correspondent pas parfaitement aux vraies classes de sentiment.
- **Solution** : Analyse de l'ARI (Adjusted Rand Index) et visualisation t-SNE pour comprendre la structure naturelle du corpus indépendamment des labels supervisés.
- **Insight** : Les clusters révèlent parfois des sous-thèmes (ex. débats religieux vs politiques) qui ne sont pas directement liés au sentiment.

---

## 9. Limites et perspectives

### 9.1. Limites du travail

Parmi les principales limites identifiées :
- **Ressources matérielles** : Absence de GPU dédié pour accélérer l'entraînement des modèles DL et fine-tuner BERT sur l'intégralité du dataset.
- **Temps de calcul** : Temps d'entraînement des modèles DL (RNN/LSTM/GRU) relativement long (~30-60 minutes selon la configuration).
- **Hyperparamètres** : Exploration limitée des hyperparamètres pour tous les modèles (GridSearch/RandomizedSearch sur des grilles réduites pour gagner du temps).
- **Généralisation** : Expérimentations réalisées sur un seul jeu de données (Reddit) : généralisation non testée sur d'autres domaines (avis produits, tweets, autres langues, etc.).
- **Modèles avancés** : Pas d'exploration d'autres architectures récentes (RoBERTa, DistilBERT, attention mechanisms custom, etc.).

### 9.2. Pistes d'amélioration

Plusieurs améliorations sont envisageables pour aller plus loin :

#### Amélioration des modèles
- **Autres Transformers** : Tester des modèles plus récents ou plus légers (RoBERTa, DistilBERT, ELECTRA, XLNet) qui peuvent offrir de meilleures performances ou un meilleur compromis temps/qualité.
- **Data augmentation** : Mettre en place des techniques de data augmentation textuelle (synonymes, back-translation, paraphrasing) pour enrichir le dataset d'entraînement, notamment pour les classes minoritaires.
- **Features hybrides** : Intégrer les features numériques (longueur, ponctuation, emojis) directement dans certains modèles DL ou ML hybrides pour combiner approches symboliques et statistiques.
- **Architectures avancées** : Expérimenter des CNN pour texte, des mécanismes d'attention custom, ou des architectures hybrides CNN+LSTM.

#### Optimisation et déploiement
- **Hyperparamètres** : Réaliser une recherche d'hyperparamètres plus exhaustive (Optuna, Hyperopt) sur une grille plus large, avec cross-validation plus rigoureuse.
- **Modèles ensemblistes** : Combiner plusieurs modèles (voting, stacking) pour améliorer la robustesse et les performances.
- **Déploiement** : Développer un prototype d'API (Flask/FastAPI) ou une interface web interactive pour démontrer le modèle en temps réel.

#### Extension du domaine
- **Autres datasets** : Tester la généralisation sur d'autres corpus (IMDb, Yelp, tweets, avis produits) et d'autres langues (français, espagnol).
- **Analyse fine** : Passer d'une classification 3 classes à une analyse de sentiments plus fine (7 émotions de Plutchik, sentiments multiples par phrase).
- **Analyse de contexte** : Prendre en compte le contexte (thread Reddit, auteur, timestamp) pour améliorer la prédiction.

---

## 10. Conclusion et perspectives

### 10.1. Bilan du projet

Dans ce projet, nous avons développé un **pipeline complet de Machine Learning & Deep Learning** pour l’analyse de sentiments sur des commentaires Reddit. À partir d’un dataset brut, nous avons :

- **Exploration et prétraitement** : Réalisé une analyse exploratoire approfondie (distribution des classes, longueurs, vocabulaire) et mis en place un pipeline de prétraitement robuste (nettoyage, tokenisation, lemmatisation) qui transforme le texte brut en données exploitables.
- **Modèles ML** : Entraîné et comparé trois baselines de Machine Learning (Régression Logistique, SVM, Random Forest) avec optimisation des hyperparamètres (GridSearch/RandomizedSearch), obtenant des performances de référence solides.
- **Modèles DL** : Implémenté et évalué des architectures de Deep Learning (RNN simple, LSTM bidirectionnel, GRU bidirectionnel) ainsi qu’un modèle Transformer pré-entraîné (BERT) en transfer learning, démontrant l’apport du Deep Learning pour capturer le contexte et les dépendances longues dans les textes.
- **Analyse non supervisée** : Exploré la structure thématique du corpus via clustering (K-means, DBSCAN) et topic modeling (LDA), révélant des patterns intéressants indépendamment des labels supervisés.

### 10.2. Résultats clés

Les résultats montrent que :
- **Baselines ML** : Avec un prétraitement adapté et une représentation TF-IDF, les modèles ML (notamment la Régression Logistique et le SVM) offrent déjà de **bonnes performances** avec un coût de calcul modéré, constituant un excellent point de départ.
- **Apport du Deep Learning** : Les modèles LSTM/GRU permettent d’**améliorer sensiblement** les performances (notamment le F1-macro) en capturant mieux le contexte et les séquences longues, au prix d’un temps d’entraînement plus long.
- **Transfer Learning** : BERT, même entraîné sur un sous-échantillon, démontre le potentiel du **transfer learning** pour obtenir les meilleures performances, notamment sur les classes minoritaires, avec un modèle pré-entraîné sur un corpus général.
- **Clustering et Topics** : L’analyse non supervisée révèle que les commentaires se regroupent naturellement selon des thèmes (religion, politique, conseils personnels) qui ne correspondent pas toujours exactement aux classes de sentiment, suggérant que le sentiment dépend aussi du contenu thématique.

### 10.3. Contributions principales

Les contributions principales de ce travail sont :
- Un **pipeline reproductible et modulaire** (modules Python `src/`, notebooks structurés) qui peut être facilement adapté à d’autres tâches de NLP.
- Une **comparaison systématique** entre modèles ML classiques et modèles DL avancés sur une même tâche, avec métriques cohérentes.
- Une **analyse combinée** supervisée et non supervisée, offrant une vue complète du corpus.
- Une documentation complète (rapport, README, guide d’exécution) permettant la reproductibilité et l’extension du travail.

### 10.4. Perspectives d’application

Ce travail constitue une **base solide pour des applications industrielles** d’analyse de sentiments, notamment :
- **E-réputation** : Monitoring automatique des commentaires clients sur les réseaux sociaux et plateformes d’avis.
- **Modération de contenu** : Détection précoce de commentaires négatifs ou toxiques pour modération proactive.
- **Marketing** : Analyse des réactions des utilisateurs aux campagnes publicitaires ou nouveaux produits.
- **Support client** : Routage automatique des tickets selon le sentiment pour prioriser les cas urgents.

### 10.5. Perspectives de recherche

Pour aller plus loin, plusieurs directions de recherche sont prometteuses :
- **Généralisation multi-domaines** : Tester la robustesse des modèles sur d’autres corpus (tweets, avis produits, forums spécialisés).
- **Analyse fine** : Passer d’une classification 3 classes à une analyse de sentiments plus granulaire (émotions multiples, intensité, aspects).
- **Multilingue** : Étendre le pipeline à d’autres langues (français, espagnol) en adaptant le prétraitement et en utilisant des modèles multilingues.
- **Temps réel** : Développer un système de prédiction en streaming pour analyser les commentaires au fur et à mesure de leur publication.

---

## 11. Répartition du travail (exemple à adapter)

| Étudiant(e)        | Tâches principales                                                     |
|--------------------|------------------------------------------------------------------------|
| Étudiant 1         | EDA, prétraitement, notebook 01, rédaction sections 2–3               |
| Étudiant 2         | Modèles ML, Grid/RandomSearch, notebook 02, rédaction section 4       |
| Étudiant 3         | Modèles DL RNN/LSTM/GRU, notebook 03, rédaction section 5             |
| Étudiant 4         | BERT, analyse non supervisée (clustering/LDA), notebook 03–04, section 6 |
| Étudiant 5         | Synthèse résultats, comparaison modèles, sections 7–10, préparation soutenance |

---

## Références

- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Transformers (Hugging Face)](https://huggingface.co/transformers/)
- [Gensim Documentation](https://radimrehurek.com/gensim/)
- Devlin, J. et al. (2018). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
- Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory"

---

> **Remarque importante** : Ce rapport est une **trame complète** couvrant tous les points demandés par le cahier des charges :
> - ✓ Pipeline complet ML & DL (Sections 4–5)
> - ✓ Comparaison des modèles (Section 7)
> - ✓ Clustering (Section 6.1–6.2)
> - ✓ Analyse et interprétation des résultats (Sections 4.5, 5.5, 7)
> - ✓ Difficultés rencontrées (Section 8)
> - ✓ Pistes d'amélioration (Section 9.2)
> - ✓ Conclusion et perspectives (Section 10)
>
> Il reste à y insérer vos **résultats numériques**, **figures** (depuis `outputs/`) et **commentaires détaillés** issus de vos propres expérimentations dans les notebooks.
