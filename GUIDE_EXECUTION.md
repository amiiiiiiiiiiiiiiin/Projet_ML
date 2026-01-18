# Guide d'exécution du projet

Ce guide vous explique comment exécuter le projet étape par étape.

## 📋 Prérequis

- Python 3.8 ou supérieur
- Environnement virtuel Python (venv)

## 🚀 Étapes d'exécution

### 1. Activer l'environnement virtuel

**Sur Windows (PowerShell):**
```powershell
cd C:\Users\DELL\Desktop\Projet_ML
.\venv\Scripts\Activate.ps1
```

**Sur Windows (CMD):**
```cmd
cd C:\Users\DELL\Desktop\Projet_ML
venv\Scripts\activate.bat
```

**Note:** Si vous obtenez une erreur d'exécution de script sur PowerShell, exécutez d'abord:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. Vérifier l'installation

Exécutez le script de vérification:
```bash
python check_setup.py
```

Ce script vérifie:
- ✓ Tous les packages Python sont installés
- ✓ Les ressources NLTK sont disponibles
- ✓ Le modèle spaCy est installé
- ✓ Les fichiers de données existent

### 3. Installer les dépendances (si nécessaire)

Si des packages manquent:
```bash
pip install -r requirements.txt
```

### 4. Télécharger les ressources NLTK (si nécessaire)

Si les ressources NLTK manquent, elles seront téléchargées automatiquement par `check_setup.py`.
Sinon, vous pouvez les télécharger manuellement:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 5. Télécharger le modèle spaCy (si nécessaire)

```bash
python -m spacy download en_core_web_sm
```

### 6. Lancer Jupyter Notebook

```bash
jupyter notebook
```

Ou avec JupyterLab:
```bash
jupyter lab
```

### 7. Exécuter les notebooks dans l'ordre

1. **01_EDA_preprocessing.ipynb**
   - Exploration des données
   - Prétraitement du texte
   - Génère `Data/reddit_preprocessed.csv`

2. **02_ML_models.ipynb**
   - Modèles de Machine Learning
   - Nécessite le fichier prétraité du notebook 01

3. **03_DL_models.ipynb**
   - Modèles de Deep Learning
   - Nécessite le fichier prétraité du notebook 01

4. **04_Unsupervised_analysis.ipynb**
   - Analyse non supervisée (clustering, topic modeling)
   - Nécessite le fichier prétraité du notebook 01

## ⚠️ Notes importantes

- **Ordre d'exécution:** Les notebooks doivent être exécutés dans l'ordre (01 → 02/03/04)
- **Temps d'exécution:** 
  - Notebook 01: ~5-10 minutes
  - Notebook 02: ~15-30 minutes (selon les hyperparamètres)
  - Notebook 03: ~30-60 minutes (selon le nombre d'epochs et la taille des données)
  - Notebook 04: ~10-20 minutes
- **Mémoire:** Les notebooks peuvent nécessiter plusieurs Go de RAM, surtout pour BERT et le clustering

## 🔧 Dépannage

### Erreur: "Module not found"
- Vérifiez que l'environnement virtuel est activé
- Réinstallez les dépendances: `pip install -r requirements.txt`

### Erreur: "NLTK data not found"
- Exécutez `python check_setup.py` pour télécharger automatiquement
- Ou téléchargez manuellement (voir étape 4)

### Erreur: "spaCy model not found"
- Installez le modèle: `python -m spacy download en_core_web_sm`

### Erreur de mémoire
- Réduisez la taille des échantillons dans les notebooks
- Utilisez `sample_size` si disponible dans les notebooks

### Jupyter ne démarre pas
- Vérifiez l'installation: `pip install jupyter`
- Essayez: `python -m jupyter notebook`

## 📊 Résultats

Les résultats seront sauvegardés dans le dossier `outputs/`:
- Graphiques (PNG)
- Matrices de confusion
- Résultats CSV
- Visualisations interactives (HTML)

## ✅ Vérification rapide

Pour vérifier rapidement que tout fonctionne:

```bash
# 1. Activer l'environnement virtuel
.\venv\Scripts\Activate.ps1

# 2. Vérifier l'installation
python check_setup.py

# 3. Lancer Jupyter
jupyter notebook
```

Ensuite, ouvrez le notebook `01_EDA_preprocessing.ipynb` et exécutez la première cellule pour tester.


