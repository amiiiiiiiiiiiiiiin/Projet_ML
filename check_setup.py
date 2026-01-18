"""
Script de vérification de l'installation du projet
Vérifie que toutes les dépendances sont installées et que les ressources NLTK sont disponibles
"""
import sys
import importlib
import os

# Configuration de l'encodage pour Windows
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

def check_package(package_name, import_name=None):
    """Vérifie si un package est installé"""
    if import_name is None:
        import_name = package_name
    try:
        importlib.import_module(import_name)
        print(f"[OK] {package_name} est installe")
        return True
    except ImportError:
        print(f"[ERREUR] {package_name} n'est pas installe")
        return False

def check_nltk_resources():
    """Vérifie et télécharge les ressources NLTK nécessaires"""
    try:
        import nltk
        resources = {
            'punkt': 'tokenizers/punkt',
            'stopwords': 'corpora/stopwords',
            'wordnet': 'corpora/wordnet',
            'omw-1.4': 'corpora/omw-1.4'
        }
        missing = []
        
        for resource_name, resource_path in resources.items():
            try:
                nltk.data.find(resource_path)
                print(f"[OK] NLTK resource '{resource_name}' est disponible")
            except LookupError:
                print(f"[ERREUR] NLTK resource '{resource_name}' manquante")
                missing.append(resource_name)
        
        if missing:
            print("\nTelechargement des ressources NLTK manquantes...")
            for resource in missing:
                try:
                    nltk.download(resource, quiet=True)
                    print(f"[OK] '{resource}' telecharge avec succes")
                except Exception as e:
                    print(f"[ERREUR] Erreur lors du telechargement de '{resource}': {e}")
                    return False
        return True
    except ImportError:
        print("[ERREUR] NLTK n'est pas installe")
        return False

def check_spacy_model():
    """Vérifie si le modèle spaCy est installé"""
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
            print("[OK] Modele spaCy 'en_core_web_sm' est installe")
            return True
        except OSError:
            print("[ERREUR] Modele spaCy 'en_core_web_sm' n'est pas installe")
            print("  Installez-le avec: python -m spacy download en_core_web_sm")
            return False
    except ImportError:
        print("[ERREUR] spaCy n'est pas installe")
        return False

def check_data_files():
    """Vérifie si les fichiers de données existent"""
    import os
    data_dir = "Data"
    required_files = ["Reddit_Data.csv"]
    
    all_exist = True
    for file in required_files:
        path = os.path.join(data_dir, file)
        if os.path.exists(path):
            print(f"[OK] {file} trouve")
        else:
            print(f"[ERREUR] {file} manquant")
            all_exist = False
    
    return all_exist

def main():
    print("=" * 60)
    print("VÉRIFICATION DE L'INSTALLATION DU PROJET")
    print("=" * 60)
    print()
    
    # Vérification des packages
    print("1. Vérification des packages Python...")
    packages = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("nltk", "nltk"),
        ("spacy", "spacy"),
        ("wordcloud", "wordcloud"),
        ("gensim", "gensim"),
        ("scikit-learn", "sklearn"),
        ("imbalanced-learn", "imblearn"),
        ("tensorflow", "tensorflow"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("pyldavis", "pyLDAvis"),
        ("jupyter", "jupyter"),
        ("tqdm", "tqdm"),
    ]
    
    all_installed = True
    for package_name, import_name in packages:
        if not check_package(package_name, import_name):
            all_installed = False
    
    print()
    
    # Vérification des ressources NLTK
    print("2. Vérification des ressources NLTK...")
    nltk_ok = check_nltk_resources()
    print()
    
    # Vérification du modèle spaCy
    print("3. Vérification du modèle spaCy...")
    spacy_ok = check_spacy_model()
    print()
    
    # Vérification des fichiers de données
    print("4. Vérification des fichiers de données...")
    data_ok = check_data_files()
    print()
    
    # Résumé
    print("=" * 60)
    if all_installed and nltk_ok and spacy_ok and data_ok:
        print("[OK] TOUT EST PRET ! Vous pouvez executer les notebooks.")
        print("\nPour demarrer Jupyter:")
        print("  jupyter notebook")
        print("\nOu pour JupyterLab:")
        print("  jupyter lab")
        return 0
    else:
        print("[ERREUR] CERTAINS ELEMENTS MANQUENT")
        print("\nPour installer les dependances manquantes:")
        print("  1. Activez l'environnement virtuel:")
        print("     venv\\Scripts\\activate")
        print("  2. Installez les dependances:")
        print("     pip install -r requirements.txt")
        print("  3. Telechargez le modele spaCy:")
        print("     python -m spacy download en_core_web_sm")
        return 1

if __name__ == "__main__":
    sys.exit(main())

