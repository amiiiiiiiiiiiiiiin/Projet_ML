"""
Module pour l'extraction de features textuelles
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec, FastText
from gensim.models.keyedvectors import KeyedVectors
import pickle
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """Classe pour extraire différentes représentations vectorielles des textes"""
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.bow_vectorizer = None
        self.word2vec_model = None
        self.fasttext_model = None
    
    def extract_tfidf(self, texts: List[str], max_features: int = 5000, 
                     ngram_range: Tuple[int, int] = (1, 2)) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Extrait les features TF-IDF
        
        Args:
            texts: Liste de textes
            max_features: Nombre maximum de features
            ngram_range: Plage de n-grams (min, max)
            
        Returns:
            Matrice de features TF-IDF et le vectorizer
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            lowercase=True,
            stop_words='english'
        )
        X = self.tfidf_vectorizer.fit_transform(texts)
        return X, self.tfidf_vectorizer
    
    def extract_bow(self, texts: List[str], max_features: int = 5000,
                    ngram_range: Tuple[int, int] = (1, 1)) -> Tuple[np.ndarray, CountVectorizer]:
        """
        Extrait les features Bag of Words
        
        Args:
            texts: Liste de textes
            max_features: Nombre maximum de features
            ngram_range: Plage de n-grams
            
        Returns:
            Matrice de features BoW et le vectorizer
        """
        self.bow_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            lowercase=True,
            stop_words='english'
        )
        X = self.bow_vectorizer.fit_transform(texts)
        return X, self.bow_vectorizer
    
    def train_word2vec(self, texts: List[str], vector_size: int = 100, 
                      window: int = 5, min_count: int = 2) -> Word2Vec:
        """
        Entraîne un modèle Word2Vec
        
        Args:
            texts: Liste de textes (doivent être tokenisés)
            vector_size: Dimension des vecteurs
            window: Taille de la fenêtre
            min_count: Fréquence minimale des mots
            
        Returns:
            Modèle Word2Vec entraîné
        """
        # Tokeniser les textes si nécessaire
        tokenized_texts = [text.split() if isinstance(text, str) else text for text in texts]
        
        self.word2vec_model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=4,
            sg=1  # Skip-gram
        )
        return self.word2vec_model
    
    def extract_word2vec_features(self, texts: List[str], 
                                  model: Optional[Word2Vec] = None) -> np.ndarray:
        """
        Extrait les features Word2Vec (moyenne des vecteurs de mots)
        
        Args:
            texts: Liste de textes
            model: Modèle Word2Vec (utilise self.word2vec_model si None)
            
        Returns:
            Matrice de features Word2Vec
        """
        if model is None:
            model = self.word2vec_model
        
        if model is None:
            raise ValueError("Word2Vec model not trained. Call train_word2vec first.")
        
        tokenized_texts = [text.split() if isinstance(text, str) else text for text in texts]
        vector_size = model.wv.vector_size
        features = []
        
        for tokens in tokenized_texts:
            word_vectors = [model.wv[word] for word in tokens if word in model.wv]
            if word_vectors:
                features.append(np.mean(word_vectors, axis=0))
            else:
                features.append(np.zeros(vector_size))
        
        return np.array(features)
    
    def load_pretrained_word2vec(self, path: str) -> KeyedVectors:
        """
        Charge un modèle Word2Vec pré-entraîné (ex: GloVe)
        
        Args:
            path: Chemin vers le fichier du modèle
            
        Returns:
            Modèle chargé
        """
        try:
            # Pour les modèles GloVe au format txt
            if path.endswith('.txt'):
                from gensim.scripts.glove2word2vec import glove2word2vec
                import tempfile
                import os
                
                tmp_file = tempfile.NamedTemporaryFile(delete=False)
                glove2word2vec(path, tmp_file.name)
                model = KeyedVectors.load_word2vec_format(tmp_file.name)
                os.unlink(tmp_file.name)
            else:
                model = KeyedVectors.load_word2vec_format(path, binary=True)
            
            return model
        except Exception as e:
            print(f"Erreur lors du chargement du modèle: {e}")
            return None
    
    def extract_pretrained_word2vec_features(self, texts: List[str], 
                                            model: KeyedVectors) -> np.ndarray:
        """
        Extrait les features avec un modèle Word2Vec pré-entraîné
        
        Args:
            texts: Liste de textes
            model: Modèle Word2Vec pré-entraîné
            
        Returns:
            Matrice de features
        """
        tokenized_texts = [text.split() if isinstance(text, str) else text for text in texts]
        vector_size = model.vector_size
        features = []
        
        for tokens in tokenized_texts:
            word_vectors = [model[word] for word in tokens if word in model]
            if word_vectors:
                features.append(np.mean(word_vectors, axis=0))
            else:
                features.append(np.zeros(vector_size))
        
        return np.array(features)
    
    def save_vectorizer(self, vectorizer, path: str):
        """Sauvegarde un vectorizer"""
        with open(path, 'wb') as f:
            pickle.dump(vectorizer, f)
    
    def load_vectorizer(self, path: str):
        """Charge un vectorizer"""
        with open(path, 'rb') as f:
            return pickle.load(f)
