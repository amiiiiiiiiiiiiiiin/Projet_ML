"""
Module de prétraitement des données textuelles
"""
import re
import string
import pandas as pd
import numpy as np
from typing import List, Optional
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import spacy

# Télécharger les ressources NLTK nécessaires
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    pass

class TextPreprocessor:
    """Classe pour le prétraitement des textes"""
    
    def __init__(self, use_spacy: bool = False, language: str = 'en'):
        """
        Initialise le préprocesseur
        
        Args:
            use_spacy: Si True, utilise spaCy pour le preprocessing
            language: Langue du texte ('en' pour anglais)
        """
        self.use_spacy = use_spacy
        self.language = language
        
        if use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("⚠️ spaCy model not found. Install with: python -m spacy download en_core_web_sm")
                self.use_spacy = False
        
        if not use_spacy:
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text: str) -> str:
        """
        Nettoie le texte : supprime URLs, mentions, hashtags, caractères spéciaux
        
        Args:
            text: Texte à nettoyer
            
        Returns:
            Texte nettoyé
        """
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        
        # Supprimer les URLs
        text = re.sub(r'http\S+|www\.\S+|https?://\S+', ' ', text)
        
        # Supprimer les mentions et hashtags
        text = re.sub(r'@\w+|#\w+', ' ', text)
        
        # Supprimer les emails
        text = re.sub(r'\S+@\S+', ' ', text)
        
        # Supprimer les caractères spéciaux mais garder les espaces
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
        # Supprimer les chiffres (optionnel)
        # text = re.sub(r'\d+', ' ', text)
        
        # Normaliser les espaces multiples
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_spacy(self, text: str) -> str:
        """
        Prétraitement avec spaCy (lemmatisation + stopwords)
        
        Args:
            text: Texte à prétraiter
            
        Returns:
            Texte prétraité
        """
        if not self.use_spacy:
            return self.preprocess_nltk(text)
        
        doc = self.nlp(text)
        tokens = [
            token.lemma_ 
            for token in doc 
            if not token.is_stop 
            and not token.is_punct 
            and len(token.text) > 1
            and token.is_alpha
        ]
        return " ".join(tokens)
    
    def preprocess_nltk(self, text: str) -> str:
        """
        Prétraitement avec NLTK (tokenisation + lemmatisation + stopwords)
        
        Args:
            text: Texte à prétraiter
            
        Returns:
            Texte prétraité
        """
        if not text:
            return ""
        
        # Tokenisation
        tokens = word_tokenize(text)
        
        # Lemmatisation et suppression des stopwords
        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token.lower() not in self.stop_words
            and token.isalpha()
            and len(token) > 1
        ]
        
        return " ".join(tokens)
    
    def preprocess(self, text: str) -> str:
        """
        Pipeline complet de prétraitement
        
        Args:
            text: Texte à prétraiter
            
        Returns:
            Texte prétraité
        """
        text = self.clean_text(text)
        
        if self.use_spacy:
            return self.preprocess_spacy(text)
        else:
            return self.preprocess_nltk(text)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Prétraitement d'une liste de textes
        
        Args:
            texts: Liste de textes à prétraiter
            
        Returns:
            Liste de textes prétraités
        """
        return [self.preprocess(text) for text in texts]


def remove_duplicates(df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
    """
    Supprime les doublons du dataframe
    
    Args:
        df: DataFrame à nettoyer
        text_column: Nom de la colonne contenant le texte
        
    Returns:
        DataFrame sans doublons
    """
    initial_size = len(df)
    df = df.drop_duplicates(subset=[text_column], keep='first')
    removed = initial_size - len(df)
    print(f"✅ Supprimé {removed} doublons ({removed/initial_size*100:.2f}%)")
    return df


def handle_missing_values(df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
    """
    Gère les valeurs manquantes
    
    Args:
        df: DataFrame à nettoyer
        text_column: Nom de la colonne contenant le texte
        
    Returns:
        DataFrame sans valeurs manquantes
    """
    initial_size = len(df)
    df = df.dropna(subset=[text_column])
    removed = initial_size - len(df)
    print(f"✅ Supprimé {removed} lignes avec valeurs manquantes ({removed/initial_size*100:.2f}%)")
    return df


def filter_by_length(df: pd.DataFrame, text_column: str = 'text', 
                     min_length: int = 3, max_length: Optional[int] = None) -> pd.DataFrame:
    """
    Filtre les textes selon leur longueur
    
    Args:
        df: DataFrame à filtrer
        text_column: Nom de la colonne contenant le texte
        min_length: Longueur minimale (nombre de mots)
        max_length: Longueur maximale (nombre de mots), None pour pas de limite
        
    Returns:
        DataFrame filtré
    """
    df = df.copy()
    df['_word_count'] = df[text_column].str.split().str.len()
    
    initial_size = len(df)
    
    if max_length:
        df = df[(df['_word_count'] >= min_length) & (df['_word_count'] <= max_length)]
    else:
        df = df[df['_word_count'] >= min_length]
    
    df = df.drop(columns=['_word_count'])
    removed = initial_size - len(df)
    print(f"✅ Supprimé {removed} textes selon la longueur ({removed/initial_size*100:.2f}%)")
    return df
