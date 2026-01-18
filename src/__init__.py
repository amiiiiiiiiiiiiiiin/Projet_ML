"""
Package pour le projet NLP - Analyse de Sentiments
"""

from .preprocessing import TextPreprocessor, remove_duplicates, handle_missing_values, filter_by_length
from .features import FeatureExtractor
from .models import MLModelTrainer
from .dl_models import DLModelTrainer
from .evaluation import ModelEvaluator

__all__ = [
    'TextPreprocessor',
    'remove_duplicates',
    'handle_missing_values',
    'filter_by_length',
    'FeatureExtractor',
    'MLModelTrainer',
    'DLModelTrainer',
    'ModelEvaluator'
]








