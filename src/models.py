"""
Module pour les modèles de Machine Learning
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')


class MLModelTrainer:
    """Classe pour entraîner et optimiser les modèles ML"""
    
    def __init__(self):
        self.models = {}
        self.best_params = {}
    
    def train_logistic_regression(self, X, y, param_grid: Optional[Dict] = None, 
                                 cv: int = 5, scoring: str = 'f1_macro',
                                 use_grid_search: bool = True) -> Dict[str, Any]:
        """
        Entraîne une régression logistique avec optimisation des hyperparamètres
        
        Args:
            X: Features
            y: Labels
            param_grid: Grille de paramètres à tester
            cv: Nombre de folds pour la validation croisée
            scoring: Métrique d'évaluation
            use_grid_search: Si True, utilise GridSearchCV, sinon RandomizedSearchCV
            
        Returns:
            Dictionnaire avec le modèle et les meilleurs paramètres
        """
        if param_grid is None:
            # Grille réduite pour accélérer l'entraînement
            # Pour une recherche exhaustive, vous pouvez utiliser use_grid_search=True avec une grille plus large
            param_grid = {
                'C': [0.1, 1, 10],
                'penalty': ['l2'],  # 'l2' est généralement plus rapide et souvent aussi performant
                'solver': ['liblinear'],  # 'liblinear' est rapide pour de petits datasets
                'max_iter': [500]
            }
        
        # Pour les versions récentes de scikit-learn, multi_class='ovr' est la valeur par défaut
        # On peut l'omettre ou utiliser 'auto'
        model = LogisticRegression(random_state=42)
        
        if use_grid_search:
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring=scoring, 
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1, n_iter=20, random_state=42
            )
        
        search.fit(X, y)
        
        self.models['logistic_regression'] = search.best_estimator_
        self.best_params['logistic_regression'] = search.best_params_
        
        return {
            'model': search.best_estimator_,
            'best_params': search.best_params_,
            'best_score': search.best_score_
        }
    
    def train_svm(self, X, y, param_grid: Optional[Dict] = None,
                 cv: int = 5, scoring: str = 'f1_macro',
                 use_grid_search: bool = False) -> Dict[str, Any]:
        """
        Entraîne un SVM avec optimisation des hyperparamètres
        
        Args:
            X: Features
            y: Labels
            param_grid: Grille de paramètres
            cv: Nombre de folds
            scoring: Métrique d'évaluation
            use_grid_search: Si True, GridSearchCV, sinon RandomizedSearchCV
            
        Returns:
            Dictionnaire avec le modèle et les meilleurs paramètres
        """
        if param_grid is None:
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }
        
        # Pour les données creuses (TF-IDF), utiliser LinearSVC
        from sklearn.svm import LinearSVC
        model = LinearSVC(random_state=42, max_iter=2000)
        
        if param_grid is None:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l2'],
                'loss': ['hinge', 'squared_hinge']
            }
        
        if use_grid_search:
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1, n_iter=20, random_state=42
            )
        
        search.fit(X, y)
        
        self.models['svm'] = search.best_estimator_
        self.best_params['svm'] = search.best_params_
        
        return {
            'model': search.best_estimator_,
            'best_params': search.best_params_,
            'best_score': search.best_score_
        }
    
    def train_random_forest(self, X, y, param_grid: Optional[Dict] = None,
                           cv: int = 5, scoring: str = 'f1_macro',
                           use_grid_search: bool = False) -> Dict[str, Any]:
        """
        Entraîne une Forêt Aléatoire avec optimisation des hyperparamètres
        
        Args:
            X: Features
            y: Labels
            param_grid: Grille de paramètres
            cv: Nombre de folds
            scoring: Métrique d'évaluation
            use_grid_search: Si True, GridSearchCV, sinon RandomizedSearchCV
            
        Returns:
            Dictionnaire avec le modèle et les meilleurs paramètres
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        
        model = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        if use_grid_search:
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1, n_iter=20, random_state=42
            )
        
        search.fit(X, y)
        
        self.models['random_forest'] = search.best_estimator_
        self.best_params['random_forest'] = search.best_params_
        
        return {
            'model': search.best_estimator_,
            'best_params': search.best_params_,
            'best_score': search.best_score_
        }
    
    def train_gradient_boosting(self, X, y, param_grid: Optional[Dict] = None,
                               cv: int = 5, scoring: str = 'f1_macro',
                               use_grid_search: bool = False) -> Dict[str, Any]:
        """
        Entraîne un Gradient Boosting avec optimisation des hyperparamètres
        
        Args:
            X: Features
            y: Labels
            param_grid: Grille de paramètres
            cv: Nombre de folds
            scoring: Métrique d'évaluation
            use_grid_search: Si True, GridSearchCV, sinon RandomizedSearchCV
            
        Returns:
            Dictionnaire avec le modèle et les meilleurs paramètres
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5]
            }
        
        model = GradientBoostingClassifier(random_state=42)
        
        if use_grid_search:
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1, n_iter=20, random_state=42
            )
        
        search.fit(X, y)
        
        self.models['gradient_boosting'] = search.best_estimator_
        self.best_params['gradient_boosting'] = search.best_params_
        
        return {
            'model': search.best_estimator_,
            'best_params': search.best_params_,
            'best_score': search.best_score_
        }
    
    def train_naive_bayes(self, X, y, param_grid: Optional[Dict] = None,
                         cv: int = 5, scoring: str = 'f1_macro',
                         use_grid_search: bool = True) -> Dict[str, Any]:
        """
        Entraîne un Naive Bayes avec optimisation des hyperparamètres
        
        Args:
            X: Features
            y: Labels
            param_grid: Grille de paramètres
            cv: Nombre de folds
            scoring: Métrique d'évaluation
            use_grid_search: Si True, GridSearchCV, sinon RandomizedSearchCV
            
        Returns:
            Dictionnaire avec le modèle et les meilleurs paramètres
        """
        if param_grid is None:
            param_grid = {
                'alpha': [0.1, 0.5, 1.0, 2.0],
                'fit_prior': [True, False]
            }
        
        model = MultinomialNB()
        
        if use_grid_search:
            search = GridSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1, n_iter=10, random_state=42
            )
        
        search.fit(X, y)
        
        self.models['naive_bayes'] = search.best_estimator_
        self.best_params['naive_bayes'] = search.best_params_
        
        return {
            'model': search.best_estimator_,
            'best_params': search.best_params_,
            'best_score': search.best_score_
        }








