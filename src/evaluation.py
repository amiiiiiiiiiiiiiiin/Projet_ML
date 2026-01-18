"""
Module pour l'évaluation des modèles
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from typing import Dict, Any, Optional, List
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Classe pour évaluer les performances des modèles"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray,
                                y_proba: Optional[np.ndarray] = None,
                                labels: Optional[List] = None,
                                model_name: str = "Model") -> Dict[str, Any]:
        """
        Évalue un modèle de classification
        
        Args:
            y_true: Labels réels
            y_pred: Labels prédits
            y_proba: Probabilités prédites (optionnel)
            labels: Liste des labels (pour les métriques multi-classes)
            model_name: Nom du modèle
            
        Returns:
            Dictionnaire avec les métriques
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', labels=labels, zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', labels=labels, zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', labels=labels, zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0)
        }
        
        # AUC-ROC pour classification binaire ou multi-classe
        if y_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    metrics['auc_roc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    metrics['auc_roc_macro'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average='macro', labels=labels
                    )
            except:
                pass
        
        self.results[model_name] = metrics
        return metrics
    
    def print_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   labels: Optional[List] = None,
                                   target_names: Optional[List[str]] = None):
        """
        Affiche le rapport de classification détaillé
        
        Args:
            y_true: Labels réels
            y_pred: Labels prédits
            labels: Liste des labels
            target_names: Noms des classes
        """
        print("\n" + "="*60)
        print("RAPPORT DE CLASSIFICATION")
        print("="*60)
        print(classification_report(y_true, y_pred, labels=labels, target_names=target_names, zero_division=0))
        print("="*60 + "\n")
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: Optional[List] = None,
                             class_names: Optional[List[str]] = None,
                             title: str = "Matrice de Confusion",
                             figsize: tuple = (8, 6),
                             save_path: Optional[str] = None):
        """
        Trace la matrice de confusion
        
        Args:
            y_true: Labels réels
            y_pred: Labels prédits
            labels: Liste des labels
            class_names: Noms des classes
            title: Titre du graphique
            figsize: Taille de la figure
            save_path: Chemin pour sauvegarder (optionnel)
        """
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names or labels,
                   yticklabels=class_names or labels)
        plt.title(title)
        plt.ylabel('Vraie classe')
        plt.xlabel('Classe prédite')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      labels: Optional[List] = None,
                      class_names: Optional[List[str]] = None,
                      title: str = "Courbe ROC",
                      figsize: tuple = (8, 6),
                      save_path: Optional[str] = None):
        """
        Trace la courbe ROC
        
        Args:
            y_true: Labels réels
            y_proba: Probabilités prédites
            labels: Liste des labels
            class_names: Noms des classes
            title: Titre du graphique
            figsize: Taille de la figure
            save_path: Chemin pour sauvegarder (optionnel)
        """
        plt.figure(figsize=figsize)
        
        if len(np.unique(y_true)) == 2:
            # Classification binaire
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            auc = roc_auc_score(y_true, y_proba[:, 1])
            plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
        else:
            # Classification multi-classe
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=labels or sorted(np.unique(y_true)))
            
            for i, class_name in enumerate(class_names or labels):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
                plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Aléatoire')
        plt.xlabel('Taux de Faux Positifs')
        plt.ylabel('Taux de Vrais Positifs')
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def compare_models(self, results_dict: Dict[str, Dict[str, float]],
                      metric: str = 'f1_macro',
                      figsize: tuple = (10, 6),
                      save_path: Optional[str] = None):
        """
        Compare plusieurs modèles selon une métrique
        
        Args:
            results_dict: Dictionnaire {nom_modèle: {métriques}}
            metric: Métrique à comparer
            figsize: Taille de la figure
            save_path: Chemin pour sauvegarder (optionnel)
        """
        model_names = list(results_dict.keys())
        scores = [results_dict[name].get(metric, 0) for name in model_names]
        
        plt.figure(figsize=figsize)
        bars = plt.bar(model_names, scores, color='steelblue', alpha=0.7)
        plt.ylabel(metric.upper())
        plt.title(f'Comparaison des modèles - {metric.upper()}')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_results_dataframe(self) -> pd.DataFrame:
        """
        Crée un DataFrame avec tous les résultats
        
        Returns:
            DataFrame avec les résultats de tous les modèles
        """
        if not self.results:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.results).T
        return df








