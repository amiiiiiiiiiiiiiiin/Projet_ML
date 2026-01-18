"""
Module pour les modèles de Deep Learning
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Embedding, LSTM, GRU, Dense, Dropout, Bidirectional,
    GlobalMaxPooling1D, Conv1D, MaxPooling1D, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from transformers import TFAutoModel, AutoTokenizer, TFAutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class DLModelTrainer:
    """Classe pour entraîner des modèles de Deep Learning"""
    
    def __init__(self, max_length: int = 128, vocab_size: int = 10000):
        """
        Initialise le trainer DL
        
        Args:
            max_length: Longueur maximale des séquences
            vocab_size: Taille du vocabulaire
        """
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.models = {}
    
    def prepare_sequences(self, texts: list, tokenizer=None, fit_tokenizer: bool = True):
        """
        Prépare les séquences pour l'entraînement
        
        Args:
            texts: Liste de textes
            tokenizer: Tokenizer Keras (créé si None)
            fit_tokenizer: Si True, ajuste le tokenizer sur les textes
            
        Returns:
            Séquences tokenisées et le tokenizer
        """
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        
        if tokenizer is None:
            tokenizer = Tokenizer(num_words=self.vocab_size, oov_token='<OOV>')
        
        if fit_tokenizer:
            tokenizer.fit_on_texts(texts)
        
        sequences = tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_length, padding='post', truncating='post')
        
        self.tokenizer = tokenizer
        return padded_sequences, tokenizer
    
    def build_rnn_model(self, vocab_size: int, embedding_dim: int = 128, 
                       rnn_units: int = 64, num_classes: int = 3) -> Model:
        """
        Construit un modèle RNN simple
        
        Args:
            vocab_size: Taille du vocabulaire
            embedding_dim: Dimension des embeddings
            rnn_units: Nombre d'unités RNN
            num_classes: Nombre de classes
            
        Returns:
            Modèle RNN compilé
        """
        model = Sequential([
            Embedding(vocab_size, embedding_dim, input_length=self.max_length),
            keras.layers.SimpleRNN(rnn_units, return_sequences=False),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_lstm_model(self, vocab_size: int, embedding_dim: int = 128,
                        lstm_units: int = 128, num_classes: int = 3,
                        bidirectional: bool = True) -> Model:
        """
        Construit un modèle LSTM
        
        Args:
            vocab_size: Taille du vocabulaire
            embedding_dim: Dimension des embeddings
            lstm_units: Nombre d'unités LSTM
            num_classes: Nombre de classes
            bidirectional: Si True, utilise Bidirectional LSTM
            
        Returns:
            Modèle LSTM compilé
        """
        model = Sequential()
        model.add(Embedding(vocab_size, embedding_dim, input_length=self.max_length))
        
        if bidirectional:
            model.add(Bidirectional(LSTM(lstm_units, return_sequences=True)))
            model.add(Bidirectional(LSTM(lstm_units // 2)))
        else:
            model.add(LSTM(lstm_units, return_sequences=True))
            model.add(LSTM(lstm_units // 2))
        
        model.add(Dropout(0.5))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(num_classes, activation='softmax'))
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_gru_model(self, vocab_size: int, embedding_dim: int = 128,
                       gru_units: int = 128, num_classes: int = 3,
                       bidirectional: bool = True) -> Model:
        """
        Construit un modèle GRU
        
        Args:
            vocab_size: Taille du vocabulaire
            embedding_dim: Dimension des embeddings
            gru_units: Nombre d'unités GRU
            num_classes: Nombre de classes
            bidirectional: Si True, utilise Bidirectional GRU
            
        Returns:
            Modèle GRU compilé
        """
        model = Sequential()
        model.add(Embedding(vocab_size, embedding_dim, input_length=self.max_length))
        
        if bidirectional:
            model.add(Bidirectional(GRU(gru_units, return_sequences=True)))
            model.add(Bidirectional(GRU(gru_units // 2)))
        else:
            model.add(GRU(gru_units, return_sequences=True))
            model.add(GRU(gru_units // 2))
        
        model.add(Dropout(0.5))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(num_classes, activation='softmax'))
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, model: Model, X_train, y_train, X_val, y_val,
                   epochs: int = 20, batch_size: int = 32,
                   callbacks: list = None) -> dict:
        """
        Entraîne un modèle
        
        Args:
            model: Modèle à entraîner
            X_train: Données d'entraînement
            y_train: Labels d'entraînement
            X_val: Données de validation
            y_val: Labels de validation
            epochs: Nombre d'époques
            batch_size: Taille des batchs
            callbacks: Liste de callbacks
            
        Returns:
            Historique d'entraînement
        """
        if callbacks is None:
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7)
            ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history.history
    
    def load_bert_model(self, model_name: str = 'bert-base-uncased', 
                       num_labels: int = 3, max_length: int = 128):
        """
        Charge un modèle BERT pré-entraîné
        
        Args:
            model_name: Nom du modèle BERT
            num_labels: Nombre de classes
            max_length: Longueur maximale des séquences
            
        Returns:
            Modèle et tokenizer BERT
        """
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = TFAutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels
            )
            
            self.max_length = max_length
            return model, tokenizer
        except Exception as e:
            print(f"Erreur lors du chargement de BERT: {e}")
            print("Assurez-vous d'avoir installé transformers et téléchargé le modèle")
            return None, None
    
    def prepare_bert_inputs(self, texts: list, tokenizer, max_length: int = None):
        """
        Prépare les inputs pour BERT
        
        Args:
            texts: Liste de textes
            tokenizer: Tokenizer BERT
            max_length: Longueur maximale
            
        Returns:
            Inputs tokenisés pour BERT
        """
        if max_length is None:
            max_length = self.max_length
        
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='tf'
        )
        
        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask']
        }
    
    def fine_tune_bert(self, model, tokenizer, X_train, y_train, X_val, y_val,
                       epochs: int = 3, batch_size: int = 16, learning_rate: float = 2e-5):
        """
        Fine-tune un modèle BERT
        
        Args:
            model: Modèle BERT
            tokenizer: Tokenizer BERT
            X_train: Textes d'entraînement
            y_train: Labels d'entraînement
            X_val: Textes de validation
            y_val: Labels de validation
            epochs: Nombre d'époques
            batch_size: Taille des batchs
            learning_rate: Taux d'apprentissage
            
        Returns:
            Historique d'entraînement
        """
        # Préparer les inputs
        train_inputs = self.prepare_bert_inputs(X_train, tokenizer)
        val_inputs = self.prepare_bert_inputs(X_val, tokenizer)
        
        # Compiler le modèle
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-7)
        ]
        
        # Entraînement
        history = model.fit(
            train_inputs, y_train,
            validation_data=(val_inputs, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history.history








