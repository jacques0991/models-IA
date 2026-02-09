import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from typing import Tuple, Optional

class FashionCNN:
    """Modèle CNN pour la classification de vêtements"""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (28, 28, 1), 
                 num_classes: int = 10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self, dropout_rate: float = 0.3, 
                    l2_reg: float = 0.001) -> models.Model:
        """
        Construit l'architecture CNN
        """
        model = models.Sequential([
            # Couche d'entrée
            layers.Input(shape=self.input_shape),
            
            # Premier bloc convolutif
            layers.Conv2D(32, (3, 3), activation='relu', 
                         kernel_regularizer=regularizers.l2(l2_reg),
                         padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', 
                         padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate/2),
            
            # Deuxième bloc convolutif
            layers.Conv2D(64, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(l2_reg),
                         padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu',
                         padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate),
            
            # Troisième bloc convolutif
            layers.Conv2D(128, (3, 3), activation='relu',
                         kernel_regularizer=regularizers.l2(l2_reg),
                         padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu',
                         padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(dropout_rate),
            
            # Couches fully connected
            layers.Flatten(),
            layers.Dense(256, activation='relu',
                        kernel_regularizer=regularizers.l2(l2_reg)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            layers.Dense(128, activation='relu'),
            layers.Dropout(dropout_rate/2),
            
            # Couche de sortie
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate: float = 0.001) -> None:
        """Compile le modèle avec optimiseur et métriques"""
        if self.model is None:
            self.build_model()
            
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
    
    def get_summary(self) -> str:
        """Retourne le résumé du modèle"""
        if self.model is None:
            self.build_model()
        
        string_list = []
        self.model.summary(print_fn=lambda x: string_list.append(x))
        return "\n".join(string_list)
