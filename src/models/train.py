import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

# Suppression des avertissements TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# Import depuis votre loader
from ..data.loader import create_fashion_datasets, DataLoader


class FashionModelTrainer:
    """Classe pour entraîner un modèle de classification Fashion MNIST"""
    
    def __init__(self, model_type='cnn', input_shape=(28, 28, 1), num_classes=10):
        self.model_type = model_type
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
        # Créer les répertoires pour les logs et checkpoints
        self.create_directories()
        
    def create_directories(self):
        """Crée les répertoires nécessaires"""
        directories = ['models', 'logs', 'results', 'checkpoints']
        for dir_name in directories:
            os.makedirs(dir_name, exist_ok=True)
    
    def build_model(self):
        """Construit le modèle CNN"""
        if self.model_type == 'cnn':
            model = tf.keras.Sequential([
                # Première couche convolutive
                tf.keras.layers.Conv2D(32, (3, 3), activation='relu', 
                                       input_shape=self.input_shape),
                tf.keras.layers.MaxPooling2D((2, 2)),
                
                # Deuxième couche convolutive
                tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                
                # Troisième couche convolutive
                tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
                
                # Couches fully connected
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(64, activation='relu'),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(self.num_classes, activation='softmax')
            ])
        elif self.model_type == 'simple':
            # Modèle simple pour tests
            model = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=self.input_shape),
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(64, activation='relu'),
                tf.keras.layers.Dense(self.num_classes, activation='softmax')
            ])
        else:
            raise ValueError(f"Type de modèle inconnu: {self.model_type}")
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile le modèle avec optimizer et loss"""
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Modèle compilé avec succès!")
        print(f"Nombre de paramètres: {self.model.count_params():,}")
        self.model.summary()
    
    def train(self, epochs=10, batch_size=32, validation_split=0.2):
        """Entraîne le modèle"""
        print("Chargement des données...")
        
        # Créer les datasets
        loader = DataLoader()
        datasets = loader.create_datasets(
            batch_size=batch_size, 
            validation_split=validation_split
        )
        
        train_generator = datasets['train']
        val_dataset = datasets['val']
        
        print(f"\nDonnées chargées:")
        print(f"  - Train: {datasets['train_size']} images")
        print(f"  - Validation: {datasets['val_size']} images")
        print(f"  - Test: {datasets['test_size']} images")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Epochs: {epochs}")
        
        # Callbacks
        callbacks = self.create_callbacks()
        
        print("\nDébut de l'entraînement...")
        
        # Entraînement
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_dataset,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Entraînement terminé!")
        
        return self.history
    
    def create_callbacks(self):
        """Crée les callbacks TensorFlow"""
        callbacks = []
        
        # Checkpoint du meilleur modèle
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath='checkpoints/best_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # TensorBoard
        log_dir = f"logs/fit/{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        )
        callbacks.append(tensorboard_callback)
        
        # Réduction du learning rate
        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
        callbacks.append(lr_scheduler)
        
        return callbacks
    
    def evaluate(self, batch_size=32):
        """Évalue le modèle sur le jeu de test"""
        print("\nÉvaluation sur le jeu de test...")
        
        loader = DataLoader()
        datasets = loader.create_datasets(batch_size=batch_size)
        test_dataset = datasets['test']
        
        # Évaluation
        test_loss, test_accuracy = self.model.evaluate(test_dataset, verbose=0)
        
        print(f"Résultats sur le test set:")
        print(f"  - Loss: {test_loss:.4f}")
        print(f"  - Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        return test_loss, test_accuracy
    
    def save_model(self, path='models/fashion_model.keras'):
        """Sauvegarde le modèle"""
        self.model.save(path)
        print(f"Modèle sauvegardé: {path}")
    
    def plot_history(self):
        """Affiche les courbes d'entraînement"""
        if self.history is None:
            print("Aucun historique d'entraînement disponible.")
            return
        
        history = self.history.history
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Courbe de loss
        axes[0].plot(history['loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_title('Loss pendant l\'entraînement')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Courbe d'accuracy
        axes[1].plot(history['accuracy'], label='Train Accuracy')
        axes[1].plot(history['val_accuracy'], label='Val Accuracy')
        axes[1].set_title('Accuracy pendant l\'entraînement')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        # Sauvegarde du graphique
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plt.savefig(f'results/training_history_{timestamp}.png')
        plt.show()
    
    def predict_sample(self, sample_index=0):
        """Prédit sur un échantillon du test set"""
        loader = DataLoader()
        (_, _), (test_images, test_labels) = loader.load_data()
        
        if sample_index >= len(test_images):
            sample_index = 0
        
        # Prédiction
        sample = test_images[sample_index:sample_index+1]
        true_label = test_labels[sample_index]
        
        predictions = self.model.predict(sample, verbose=0)
        predicted_label = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        print(f"\nPrédiction pour l'échantillon {sample_index}:")
        print(f"  - Vérité terrain: {true_label} ({loader.class_names[true_label]})")
        print(f"  - Prédiction: {predicted_label} ({loader.class_names[predicted_label]})")
        print(f"  - Confiance: {confidence*100:.2f}%")
        
        return predicted_label, true_label, confidence


def main():
    """Fonction principale pour l'entraînement"""
    print("=" * 60)
    print("FASHION MNIST CLASSIFIER - ENTRAÎNEMENT")
    print("=" * 60)
    
    # Initialisation
    trainer = FashionModelTrainer(model_type='cnn')
    
    # Construction du modèle
    print("\n1. Construction du modèle...")
    trainer.build_model()
    trainer.compile_model(learning_rate=0.001)
    
    # Entraînement
    print("\n2. Entraînement du modèle...")
    trainer.train(epochs=15, batch_size=64)
    
    # Évaluation
    print("\n3. Évaluation du modèle...")
    trainer.evaluate(batch_size=64)
    
    # Sauvegarde
    print("\n4. Sauvegarde du modèle...")
    trainer.save_model()
    
    # Visualisation
    print("\n5. Visualisation des résultats...")
    trainer.plot_history()
    
    # Test de prédiction
    print("\n6. Test de prédiction...")
    trainer.predict_sample(sample_index=0)
    
    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("=" * 60)


if __name__ == "__main__":
    main()
