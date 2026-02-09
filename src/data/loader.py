import tensorflow as tf
import numpy as np
from typing import Tuple, Dict, Optional, Union
import pickle
import os

class DataLoader:
    """Charge et prépare le dataset Fashion MNIST"""
    
    def __init__(self):
        self.class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
        
    def load_data(self) -> Tuple:
        """
        Charge Fashion MNIST depuis TensorFlow
        Returns: (train_images, train_labels), (test_images, test_labels)
        """
        (train_images, train_labels), (test_images, test_labels) = \
            tf.keras.datasets.fashion_mnist.load_data()
        
        # Normalisation
        train_images = train_images.astype('float32') / 255.0
        test_images = test_images.astype('float32') / 255.0
        
        # Ajout de la dimension canal
        train_images = np.expand_dims(train_images, axis=-1)
        test_images = np.expand_dims(test_images, axis=-1)
        
        print(f"Train images shape: {train_images.shape}")
        print(f"Test images shape: {test_images.shape}")
        print(f"Train labels shape: {train_labels.shape}")
        print(f"Test labels shape: {test_labels.shape}")
        
        return (train_images, train_labels), (test_images, test_labels)
    
    def create_datasets(self, batch_size: int = 32, 
                       validation_split: float = 0.2) -> Dict:
        """
        Crée les datasets TensorFlow avec augmentation
        """
        (train_images, train_labels), (test_images, test_labels) = self.load_data()
        
        # Séparation train/validation
        val_size = int(len(train_images) * validation_split)
        val_images = train_images[:val_size]
        val_labels = train_labels[:val_size]
        train_images = train_images[val_size:]
        train_labels = train_labels[val_size:]
        
        # Data augmentation pour le training
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True
        )
        
        train_generator = train_datagen.flow(
            train_images, train_labels,
            batch_size=batch_size,
            shuffle=True
        )
        
        # Dataset de validation
        val_dataset = tf.data.Dataset.from_tensor_slices(
            (val_images, val_labels)
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        # Dataset de test
        test_dataset = tf.data.Dataset.from_tensor_slices(
            (test_images, test_labels)
        ).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        return {
            'train': train_generator,
            'val': val_dataset,
            'test': test_dataset,
            'train_size': len(train_images),
            'val_size': len(val_images),
            'test_size': len(test_images)
        }


class FashionDataset(tf.data.Dataset):
    """Dataset wrapper pour TensorFlow qui peut être importé par train.py"""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, 
                 transform: Optional[callable] = None, 
                 is_training: bool = False):
        """
        Args:
            images: Tableau numpy d'images
            labels: Tableau numpy de labels
            transform: Fonction de transformation optionnelle
            is_training: Si True, applique l'augmentation de données
        """
        self.images = images
        self.labels = labels
        self.transform = transform
        self.is_training = is_training
        
        # Création du dataset TensorFlow
        self.dataset = self._create_tf_dataset()
        
    def _create_tf_dataset(self):
        """Crée un dataset TensorFlow"""
        dataset = tf.data.Dataset.from_tensor_slices((self.images, self.labels))
        
        if self.transform:
            dataset = dataset.map(
                lambda x, y: (self.transform(x), y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            
        if self.is_training:
            dataset = dataset.shuffle(buffer_size=1000)
            
        return dataset
    
    def __call__(self, batch_size: int = 32):
        """Retourne le dataset batché et optimisé"""
        return self.dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    def get_numpy_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne les données sous forme numpy"""
        return self.images, self.labels
    
    def __len__(self) -> int:
        return len(self.images)


class FashionDatasetPyTorch:
    """Dataset compatible PyTorch si train.py utilise PyTorch"""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, 
                 transform: Optional[callable] = None):
        """
        Args:
            images: Tableau numpy d'images (format NHWC)
            labels: Tableau numpy de labels
            transform: Transformations torchvision
        """
        self.images = images
        self.labels = labels
        self.transform = transform
        
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple:
        image = self.images[idx]
        label = self.labels[idx]
        
        # Conversion numpy -> tensor
        image = tf.convert_to_tensor(image)
        
        # Réorganisation des dimensions pour PyTorch (HWC -> CHW)
        image = tf.transpose(image, perm=[2, 0, 1])
        
        if self.transform:
            image = self.transform(image)
            
        return image.numpy(), int(label)


def create_fashion_datasets(framework: str = 'tensorflow', 
                           batch_size: int = 32,
                           validation_split: float = 0.2) -> Dict:
    """
    Fonction utilitaire pour créer les datasets selon le framework
    
    Args:
        framework: 'tensorflow' ou 'pytorch'
        batch_size: Taille des batches
        validation_split: Proportion pour la validation
    
    Returns:
        Dictionnaire avec datasets et informations
    """
    loader = DataLoader()
    (train_images, train_labels), (test_images, test_labels) = loader.load_data()
    
    # Séparation train/validation
    val_size = int(len(train_images) * validation_split)
    val_images = train_images[:val_size]
    val_labels = train_labels[:val_size]
    train_images = train_images[val_size:]
    train_labels = train_labels[val_size:]
    
    if framework.lower() == 'tensorflow':
        # Création des datasets TensorFlow
        train_dataset = FashionDataset(
            train_images, train_labels, 
            is_training=True
        )(batch_size)
        
        val_dataset = FashionDataset(val_images, val_labels)(batch_size)
        test_dataset = FashionDataset(test_images, test_labels)(batch_size)
        
    elif framework.lower() == 'pytorch':
        # Création des datasets PyTorch
        train_dataset = FashionDatasetPyTorch(train_images, train_labels)
        val_dataset = FashionDatasetPyTorch(val_images, val_labels)
        test_dataset = FashionDatasetPyTorch(test_images, test_labels)
        
    else:
        raise ValueError(f"Framework {framework} non supporté. Utilisez 'tensorflow' ou 'pytorch'")
    
    return {
        'train': train_dataset,
        'val': val_dataset,
        'test': test_dataset,
        'train_size': len(train_images),
        'val_size': len(val_images),
        'test_size': len(test_images),
        'class_names': loader.class_names
    }


def get_fashion_dataset(split: str = 'train', 
                       framework: str = 'tensorflow') -> Union[FashionDataset, FashionDatasetPyTorch]:
    """
    Récupère un dataset spécifique
    
    Args:
        split: 'train', 'val', ou 'test'
        framework: 'tensorflow' ou 'pytorch'
    
    Returns:
        Dataset correspondant
    """
    loader = DataLoader()
    (train_images, train_labels), (test_images, test_labels) = loader.load_data()
    
    # Séparation train/validation (20% par défaut)
    val_size = int(len(train_images) * 0.2)
    val_images = train_images[:val_size]
    val_labels = train_labels[:val_size]
    train_images = train_images[val_size:]
    train_labels = train_labels[val_size:]
    
    if split == 'train':
        images, labels = train_images, train_labels
        is_training = True
    elif split == 'val':
        images, labels = val_images, val_labels
        is_training = False
    elif split == 'test':
        images, labels = test_images, test_labels
        is_training = False
    else:
        raise ValueError(f"Split {split} invalide. Utilisez 'train', 'val', ou 'test'")
    
    if framework == 'tensorflow':
        return FashionDataset(images, labels, is_training=is_training)
    else:
        return FashionDatasetPyTorch(images, labels)


# Export des classes et fonctions principales
__all__ = [
    'DataLoader',
    'FashionDataset',
    'FashionDatasetPyTorch',
    'create_fashion_datasets',
    'get_fashion_dataset'
]


# Exemple d'utilisation
if __name__ == "__main__":
    # Test du DataLoader
    print("Test du DataLoader...")
    loader = DataLoader()
    data = loader.create_datasets(batch_size=32)
    print(f"Train batches: {data['train_size'] // 32}")
    print(f"Classes: {loader.class_names}")
    
    # Test de FashionDataset
    print("\nTest de FashionDataset...")
    dataset = get_fashion_dataset('train', 'tensorflow')
    print(f"Dataset size: {len(dataset)}")
    
    # Test de la fonction utilitaire
    print("\nTest de create_fashion_datasets...")
    datasets = create_fashion_datasets('tensorflow')
    print(f"Dataset créés avec succès!")
