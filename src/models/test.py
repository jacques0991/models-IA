import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ============================================================================
# CORRECTION DES IMPORTATIONS - CHOISISSEZ UNE DES OPTIONS SUIVANTES
# ============================================================================

# Option A : Si votre structure est fashion-classifier/src/data/loader.py
# -------------------------------------------------------------
# Ajoutez le chemin du projet à sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))  # Remonte à fashion-classifier

if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.data.loader import DataLoader
except ImportError:
    # Option B : Si vous avez installé le package avec pip install -e .
    try:
        from data.loader import DataLoader
    except ImportError:
        # Option C : Importation directe avec chemin relatif
        import importlib.util
        loader_path = os.path.join(project_root, 'src', 'data', 'loader.py')
        spec = importlib.util.spec_from_file_location("loader", loader_path)
        loader_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader_module)
        DataLoader = loader_module.DataLoader

# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def test_model():
    """Teste le modèle entraîné et affiche les résultats"""
    print("Test du modèle entraîné...")
    
    try:
        # Charger le meilleur modèle avec vérification
        model_path = 'checkpoints/best_model.keras'
        
        # Vérifier si le fichier existe
        if not os.path.exists(model_path):
            # Chercher dans le répertoire parent si nécessaire
            model_path = os.path.join(project_root, 'checkpoints', 'best_model.keras')
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Modèle non trouvé. Cherché à: {model_path}")
        
        print(f"Chargement du modèle depuis: {model_path}")
        model = tf.keras.models.load_model(model_path)
        
        # Afficher un résumé du modèle
        print("\n" + "="*50)
        print("Résumé du modèle:")
        print("="*50)
        model.summary()
        
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")
        print("\nConseils:")
        print("1. Assurez-vous d'avoir entraîné le modèle d'abord")
        print("2. Vérifiez que le fichier existe: checkpoints/best_model.keras")
        print("3. Exécutez depuis le répertoire racine: python -m src.models.test")
        return None
    
    try:
        # Charger les données
        print("\n" + "="*50)
        print("Chargement des données...")
        print("="*50)
        
        loader = DataLoader()
        (_, _), (test_images, test_labels) = loader.load_data()
        
        # Normaliser si ce n'est pas déjà fait
        if test_images.max() > 1.0:
            test_images = test_images / 255.0
        
        print(f"Test set shape: {test_images.shape}")
        print(f"Nombre d'images de test: {len(test_images)}")
        
        # Évaluation
        print("\n" + "="*50)
        print("Évaluation du modèle...")
        print("="*50)
        
        test_loss, test_accuracy = model.evaluate(
            test_images, test_labels, 
            verbose=1,  # Changé à 1 pour voir la progression
            batch_size=64
        )
        
        print(f"\n{'='*50}")
        print(f"RÉSULTATS FINAUX SUR LE TEST SET")
        print(f"{'='*50}")
        print(f"✓ Accuracy: {test_accuracy*100:.2f}%")
        print(f"✓ Loss: {test_loss:.4f}")
        print(f"{'='*50}")
        
        # Faire quelques prédictions
        print("\n" + "="*50)
        print("EXEMPLES DE PRÉDICTIONS")
        print("="*50)
        
        for i in range(min(5, len(test_images))):
            sample = test_images[i:i+1]
            true_label = test_labels[i]
            prediction = model.predict(sample, verbose=0)
            predicted_label = np.argmax(prediction[0])
            confidence = np.max(prediction[0]) * 100
            
            # Vérification du format des class_names
            if hasattr(loader, 'class_names'):
                true_name = loader.class_names[true_label]
                pred_name = loader.class_names[predicted_label]
            else:
                # Pour Fashion MNIST par défaut
                class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                              'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
                true_name = class_names[true_label]
                pred_name = class_names[predicted_label]
            
            # Icône pour indiquer si la prédiction est correcte
            status = "✓" if predicted_label == true_label else "✗"
            
            print(f"Image {i}: {status}")
            print(f"  Vrai: {true_name}")
            print(f"  Prédit: {pred_name}")
            print(f"  Confiance: {confidence:.1f}%")
            print()
        
        # Affichage d'images avec prédictions
        visualize_predictions(model, test_images, test_labels, loader)
        
        return test_accuracy
        
    except Exception as e:
        print(f"Erreur lors du test: {e}")
        import traceback
        traceback.print_exc()
        return None

def visualize_predictions(model, test_images, test_labels, loader, num_images=10):
    """Visualise les prédictions du modèle"""
    print("\n" + "="*50)
    print("VISUALISATION DES PRÉDICTIONS")
    print("="*50)
    
    # Sélectionner des images aléatoires
    indices = np.random.choice(len(test_images), min(num_images, len(test_images)), replace=False)
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    for idx, ax in enumerate(axes):
        if idx < len(indices):
            i = indices[idx]
            sample = test_images[i:i+1]
            true_label = test_labels[i]
            prediction = model.predict(sample, verbose=0)
            predicted_label = np.argmax(prediction[0])
            confidence = np.max(prediction[0]) * 100
            
            # Récupérer les noms des classes
            if hasattr(loader, 'class_names'):
                class_names = loader.class_names
            else:
                class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                              'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
            
            # Afficher l'image
            ax.imshow(sample[0].squeeze(), cmap='gray')
            ax.axis('off')
            
            # Colorer en vert si correct, rouge sinon
            color = 'green' if predicted_label == true_label else 'red'
            
            title = f"Vrai: {class_names[true_label]}\n"
            title += f"Prédit: {class_names[predicted_label]}\n"
            title += f"Conf: {confidence:.1f}%"
            
            ax.set_title(title, color=color, fontsize=10)
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("DÉBUT DU TEST DU MODÈLE")
    print("="*60)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Répertoire de travail: {os.getcwd()}")
    print("="*60)
    
    accuracy = test_model()
    
    if accuracy is not None:
        print(f"\n{'='*60}")
        print(f"TEST TERMINÉ AVEC SUCCÈS!")
        print(f"Performance finale: {accuracy*100:.2f}%")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*60}")
        print("TEST ÉCHOUÉ")
        print(f"{'='*60}")
