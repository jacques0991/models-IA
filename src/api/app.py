from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import io
import os
import sys

# Ajouter le chemin src au PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.cnn_model import FashionCNN

app = FastAPI(title="Fashion Classifier API",
              description="API de classification d'images de mode",
              version="1.0.0")

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = os.getenv('MODEL_PATH', 'models/best_model.pth')
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# Charger le modèle
model = None

def load_model():
    """Charge le modèle entraîné"""
    global model
    try:
        model = FashionCNN(num_classes=len(CLASS_NAMES))
        
        if os.path.exists(MODEL_PATH):
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"Warning: Model file not found at {MODEL_PATH}")
            print("Using untrained model for demonstration.")
        
        model.to(DEVICE)
        model.eval()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

# Transformations pour l'inférence
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

@app.on_event("startup")
async def startup_event():
    """Charge le modèle au démarrage"""
    load_model()

@app.get("/", response_class=HTMLResponse)
async def home():
    """Page d'accueil"""
    html_content = """
    <html>
        <head>
            <title>Fashion Classifier API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .container { max-width: 800px; margin: auto; }
                h1 { color: #333; }
                .endpoint { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
                code { background: #eee; padding: 2px 5px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎨 Fashion Classifier API</h1>
                <p>API de classification d'images de vêtements</p>
                
                <h2>📋 Endpoints disponibles:</h2>
                
                <div class="endpoint">
                    <h3>GET /</h3>
                    <p>Cette page d'accueil</p>
                </div>
                
                <div class="endpoint">
                    <h3>POST /predict</h3>
                    <p>Prédire la catégorie d'une image de vêtement</p>
                    <p><strong>Format:</strong> Form-data avec une image (key: "file")</p>
                </div>
                
                <div class="endpoint">
                    <h3>GET /health</h3>
                    <p>Vérifier l'état de l'API</p>
                </div>
                
                <div class="endpoint">
                    <h3>GET /classes</h3>
                    <p>Liste des classes disponibles</p>
                </div>
                
                <h2>🔧 Utilisation avec curl:</h2>
                <code>curl -X POST -F "file=@votre_image.jpg" http://localhost:8000/predict</code>
                
                <h2>👗 Classes supportées:</h2>
                <ul>
    """
    # Ajouter les classes à la liste
    for class_name in CLASS_NAMES:
        html_content += f'<li>{class_name}</li>\n'
    
    html_content += """
                </ul>
            </div>
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health")
async def health_check():
    """Vérifie la santé de l'API"""
    return {
        "status": "healthy" if model is not None else "model not loaded",
        "device": str(DEVICE),
        "model_loaded": model is not None
    }

@app.get("/classes")
async def get_classes():
    """Retourne la liste des classes"""
    return {"classes": CLASS_NAMES}

def preprocess_image(image_bytes):
    """Prétraite l'image pour l'inférence"""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0)  # Ajouter la dimension du batch
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Prédit la catégorie d'une image de vêtement
    
    Args:
        file: Image à classifier
        
    Returns:
        dict: Prédictions avec probabilités
    """
    # Vérifier le type de fichier
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Lire l'image
        contents = await file.read()
        
        # Prétraiter l'image
        image_tensor = preprocess_image(contents)
        image_tensor = image_tensor.to(DEVICE)
        
        # Faire la prédiction
        with torch.no_grad():
            if model is None:
                # Mode démo si le modèle n'est pas chargé
                probabilities = torch.rand(len(CLASS_NAMES))
                probabilities = F.softmax(probabilities, dim=0)
            else:
                outputs = model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)[0]
        
        # Préparer les résultats
        results = []
        for i, (class_name, prob) in enumerate(zip(CLASS_NAMES, probabilities.cpu().numpy())):
            results.append({
                "class_id": i,
                "class_name": class_name,
                "confidence": float(prob)
            })
        
        # Trier par confiance décroissante
        results.sort(key=lambda x: x["confidence"], reverse=True)
        
        # Sauvegarder l'image (optionnel)
        save_path = f"uploads/{file.filename}"
        os.makedirs("uploads", exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(contents)
        
        return {
            "filename": file.filename,
            "top_prediction": results[0],
            "all_predictions": results,
            "image_saved_at": save_path
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
