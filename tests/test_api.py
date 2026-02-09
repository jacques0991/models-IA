import pytest
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import io

from src.api.app import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "Fashion Classifier API" in response.text

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()

def test_classes():
    response = client.get("/classes")
    assert response.status_code == 200
    data = response.json()
    assert "classes" in data
    assert len(data["classes"]) == 10

def create_test_image():
    """Crée une image de test"""
    image = Image.new('RGB', (224, 224), color='red')
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    return img_byte_arr

def test_predict():
    # Créer une image de test
    test_image = create_test_image()
    
    # Envoyer la requête
    files = {"file": ("test.jpg", test_image, "image/jpeg")}
    response = client.post("/predict", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert "top_prediction" in data
    assert "all_predictions" in data
    assert len(data["all_predictions"]) == 10
