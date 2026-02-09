FROM python:3.9-slim

WORKDIR /app

# Installation des dépendances système
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copie des requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code source
COPY . .

# Création des répertoires
RUN mkdir -p models results logs

# Exposition du port
EXPOSE 8000

# Commande de démarrage
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
