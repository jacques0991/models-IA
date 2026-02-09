#!/usr/bin/env python3
"""Script d'initialisation du projet"""

import os
import subprocess

def create_project_structure():
    """Crée la structure de fichiers du projet"""
    directories = [
        'src/data',
        'src/models',
        'src/utils',
        'src/api',
        'tests',
        'notebooks',
        'models',
        'results',
        'logs',
        '.github/workflows'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, '__init__.py' if directory.startswith('src/') else '.gitkeep'), 'w') as f:
            pass
    
    print("✅ Structure de projet créée")

def install_dependencies():
    """Installe les dépendances"""
    print("📦 Installation des dépendances...")
    subprocess.run(['pip', 'install', '-r', 'requirements.txt'])
    print("✅ Dépendances installées")

if __name__ == "__main__":
    create_project_structure()
    install_dependencies()
    print("\n🚀 Projet prêt! Commandes disponibles:")
    print("  make train    # Entraîner le modèle")
    print("  make api      # Lancer l'API")
    print("  make test     # Lancer les tests")
