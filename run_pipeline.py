import os
import sys
import subprocess
import argparse

def run_command(command, description):
    print(f"\n==================================================")
    print(f"[RUN] {description}...")
    print(f"Command: {command}")
    print(f"==================================================")
    try:
        # Utiliser shell=True pour la compatibilité Windows/Linux
        result = subprocess.run(command, shell=True, check=True)
        print(f"[SUCCESS]")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Erreur lors de l'exécution de: {command}")
        print(f"Détails de l'erreur: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="MotoGP Predictor Pipeline Runner")
    parser.add_argument(
        "action", 
        choices=["setup", "ingest", "preprocess", "train", "pipeline", "run-api", "run-ui", "test"],
        help="Action à exécuter"
    )
    
    args = parser.parse_args()
    
    if args.action == "setup":
        run_command("pip install -r requirements.txt", "Installation des dépendances Python")
        
    elif args.action == "ingest":
        run_command("python src/data_ingestion.py", "Génération des données historiques et initialisation de la base SQLite")
        
    elif args.action == "preprocess":
        run_command("python src/preprocessing.py", "Feature Engineering et nettoyage des données")
        
    elif args.action == "train":
        run_command("python src/train.py", "Entraînement des modèles (Baseline RF et Champion XGBoost) et mise à jour de la base")
        
    elif args.action == "pipeline":
        print("[PIPELINE] Lancement de la pipeline complete (Ingest -> Preprocess -> Train)")
        if run_command("python src/data_ingestion.py", "Etape 1: Ingestion des donnees"):
            if run_command("python src/preprocessing.py", "Etape 2: Preprocessing & Features"):
                run_command("python src/train.py", "Etape 3: Entrainement & Evaluation")
                
    elif args.action == "run-api":
        run_command("python -m uvicorn api.main:app --reload --port 8000", "Lancement du serveur FastAPI")
        
    elif args.action == "run-ui":
        run_command("python -m streamlit run frontend/app.py --server.port 8501", "Lancement de l'interface Streamlit")
        
    elif args.action == "test":
        run_command("python -m pytest tests/", "Exécution des tests unitaires et d'intégration")

if __name__ == "__main__":
    main()
