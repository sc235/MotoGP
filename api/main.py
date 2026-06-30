import os
import sys
import logging
from typing import List
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import joblib

# Charger les variables d'environnement à partir du fichier .env
load_dotenv()

# Ajouter le dossier racine au PYTHONPATH pour permettre les imports de 'db'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from db.database import get_db, engine, Base
from db.models import DBRider, DBCircuit
from db import crud
from api.schemas import (
    RacePredictionRequest,
    RacePredictionResponse,
    RiderPredictionResult,
    RiderResponse,
    ModelExperimentResponse,
    RacePredictionHistoryResponse
)

# Configurer le logger
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("motogp-api")

# Initialisation des tables en base de données
try:
    Base.metadata.create_all(bind=engine)
    logger.info("Tables de base de données initialisées avec succès.")
except Exception as e:
    logger.error(f"Erreur lors de l'initialisation de la base de données : {e}")

app = FastAPI(
    title="MotoGP Race Predictor API Pro",
    description="API professionnelle de prédiction de classement MotoGP basée sur XGBoost avec persistance SQL.",
    version="2.0.0"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle XGBoost au démarrage
MODEL_PATH = os.getenv("MODEL_PATH", "models/xgboost_model.pkl")
model_metadata = None

def load_ml_model():
    global model_metadata
    if os.path.exists(MODEL_PATH):
        try:
            model_metadata = joblib.load(MODEL_PATH)
            logger.info(f"Modèle ML chargé avec succès depuis {MODEL_PATH}")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle ML : {e}")
    else:
        logger.warning(f"Attention : Modèle non trouvé à {MODEL_PATH}. Veuillez entraîner le modèle.")

load_ml_model()

# --- ROUTES DE COMPATIBILITÉ ---
@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "MotoGP Predictor API is ready",
        "model_loaded": model_metadata is not None,
        "api_version": "2.0.0"
    }

# --- ROUTES API V1 ---

@app.get("/api/v1/health")
def health_check(db: Session = Depends(get_db)):
    db_ok = False
    try:
        # Vérification simple de connexion DB
        db.execute(Base.metadata.tables['riders'].select().limit(1))
        db_ok = True
    except Exception as e:
        logger.error(f"Échec du healthcheck DB: {e}")

    return {
        "status": "online" if db_ok else "degraded",
        "database_connected": db_ok,
        "model_loaded": model_metadata is not None,
        "model_path": MODEL_PATH
    }

@app.post("/predict/race", response_model=RacePredictionResponse)
@app.post("/api/v1/predict/race", response_model=RacePredictionResponse)
def predict_race(request: RacePredictionRequest, db: Session = Depends(get_db)):
    if not request.riders:
        raise HTTPException(status_code=400, detail="La liste des pilotes ne peut pas être vide.")
        
    global model_metadata
    if model_metadata is None:
        # Tenter de recharger le modèle
        load_ml_model()
        if model_metadata is None:
            raise HTTPException(status_code=503, detail="Modèle de Machine Learning non disponible.")
            
    model = model_metadata['model']
    features_list = model_metadata['features']
    
    # Préparation des données d'entrée pour l'inférence
    records = []
    for r in request.riders:
        # Encodage One-Hot manuel pour le constructeur
        brand_data = {
            'brand_Ducati': 1 if r.constructor == "Ducati" else 0,
            'brand_Honda': 1 if r.constructor == "Honda" else 0,
            'brand_KTM': 1 if r.constructor == "KTM" else 0,
            'brand_Yamaha': 1 if r.constructor == "Yamaha" else 0,
        }
        
        record = {
            'grid_position': r.grid_position,
            'recent_form_3': r.recent_form_3,
            'recent_form_5': r.recent_form_5,
            'circuit_avg_pos': r.circuit_avg_pos,
            'wet_avg_pos': r.wet_avg_pos,
            'grid_vs_avg_grid': r.grid_vs_avg_grid,
            'constructor_form_10': r.constructor_form_10,
            'weather_wet': request.weather_wet,
            'temp_air': request.temp_air,
            **brand_data
        }
        records.append((r.driver_id, r.driver_name, r.grid_position, record))
        
    # Création du DataFrame
    df_input = pd.DataFrame([r[3] for r in records])
    
    # Inférence
    try:
        predicted_scores = model.predict(df_input[features_list])
    except Exception as e:
        logger.error(f"Erreur lors de l'inférence : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur d'inférence : {str(e)}")
        
    # Reconstruction des résultats et tri
    results = []
    for idx, score in enumerate(predicted_scores):
        driver_id, driver_name, grid_pos, _ = records[idx]
        results.append({
            "driver_id": driver_id,
            "driver_name": driver_name,
            "grid_position": grid_pos,
            "predicted_position_score": float(score)
        })
        
    # Tri (le plus petit score prédit = meilleur)
    results.sort(key=lambda x: x["predicted_position_score"])
    
    # Attribution du classement final
    leaderboard = []
    details_for_db = []
    for rank, res in enumerate(results, 1):
        leaderboard.append(
            RiderPredictionResult(
                driver_id=res["driver_id"],
                driver_name=res["driver_name"],
                grid_position=res["grid_position"],
                predicted_position_score=res["predicted_position_score"],
                predicted_rank=rank
            )
        )
        details_for_db.append({
            "driver_id": res["driver_id"],
            "driver_name": res["driver_name"],
            "grid_position": res["grid_position"],
            "predicted_position_score": res["predicted_position_score"],
            "predicted_rank": rank
        })
        
    # Persistance de la prédiction en base de données
    pred_id = None
    try:
        prediction_dict = {
            "circuit_id": request.circuit_id,
            "weather_wet": request.weather_wet,
            "temp_air": request.temp_air
        }
        db_pred = crud.create_race_prediction(db, prediction_dict, details_for_db)
        pred_id = db_pred.id
        logger.info(f"Prédiction sauvegardée en base avec l'ID {pred_id}")
    except Exception as db_err:
        logger.error(f"Erreur lors de la sauvegarde de la prédiction : {db_err}")
        # On ne bloque pas la réponse API si la sauvegarde échoue
        
    return RacePredictionResponse(
        prediction_id=pred_id,
        circuit_id=request.circuit_id,
        predicted_leaderboard=leaderboard
    )

@app.get("/api/v1/predictions/history", response_model=List[RacePredictionHistoryResponse])
def get_predictions_history(db: Session = Depends(get_db)):
    db_predictions = crud.get_race_predictions(db)
    
    history = []
    for p in db_predictions:
        # Trouver le nom du circuit
        circuit_name = p.circuit_id
        if p.circuit:
            circuit_name = p.circuit.circuit_name
            
        details = []
        for d in p.details:
            details.append({
                "driver_id": d.driver_id,
                "driver_name": d.driver_name,
                "grid_position": d.grid_position,
                "predicted_position_score": d.predicted_position_score,
                "predicted_rank": d.predicted_rank
            })
            
        history.append({
            "id": p.id,
            "predicted_at": p.predicted_at,
            "circuit_id": p.circuit_id,
            "circuit_name": circuit_name,
            "weather_wet": p.weather_wet,
            "temp_air": p.temp_air,
            "details": details
        })
    return history

@app.delete("/api/v1/predictions/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    deleted = crud.delete_race_prediction(db, prediction_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Prédiction introuvable.")
    return {"message": f"Prédiction {prediction_id} supprimée avec succès."}

@app.get("/api/v1/riders", response_model=List[RiderResponse])
def get_riders_list(db: Session = Depends(get_db)):
    return crud.get_riders(db)

@app.get("/api/v1/models/experiments", response_model=List[ModelExperimentResponse])
def get_model_experiments_list(db: Session = Depends(get_db)):
    return crud.get_model_experiments(db)

# --- ACTION D'ENTRAÎNEMENT ASYNCHRONE ---

def background_train_task():
    logger.info("Début du réentraînement asynchrone du modèle ML...")
    try:
        # Importer ici pour éviter les conflits d'import circulaire
        from src.preprocessing import clean_data, engineer_features
        from src.train import train_and_evaluate
        
        # 1. Régénérer les données brutes (facultatif si déjà existant, mais bon pour la simulation)
        from src.data_ingestion import generate_historical_data
        generate_historical_data()
        
        # 2. Preprocessing
        raw_df = pd.read_csv("data/raw/motogp_historical_results.csv")
        cleaned_df = clean_data(raw_df)
        featured_df = engineer_features(cleaned_df)
        featured_df.to_csv("data/processed/motogp_engineered_features.csv", index=False)
        logger.info("Preprocessing complété.")
        
        # 3. Entraîner et évaluer
        train_and_evaluate()
        
        # 4. Recharger le modèle globalement
        load_ml_model()
        logger.info("Réentraînement complété et nouveau modèle chargé.")
    except Exception as e:
        logger.error(f"Échec du réentraînement asynchrone : {e}", exc_info=True)

@app.post("/api/v1/train")
def trigger_training(background_tasks: BackgroundTasks):
    background_tasks.add_task(background_train_task)
    return {
        "status": "training_triggered",
        "message": "L'entraînement du modèle a été lancé en arrière-plan."
    }
