from sqlalchemy.orm import Session
from db.models import DBRider, DBCircuit, DBModelExperiment, DBRacePrediction, DBPredictionDetail
from datetime import datetime

# --- Riders ---
def get_riders(db: Session):
    return db.query(DBRider).all()

def get_rider(db: Session, driver_id: str):
    return db.query(DBRider).filter(DBRider.driver_id == driver_id).first()

def create_or_update_rider(db: Session, rider_dict: dict):
    db_rider = get_rider(db, rider_dict["driver_id"])
    if db_rider:
        for k, v in rider_dict.items():
            setattr(db_rider, k, v)
    else:
        db_rider = DBRider(**rider_dict)
        db.add(db_rider)
    db.commit()
    db.refresh(db_rider)
    return db_rider

# --- Circuits ---
def get_circuits(db: Session):
    return db.query(DBCircuit).all()

def get_circuit(db: Session, circuit_id: str):
    return db.query(DBCircuit).filter(DBCircuit.circuit_id == circuit_id).first()

def create_or_update_circuit(db: Session, circuit_dict: dict):
    db_circuit = get_circuit(db, circuit_dict["circuit_id"])
    if db_circuit:
        for k, v in circuit_dict.items():
            setattr(db_circuit, k, v)
    else:
        db_circuit = DBCircuit(**circuit_dict)
        db.add(db_circuit)
    db.commit()
    db.refresh(db_circuit)
    return db_circuit

# --- Model Experiments ---
def create_model_experiment(db: Session, exp_dict: dict):
    db_exp = DBModelExperiment(
        trained_at=datetime.utcnow(),
        algorithm=exp_dict.get("algorithm", "XGBoost"),
        mae=exp_dict["mae"],
        rmse=exp_dict["rmse"],
        top1_acc=exp_dict["top1_acc"],
        top3_acc=exp_dict["top3_acc"],
        model_path=exp_dict["model_path"]
    )
    db.add(db_exp)
    db.commit()
    db.refresh(db_exp)
    return db_exp

def get_model_experiments(db: Session):
    return db.query(DBModelExperiment).order_by(DBModelExperiment.trained_at.desc()).all()

# --- Predictions ---
def create_race_prediction(db: Session, prediction_dict: dict, details_list: list):
    db_pred = DBRacePrediction(
        predicted_at=datetime.utcnow(),
        circuit_id=prediction_dict["circuit_id"],
        weather_wet=prediction_dict["weather_wet"],
        temp_air=prediction_dict["temp_air"]
    )
    db.add(db_pred)
    db.commit()
    db.refresh(db_pred)
    
    for detail in details_list:
        db_detail = DBPredictionDetail(
            prediction_id=db_pred.id,
            driver_id=detail["driver_id"],
            driver_name=detail["driver_name"],
            grid_position=detail["grid_position"],
            predicted_position_score=detail["predicted_position_score"],
            predicted_rank=detail["predicted_rank"]
        )
        db.add(db_detail)
    
    db.commit()
    db.refresh(db_pred)
    return db_pred

def get_race_predictions(db: Session):
    return db.query(DBRacePrediction).order_by(DBRacePrediction.predicted_at.desc()).all()

def delete_race_prediction(db: Session, prediction_id: int):
    db_pred = db.query(DBRacePrediction).filter(DBRacePrediction.id == prediction_id).first()
    if db_pred:
        db.delete(db_pred)
        db.commit()
        return True
    return False
