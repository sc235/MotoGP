from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from db.database import Base

class DBRider(Base):
    __tablename__ = "riders"
    
    driver_id = Column(String, primary_key=True, index=True)
    driver_name = Column(String, nullable=False)
    team = Column(String)
    constructor = Column(String, nullable=False)
    skill = Column(Float, default=0.5)
    recent_form_3 = Column(Float, default=11.5)
    recent_form_5 = Column(Float, default=11.5)
    circuit_avg_pos = Column(Float, default=11.5)
    wet_avg_pos = Column(Float, default=11.5)
    grid_vs_avg_grid = Column(Float, default=0.0)
    constructor_form_10 = Column(Float, default=11.5)

class DBCircuit(Base):
    __tablename__ = "circuits"
    
    circuit_id = Column(String, primary_key=True, index=True)
    circuit_name = Column(String, nullable=False)
    country = Column(String)
    length = Column(Float)

class DBModelExperiment(Base):
    __tablename__ = "model_experiments"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    trained_at = Column(DateTime, default=datetime.utcnow)
    algorithm = Column(String, default="XGBoost")
    mae = Column(Float)
    rmse = Column(Float)
    top1_acc = Column(Float)
    top3_acc = Column(Float)
    model_path = Column(String)

class DBRacePrediction(Base):
    __tablename__ = "race_predictions"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    predicted_at = Column(DateTime, default=datetime.utcnow)
    circuit_id = Column(String, ForeignKey("circuits.circuit_id"))
    weather_wet = Column(Integer)  # 0 or 1
    temp_air = Column(Float)
    
    circuit = relationship("DBCircuit")
    details = relationship("DBPredictionDetail", back_populates="prediction", cascade="all, delete-orphan")

class DBPredictionDetail(Base):
    __tablename__ = "prediction_details"
    
    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("race_predictions.id"))
    driver_id = Column(String, ForeignKey("riders.driver_id"))
    driver_name = Column(String, nullable=False)
    grid_position = Column(Integer, nullable=False)
    predicted_position_score = Column(Float, nullable=False)
    predicted_rank = Column(Integer, nullable=False)
    
    prediction = relationship("DBRacePrediction", back_populates="details")
    rider = relationship("DBRider")
