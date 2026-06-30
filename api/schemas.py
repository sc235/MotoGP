from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class RiderInput(BaseModel):
    driver_id: str
    driver_name: str
    grid_position: int
    recent_form_3: float
    recent_form_5: float
    circuit_avg_pos: float
    wet_avg_pos: float
    grid_vs_avg_grid: float
    constructor_form_10: float
    constructor: str # ex: "Ducati", "Yamaha", etc.

class RacePredictionRequest(BaseModel):
    circuit_id: str
    weather_wet: int # 0 or 1
    temp_air: float
    riders: List[RiderInput]

class RiderPredictionResult(BaseModel):
    driver_id: str
    driver_name: str
    grid_position: int
    predicted_position_score: float
    predicted_rank: int

class RacePredictionResponse(BaseModel):
    prediction_id: Optional[int] = None
    circuit_id: str
    predicted_leaderboard: List[RiderPredictionResult]

class RiderResponse(BaseModel):
    driver_id: str
    driver_name: str
    team: Optional[str] = None
    constructor: str
    recent_form_3: float
    recent_form_5: float
    circuit_avg_pos: float
    wet_avg_pos: float
    grid_vs_avg_grid: float
    constructor_form_10: float

    class Config:
        from_attributes = True

class ModelExperimentResponse(BaseModel):
    id: int
    trained_at: datetime
    algorithm: str
    mae: float
    rmse: float
    top1_acc: float
    top3_acc: float
    model_path: str

    class Config:
        from_attributes = True

class PredictionDetailHistory(BaseModel):
    driver_id: str
    driver_name: str
    grid_position: int
    predicted_position_score: float
    predicted_rank: int

    class Config:
        from_attributes = True

class RacePredictionHistoryResponse(BaseModel):
    id: int
    predicted_at: datetime
    circuit_id: str
    circuit_name: str
    weather_wet: int
    temp_air: float
    details: List[PredictionDetailHistory]

    class Config:
        from_attributes = True
