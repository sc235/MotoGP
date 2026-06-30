import sys
import os
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ajouter le dossier parent au path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.main import app
from db.database import Base, get_db
from db.models import DBRider, DBCircuit

# Configuration de la base de données de test SQLite séparée
TEST_DATABASE_URL = "sqlite:///./test_db_runner.db"
engine = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Surcharger la dépendance de base de données dans FastAPI
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_test_database():
    # Créer les tables de test
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    
    # Alimenter avec un pilote et un circuit de test
    rider = DBRider(
        driver_id="bagnaia",
        driver_name="Francesco Bagnaia",
        team="Ducati Lenovo Team",
        constructor="Ducati",
        skill=0.95,
        recent_form_3=1.7,
        recent_form_5=2.1,
        circuit_avg_pos=2.2,
        wet_avg_pos=3.1,
        grid_vs_avg_grid=-0.8,
        constructor_form_10=2.4
    )
    circuit = DBCircuit(
        circuit_id="jerez",
        circuit_name="Circuito de Jerez-Angel Nieto",
        country="Spain",
        length=4.4
    )
    db.add(rider)
    db.add(circuit)
    db.commit()
    db.close()
    
    yield
    
    # Supprimer les tables et nettoyer le fichier
    Base.metadata.drop_all(bind=engine)
    if os.path.exists("test_db_runner.db"):
        try:
            os.remove("test_db_runner.db")
        except Exception:
            pass

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "api_version" in data

def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["database_connected"] is True
    assert "model_loaded" in data

def test_get_riders_api():
    response = client.get("/api/v1/riders")
    assert response.status_code == 200
    riders = response.json()
    assert len(riders) == 1
    assert riders[0]["driver_id"] == "bagnaia"
    assert riders[0]["driver_name"] == "Francesco Bagnaia"

def test_predict_race_validation_error():
    # Requête avec données invalides (liste de pilotes vide)
    payload = {
        "circuit_id": "jerez",
        "weather_wet": 0,
        "temp_air": 25.0,
        "riders": []
    }
    response = client.post("/api/v1/predict/race", json=payload)
    assert response.status_code == 400

def test_predictions_history_initially_empty():
    response = client.get("/api/v1/predictions/history")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
