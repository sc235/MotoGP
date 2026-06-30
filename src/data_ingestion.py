import pandas as pd
import numpy as np
import os
import sys

# Ajouter le dossier racine au PYTHONPATH pour permettre les imports de 'db'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Création des répertoires data/raw et data/processed
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Définition des constantes pour la simulation
RIDERS = [
    {"id": "bagnaia", "name": "Francesco Bagnaia", "team": "Ducati Lenovo Team", "constructor": "Ducati", "skill": 0.95},
    {"id": "martin", "name": "Jorge Martin", "team": "Prima Pramac Racing", "constructor": "Ducati", "skill": 0.94},
    {"id": "marquez_m", "name": "Marc Marquez", "team": "Gresini Racing MotoGP", "constructor": "Ducati", "skill": 0.93},
    {"id": "bastianaini", "name": "Enea Bastianini", "team": "Ducati Lenovo Team", "constructor": "Ducati", "skill": 0.90},
    {"id": "binder", "name": "Brad Binder", "team": "Red Bull KTM Factory Racing", "constructor": "KTM", "skill": 0.88},
    {"id": "acosta", "name": "Pedro Acosta", "team": "Red Bull GASGAS Tech3", "constructor": "KTM", "skill": 0.89},
    {"id": "vinales", "name": "Maverick Vinales", "team": "Aprilia Racing", "constructor": "Aprilia", "skill": 0.87},
    {"id": "espargaro", "name": "Aleix Espargaro", "team": "Aprilia Racing", "constructor": "Aprilia", "skill": 0.85},
    {"id": "quartararo", "name": "Fabio Quartararo", "team": "Monster Energy Yamaha MotoGP", "constructor": "Yamaha", "skill": 0.86},
    {"id": "rins", "name": "Alex Rins", "team": "Monster Energy Yamaha MotoGP", "constructor": "Yamaha", "skill": 0.81},
    {"id": "mir", "name": "Joan Mir", "team": "Repsol Honda Team", "constructor": "Honda", "skill": 0.78},
    {"id": "marini", "name": "Luca Marini", "team": "Repsol Honda Team", "constructor": "Honda", "skill": 0.77},
]

CIRCUITS = [
    {"id": "jerez", "name": "Circuito de Jerez-Angel Nieto", "country": "Spain", "length": 4.4},
    {"id": "mugello", "name": "Autodromo Internazionale del Mugello", "country": "Italy", "length": 5.2},
    {"id": "silverstone", "name": "Silverstone Circuit", "country": "United Kingdom", "length": 5.9},
    {"id": "valencia", "name": "Circuit Ricardo Tormo", "country": "Spain", "length": 4.0},
    {"id": "le_mans", "name": "Circuit Bugatti (Le Mans)", "country": "France", "length": 4.2},
    {"id": "assen", "name": "TT Circuit Assen", "country": "Netherlands", "length": 4.5},
]

def populate_db():
    """Initialise et peuple la base de données SQL avec les pilotes et les circuits."""
    try:
        from db.database import Base, engine, SessionLocal
        from db.models import DBRider, DBCircuit
        
        print("Initialisation des tables de la base de données...")
        Base.metadata.create_all(bind=engine)
        
        db = SessionLocal()
        try:
            # Insérer les pilotes s'ils n'existent pas
            riders_added = 0
            for r in RIDERS:
                rider_exists = db.query(DBRider).filter(DBRider.driver_id == r["id"]).first()
                if not rider_exists:
                    db_rider = DBRider(
                        driver_id=r["id"],
                        driver_name=r["name"],
                        team=r["team"],
                        constructor=r["constructor"],
                        skill=r["skill"]
                    )
                    db.add(db_rider)
                    riders_added += 1
            
            # Insérer les circuits s'ils n'existent pas
            circuits_added = 0
            for c in CIRCUITS:
                circuit_exists = db.query(DBCircuit).filter(DBCircuit.circuit_id == c["id"]).first()
                if not circuit_exists:
                    db_circuit = DBCircuit(
                        circuit_id=c["id"],
                        circuit_name=c["name"],
                        country=c["country"],
                        length=c["length"]
                    )
                    db.add(db_circuit)
                    circuits_added += 1
            
            db.commit()
            if riders_added > 0 or circuits_added > 0:
                print(f"Base de données peuplée : {riders_added} pilotes et {circuits_added} circuits ajoutés.")
            else:
                print("La base de données était déjà peuplée.")
        except Exception as e:
            db.rollback()
            print(f"Erreur de transaction de base de données : {e}")
        finally:
            db.close()
    except Exception as e:
        print(f"Impossible d'importer la base de données (probablement dépendances manquantes) : {e}")

def generate_historical_data(start_year=2021, end_year=2025, output_path="data/raw/motogp_historical_results.csv"):
    """Génère un jeu de données MotoGP ultra-réaliste pour l'entraînement."""
    np.random.seed(42)
    records = []
    
    for year in range(start_year, end_year + 1):
        for round_num, circuit in enumerate(CIRCUITS, 1):
            # Météo aléatoire (avec probabilité de pluie plus élevée en Angleterre par exemple !)
            rain_prob = 0.4 if circuit["id"] == "silverstone" else 0.15
            is_wet = 1 if np.random.rand() < rain_prob else 0
            temp_air = np.random.randint(15, 32) if not is_wet else np.random.randint(10, 22)
            
            # Grille de départ générée aléatoirement mais influencée par le skill des pilotes
            skills = np.array([r["skill"] + np.random.normal(0, 0.05) for r in RIDERS])
            sorted_indices = np.argsort(skills)[::-1]
            
            # Performance en course
            race_performances = []
            for rank_grid, idx in enumerate(sorted_indices, 1):
                rider = RIDERS[idx]
                # Le résultat final dépend de :
                # - Compétence brute du pilote (skill)
                # - Position sur la grille (très important !)
                # - Adaptabilité météo (certains pilotes comme Marc Marquez excellent sous la pluie)
                weather_factor = 0.05 if (is_wet and rider["id"] in ["marquez_m", "binder"]) else 0.0
                random_factor = np.random.normal(0, 0.1)
                
                score = (rider["skill"] * 0.4) + ((20 - rank_grid) / 20.0 * 0.4) + weather_factor + random_factor
                race_performances.append((idx, score))
            
            # Trier par score décroissant pour obtenir les positions d'arrivée
            race_performances.sort(key=lambda x: x[1], reverse=True)
            
            for position, (idx, _) in enumerate(race_performances, 1):
                rider = RIDERS[idx]
                grid_pos = list(sorted_indices).index(idx) + 1
                
                records.append({
                    "year": year,
                    "round_number": round_num,
                    "circuit_id": circuit["id"],
                    "circuit_name": circuit["name"],
                    "weather_wet": is_wet,
                    "temp_air": temp_air,
                    "driver_id": rider["id"],
                    "driver_name": rider["name"],
                    "team": rider["team"],
                    "constructor": rider["constructor"],
                    "grid_position": grid_pos,
                    "position": position, # La variable cible !
                })
                
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"Data ingestion completed: {output_path} ({len(df)} rows).")
    return df

if __name__ == "__main__":
    generate_historical_data()
    populate_db()
