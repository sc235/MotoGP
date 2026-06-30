import requests
import json

payload = {
    "circuit_id": "jerez",
    "weather_wet": 0,
    "temp_air": 25.0,
    "riders": [
        {
            "driver_id": "bagnaia",
            "driver_name": "Francesco Bagnaia",
            "grid_position": 1,
            "recent_form_3": 1.7,
            "recent_form_5": 2.1,
            "circuit_avg_pos": 2.2,
            "wet_avg_pos": 3.1,
            "grid_vs_avg_grid": -0.8,
            "constructor_form_10": 2.4,
            "constructor": "Ducati"
        },
        {
            "driver_id": "martin",
            "driver_name": "Jorge Martin",
            "grid_position": 2,
            "recent_form_3": 1.9,
            "recent_form_5": 2.3,
            "circuit_avg_pos": 2.5,
            "wet_avg_pos": 3.8,
            "grid_vs_avg_grid": -0.5,
            "constructor_form_10": 2.4,
            "constructor": "Ducati"
        },
        {
            "driver_id": "marquez_m",
            "driver_name": "Marc Marquez",
            "grid_position": 3,
            "recent_form_3": 2.5,
            "recent_form_5": 3.0,
            "circuit_avg_pos": 1.8,
            "wet_avg_pos": 1.5,
            "grid_vs_avg_grid": -0.3,
            "constructor_form_10": 2.4,
            "constructor": "Ducati"
        }
    ]
}

print("Envoi de la requête de prédiction à l'API locale...")
try:
    response = requests.post("http://127.0.0.1:8000/predict/race", json=payload)
    if response.status_code == 200:
        results = response.json()
        print("\n=== CLASSEMENT PRÉDIT (MOTO GP) ===")
        for rider in results["predicted_leaderboard"]:
            print(f"P{rider['predicted_rank']}: {rider['driver_name']} (Départ: Grille P{rider['grid_position']})")
    else:
        print(f"Erreur de l'API: {response.status_code}")
        print(response.text)
except Exception as e:
    print(f"Impossible de se connecter à l'API : {e}")
