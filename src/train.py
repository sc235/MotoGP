import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

# Ajouter le dossier racine au PYTHONPATH pour permettre les imports de 'db'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def evaluate_predictions_ranking(df_test: pd.DataFrame, y_pred: np.ndarray):
    """Calcule des métriques métier basées sur le classement final après tri."""
    df_eval = df_test.copy()
    df_eval['pred_pos'] = y_pred
    
    # Pour chaque course (année + round_number), trier les pilotes par pred_pos croissante
    top1_correct = 0
    top3_correct_count = 0
    total_races = 0
    
    grouped = df_eval.groupby(['year', 'round_number'])
    for name, group in grouped:
        total_races += 1
        
        # Obtenir les vrais résultats triés
        actual_sorted = group.sort_values(by='position')
        actual_winner = actual_sorted.iloc[0]['driver_id']
        actual_podium = set(actual_sorted.iloc[:3]['driver_id'])
        
        # Obtenir nos prédictions triées
        pred_sorted = group.sort_values(by='pred_pos')
        pred_winner = pred_sorted.iloc[0]['driver_id']
        pred_podium = set(pred_sorted.iloc[:3]['driver_id'])
        
        # Vérification Top 1
        if actual_winner == pred_winner:
            top1_correct += 1
            
        # Vérification intersection podium (combien de pilotes réels du podium ont été prédits dans le podium)
        intersection = actual_podium.intersection(pred_podium)
        top3_correct_count += len(intersection)
        
    top1_acc = top1_correct / total_races
    top3_acc = top3_correct_count / (total_races * 3) # Pourcentage global de pilotes du podium correct
    
    return top1_acc, top3_acc

def train_and_evaluate():
    # Chemins des données
    processed_path = "data/processed/motogp_engineered_features.csv"
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Fichier requis manquant : {processed_path}. Exécutez src/data_ingestion.py puis src/preprocessing.py.")
        
    df = pd.read_csv(processed_path)
    
    # Sélection des features
    features = [
        'grid_position', 'recent_form_3', 'recent_form_5', 
        'circuit_avg_pos', 'wet_avg_pos', 'grid_vs_avg_grid', 
        'constructor_form_10', 'weather_wet', 'temp_air',
        'brand_Ducati', 'brand_Honda', 'brand_KTM', 'brand_Yamaha'
    ]
    target = 'position'
    
    # Split Temporel : Entraînement sur 2021-2024, Test sur 2025
    train_df = df[df['year'] < 2025]
    test_df = df[df['year'] == 2025]
    
    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]
    
    print(f"Training data: {X_train.shape[0]} rows (Seasons < 2025)")
    print(f"Testing data: {X_test.shape[0]} rows (Season 2025)")
    
    # --- 1. BASELINE : Random Forest ---
    print("\nTraining Baseline: Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_top1, rf_top3 = evaluate_predictions_ranking(test_df, rf_preds)
    
    print(f"Random Forest MAE: {rf_mae:.2f}")
    print(f"Random Forest RMSE: {rf_rmse:.2f}")
    print(f"Random Forest Top-1 Accuracy: {rf_top1*100:.1f}%")
    print(f"Random Forest Podium Match: {rf_top3*100:.1f}%")
    
    # --- 2. CHAMPION : XGBoost ---
    print("\nTraining Champion: XGBoost...")
    xgb_model = XGBRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    xgb_top1, xgb_top3 = evaluate_predictions_ranking(test_df, xgb_preds)
    
    print(f"XGBoost MAE: {xgb_mae:.2f}")
    print(f"XGBoost RMSE: {xgb_rmse:.2f}")
    print(f"XGBoost Top-1 Accuracy: {xgb_top1*100:.1f}%")
    print(f"XGBoost Podium Match: {xgb_top3*100:.1f}%")
    
    # Sauvegarde du modèle champion et de sa liste de features
    best_model = xgb_model
    model_metadata = {
        'model': best_model,
        'features': features,
        'performance': {
            'mae': xgb_mae,
            'top1_acc': xgb_top1,
            'top3_acc': xgb_top3
        }
    }
    
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    model_file = os.path.join(model_dir, "xgboost_model.pkl")
    joblib.dump(model_metadata, model_file)
    print(f"\nChampion model saved in: {model_file}")

    # Enregistrement de l'expérience d'entraînement en base de données
    try:
        from db.database import SessionLocal
        from db.crud import create_model_experiment
        
        db = SessionLocal()
        try:
            exp_data = {
                "algorithm": "XGBoost",
                "mae": float(xgb_mae),
                "rmse": float(xgb_rmse),
                "top1_acc": float(xgb_top1),
                "top3_acc": float(xgb_top3),
                "model_path": model_file
            }
            create_model_experiment(db, exp_data)
            print("[DB] Experience d'entrainement enregistree en base SQLite.")
        except Exception as db_err:
            print(f"Avertissement: Impossible d'enregistrer l'expérience en base : {db_err}")
        finally:
            db.close()
    except Exception as imp_err:
        print(f"Avertissement: Impossible d'importer le module DB pour enregistrement d'expérience : {imp_err}")

    # Mise à jour des fiches techniques des pilotes avec les dernières stats calculées
    try:
        # Trier par chronologie décroissante pour obtenir la stat la plus récente pour chaque pilote
        latest_stats = df.sort_values(by=["year", "round_number"]).groupby("driver_id").last().reset_index()
        from db.database import SessionLocal
        from db.crud import create_or_update_rider
        
        db = SessionLocal()
        try:
            updated_count = 0
            for _, row in latest_stats.iterrows():
                # Détecter le constructeur
                constructor = "Autre"
                if row.get("brand_Ducati") == 1:
                    constructor = "Ducati"
                elif row.get("brand_Honda") == 1:
                    constructor = "Honda"
                elif row.get("brand_KTM") == 1:
                    constructor = "KTM"
                elif row.get("brand_Yamaha") == 1:
                    constructor = "Yamaha"
                
                rider_dict = {
                    "driver_id": row["driver_id"],
                    "driver_name": row["driver_name"],
                    "team": row["team"],
                    "constructor": constructor,
                    "skill": float(row.get("skill", 0.5)),
                    "recent_form_3": float(row["recent_form_3"]),
                    "recent_form_5": float(row["recent_form_5"]),
                    "circuit_avg_pos": float(row["circuit_avg_pos"]),
                    "wet_avg_pos": float(row["wet_avg_pos"]),
                    "grid_vs_avg_grid": float(row["grid_vs_avg_grid"]),
                    "constructor_form_10": float(row["constructor_form_10"])
                }
                create_or_update_rider(db, rider_dict)
                updated_count += 1
            print(f"[DB] Statistiques de performance de {updated_count} pilotes enregistrees en base SQLite.")
        except Exception as db_err:
            print(f"Avertissement: Impossible de mettre à jour les statistiques des pilotes en base : {db_err}")
        finally:
            db.close()
    except Exception as err:
        print(f"Avertissement: Impossible de charger le module DB pour mise à jour des stats pilotes : {err}")

if __name__ == "__main__":
    train_and_evaluate()
