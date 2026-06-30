import pandas as pd
import numpy as np
import os
import joblib

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage des données de course (gestion des NaNs et conversions)."""
    df = df.copy()
    # Conversion de la position d'arrivée en numérique (les DNF/abandons peuvent être NaN ou str)
    df['position'] = pd.to_numeric(df['position'], errors='coerce')
    # Pour un abandon, on attribue une position pénalisante de 25
    df['position'] = df['position'].fillna(25)
    
    df['grid_position'] = pd.to_numeric(df['grid_position'], errors='coerce')
    df['grid_position'] = df['grid_position'].fillna(22)
    
    return df

def engineer_features(df: pd.DataFrame, save_scalers: bool = False, model_dir: str = "models") -> pd.DataFrame:
    """Génération de features métiers complexes basées sur l'historique."""
    df = df.copy()
    
    # Assurer un ordre chronologique correct pour les rolling features
    df = df.sort_values(by=['year', 'round_number', 'driver_id'])
    
    # 1. Forme récente : Moyenne des positions d'arrivée lors des 3 et 5 dernières courses
    df['recent_form_3'] = df.groupby('driver_id')['position'].shift(1).rolling(3, min_periods=1).mean()
    df['recent_form_5'] = df.groupby('driver_id')['position'].shift(1).rolling(5, min_periods=1).mean()
    
    # 2. Performance historique sur ce circuit spécifique
    df['circuit_avg_pos'] = df.groupby(['driver_id', 'circuit_id'])['position'].shift(1).expanding().mean()
    
    # 3. Performance sous la pluie (Wet vs Dry)
    df['wet_avg_pos'] = df.groupby(['driver_id', 'weather_wet'])['position'].shift(1).expanding().mean()
    
    # 4. Écart de position de qualification historique
    df['avg_grid_pos'] = df.groupby('driver_id')['grid_position'].shift(1).expanding().mean()
    df['grid_vs_avg_grid'] = df['grid_position'] - df['avg_grid_pos']
    
    # 5. Forme constructeur : Moyenne des positions de ce constructeur sur les 10 dernières entrées
    df['constructor_form_10'] = df.groupby('constructor')['position'].shift(1).rolling(10, min_periods=1).mean()
    
    # Remplissage intelligent des NaNs créés par les rolling/expanding stats initiales
    # On remplace par les moyennes globales ou par des valeurs par défaut réalistes
    global_mean_pos = 11.5 # (22 pilotes / 2)
    df['recent_form_3'] = df['recent_form_3'].fillna(global_mean_pos)
    df['recent_form_5'] = df['recent_form_5'].fillna(global_mean_pos)
    df['circuit_avg_pos'] = df['circuit_avg_pos'].fillna(global_mean_pos)
    df['wet_avg_pos'] = df['wet_avg_pos'].fillna(global_mean_pos)
    df['avg_grid_pos'] = df['avg_grid_pos'].fillna(global_mean_pos)
    df['grid_vs_avg_grid'] = df['grid_vs_avg_grid'].fillna(0.0)
    df['constructor_form_10'] = df['constructor_form_10'].fillna(global_mean_pos)
    
    # Encodage One-Hot des constructeurs
    df = pd.get_dummies(df, columns=['constructor'], prefix='brand', drop_first=True)
    
    # S'assurer que toutes les colonnes one-hot attendues soient présentes même si non trouvées
    expected_brands = ['brand_Ducati', 'brand_Honda', 'brand_KTM', 'brand_Yamaha']
    for brand in expected_brands:
        if brand not in df.columns:
            df[brand] = 0
            
    # Conversion booléenne des colonnes brand en entier
    for col in df.columns:
        if col.startswith('brand_'):
            df[col] = df[col].astype(int)
            
    return df

if __name__ == "__main__":
    # Test unitaire rapide du preprocessing
    if os.path.exists("data/raw/motogp_historical_results.csv"):
        raw_df = pd.read_csv("data/raw/motogp_historical_results.csv")
        cleaned_df = clean_data(raw_df)
        featured_df = engineer_features(cleaned_df)
        featured_df.to_csv("data/processed/motogp_engineered_features.csv", index=False)
        print("Preprocessing and Feature Engineering completed successfully!")
    else:
        print("Warning: Please run src/data_ingestion.py first.")
