import pandas as pd

# Charger le dataset final précalculé
try:
    df = pd.read_csv("data/processed/motogp_engineered_features.csv")
    
    # Obtenir la dernière ligne enregistrée pour chaque pilote (la plus récente)
    latest_stats = df.sort_values(by=["year", "round_number"]).groupby("driver_id").last().reset_index()
    
    print("\n==========================================================================================")
    print("        FICHE TECHNIQUE ET STATISTIQUES DE PERFORMANCE DES PILOTES MOTOGP (LATEST)")
    print("==========================================================================================")
    
    # Formatage des colonnes pour un affichage propre
    print(f"{'Pilote':<20} | {'Constructeur':<12} | {'Forme 3 GP':<10} | {'Forme 5 GP':<10} | {'Moy. Qualif':<11} | {'Performance Pluie':<17}")
    print("-" * 90)
    
    for _, row in latest_stats.iterrows():
        # Trouver la marque (constructeur)
        constructor = "Autre"
        if row.get("brand_Ducati") == 1:
            constructor = "Ducati"
        elif row.get("brand_Honda") == 1:
            constructor = "Honda"
        elif row.get("brand_KTM") == 1:
            constructor = "KTM"
        elif row.get("brand_Yamaha") == 1:
            constructor = "Yamaha"
            
        print(f"{row['driver_name']:<20} | {constructor:<12} | {row['recent_form_3']:<10.2f} | {row['recent_form_5']:<10.2f} | {row['avg_grid_pos']:<11.2f} | {row['wet_avg_pos']:<17.2f}")
        
    print("==========================================================================================")
    print("Note : Plus la valeur (position moyenne) est proche de 1.00, meilleure est la performance.")
    print("==========================================================================================")

except Exception as e:
    print(f"Erreur lors du chargement des données : {e}")
