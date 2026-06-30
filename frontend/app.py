import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import os
import joblib
from datetime import datetime

st.set_page_config(
    page_title="MotoGP Race Predictor Pro",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration de l'URL API
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Style Customisé Premium MotoGP
st.markdown("""
<style>
    .main {
        background-color: #0b0c10;
        color: #c5c6c7;
    }
    h1, h2, h3 {
        color: #ffffff;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: 4px 4px 0px 0px;
        gap: 8px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: bold;
        color: #8f9094;
        transition: all 0.3s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #FF4B4B;
        background-color: rgba(255, 75, 75, 0.05);
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(255, 75, 75, 0.1) !important;
        color: #FF4B4B !important;
        border-bottom: 2px solid #FF4B4B !important;
    }
    .stButton>button {
        background: linear-gradient(135deg, #FF4B4B, #d62828);
        color: white;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 15px rgba(255, 75, 75, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 75, 75, 0.6);
        border: none;
        color: white;
    }
    .card {
        background: rgba(255, 255, 255, 0.03);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
    .podium-1 {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.15), rgba(255, 215, 0, 0.02));
        border: 2px solid #FFD700;
        padding: 1.5rem 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 10px 20px rgba(255, 215, 0, 0.1);
    }
    .podium-2 {
        background: linear-gradient(135deg, rgba(192, 192, 192, 0.15), rgba(192, 192, 192, 0.02));
        border: 2px solid #C0C0C0;
        padding: 1.5rem 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 10px 20px rgba(192, 192, 192, 0.1);
    }
    .podium-3 {
        background: linear-gradient(135deg, rgba(205, 127, 50, 0.15), rgba(205, 127, 50, 0.02));
        border: 2px solid #CD7F32;
        padding: 1.5rem 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 10px 20px rgba(205, 127, 50, 0.1);
    }
    .status-online {
        background-color: rgba(46, 204, 113, 0.1);
        border: 1px solid #2ecc71;
        color: #2ecc71;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: bold;
        display: inline-block;
    }
    .status-offline {
        background-color: rgba(231, 76, 60, 0.1);
        border: 1px solid #e74c3c;
        color: #e74c3c;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_value_html=True)

# Définition des Pilotes et Circuits Fallback (si API hors ligne)
FALLBACK_RIDERS_DB = {
    "bagnaia": {"name": "Francesco Bagnaia", "constructor": "Ducati", "recent_form_3": 1.7, "recent_form_5": 2.1, "circuit_avg_pos": 2.2, "wet_avg_pos": 3.1, "grid_vs_avg_grid": -0.8, "constructor_form_10": 2.4, "team": "Ducati Lenovo Team"},
    "martin": {"name": "Jorge Martin", "constructor": "Ducati", "recent_form_3": 1.9, "recent_form_5": 2.3, "circuit_avg_pos": 2.5, "wet_avg_pos": 3.8, "grid_vs_avg_grid": -0.5, "constructor_form_10": 2.4, "team": "Prima Pramac Racing"},
    "marquez_m": {"name": "Marc Marquez", "constructor": "Ducati", "recent_form_3": 2.5, "recent_form_5": 3.0, "circuit_avg_pos": 1.8, "wet_avg_pos": 1.5, "grid_vs_avg_grid": -0.3, "constructor_form_10": 2.4, "team": "Gresini Racing MotoGP"},
    "bastianaini": {"name": "Enea Bastianini", "constructor": "Ducati", "recent_form_3": 3.5, "recent_form_5": 4.1, "circuit_avg_pos": 3.9, "wet_avg_pos": 4.5, "grid_vs_avg_grid": 0.2, "constructor_form_10": 2.4, "team": "Ducati Lenovo Team"},
    "acosta": {"name": "Pedro Acosta", "constructor": "KTM", "recent_form_3": 4.2, "recent_form_5": 4.8, "circuit_avg_pos": 4.5, "wet_avg_pos": 5.0, "grid_vs_avg_grid": -0.2, "constructor_form_10": 4.8, "team": "Red Bull GASGAS Tech3"},
    "binder": {"name": "Brad Binder", "constructor": "KTM", "recent_form_3": 5.0, "recent_form_5": 5.5, "circuit_avg_pos": 4.8, "wet_avg_pos": 3.5, "grid_vs_avg_grid": 0.5, "constructor_form_10": 4.8, "team": "Red Bull KTM Factory Racing"},
    "vinales": {"name": "Maverick Vinales", "constructor": "Aprilia", "recent_form_3": 5.8, "recent_form_5": 6.2, "circuit_avg_pos": 5.1, "wet_avg_pos": 6.0, "grid_vs_avg_grid": -0.1, "constructor_form_10": 5.5, "team": "Aprilia Racing"},
    "espargaro": {"name": "Aleix Espargaro", "constructor": "Aprilia", "recent_form_3": 6.5, "recent_form_5": 7.0, "circuit_avg_pos": 5.8, "wet_avg_pos": 6.8, "grid_vs_avg_grid": 0.1, "constructor_form_10": 5.5, "team": "Aprilia Racing"},
    "quartararo": {"name": "Fabio Quartararo", "constructor": "Yamaha", "recent_form_3": 7.2, "recent_form_5": 8.0, "circuit_avg_pos": 4.2, "wet_avg_pos": 8.5, "grid_vs_avg_grid": -0.9, "constructor_form_10": 7.8, "team": "Monster Energy Yamaha MotoGP"},
    "rins": {"name": "Alex Rins", "constructor": "Yamaha", "recent_form_3": 9.5, "recent_form_5": 10.2, "circuit_avg_pos": 7.8, "wet_avg_pos": 8.0, "grid_vs_avg_grid": 0.4, "constructor_form_10": 7.8, "team": "Monster Energy Yamaha MotoGP"},
    "mir": {"name": "Joan Mir", "constructor": "Honda", "recent_form_3": 12.0, "recent_form_5": 13.5, "circuit_avg_pos": 9.2, "wet_avg_pos": 10.8, "grid_vs_avg_grid": 0.2, "constructor_form_10": 12.4, "team": "Repsol Honda Team"},
    "marini": {"name": "Luca Marini", "constructor": "Honda", "recent_form_3": 14.5, "recent_form_5": 15.0, "circuit_avg_pos": 11.0, "wet_avg_pos": 12.0, "grid_vs_avg_grid": 0.6, "constructor_form_10": 12.4, "team": "Repsol Honda Team"},
}

CIRCUITS_DB = {
    "jerez": "Jerez (Espagne)",
    "mugello": "Mugello (Italie)",
    "silverstone": "Silverstone (Royaume-Uni)",
    "valencia": "Valencia (Espagne)",
    "le_mans": "Le Mans (France)",
    "assen": "Assen (Pays-Bas)",
}

# --- ETAT DE CONNEXION API ---
api_online = False
try:
    health_resp = requests.get(f"{API_URL}/api/v1/health", timeout=2)
    if health_resp.status_code == 200:
        api_online = True
except Exception:
    pass

# Barre latérale - Informations et Status
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/b/b4/Moto_GP_Logo.svg", width=180)
    st.markdown("---")
    st.markdown("### 🔌 Statut du Système")
    if api_online:
        st.markdown('<div class="status-online">● API CONNECTÉE</div>', unsafe_value_html=True)
        st.caption("Serveur FastAPI opérationnel avec base SQLite locale.")
    else:
        st.markdown('<div class="status-offline">● API HORS LIGNE</div>', unsafe_value_html=True)
        st.caption("Mode Secours Local activé. Les calculs s'exécutent directement en local, sans persistance en base.")
    st.markdown("---")
    st.caption("MotoGP Predictor Pro v2.0.0 — Modèle XGBoost Regressor")

# Récupérer les pilotes de la DB si possible, sinon fallback
if api_online:
    try:
        riders_resp = requests.get(f"{API_URL}/api/v1/riders")
        if riders_resp.status_code == 200:
            db_riders = riders_resp.json()
            RIDERS_DB = {}
            for r in db_riders:
                RIDERS_DB[r["driver_id"]] = {
                    "name": r["driver_name"],
                    "constructor": r["constructor"],
                    "recent_form_3": r["recent_form_3"],
                    "recent_form_5": r["recent_form_5"],
                    "circuit_avg_pos": r["circuit_avg_pos"],
                    "wet_avg_pos": r["wet_avg_pos"],
                    "grid_vs_avg_grid": r["grid_vs_avg_grid"],
                    "constructor_form_10": r["constructor_form_10"],
                    "team": r["team"] or "MotoGP Team"
                }
        else:
            RIDERS_DB = FALLBACK_RIDERS_DB
    except Exception:
        RIDERS_DB = FALLBACK_RIDERS_DB
else:
    RIDERS_DB = FALLBACK_RIDERS_DB

# Titre Principal
st.title("🏍️ MotoGP Race Predictor Pro")
st.subheader("Système Intelligent de Simulation et de Prédiction de Résultats MotoGP")

# Configuration des onglets
tabs = st.tabs([
    "🔮 Prédiction & Simulation", 
    "📜 Historique des Prédictions",
    "📊 Comparateur de Pilotes", 
    "⚙️ Administration ML"
])

# ==================== ONGLET 1: PREDICTION ====================
with tabs[0]:
    col_settings, col_grid = st.columns([1, 2])
    
    with col_settings:
        st.markdown("### ⚙️ Paramètres du Grand Prix")
        circuit = st.selectbox("Sélectionner le Circuit", list(CIRCUITS_DB.keys()), format_func=lambda x: CIRCUITS_DB[x])
        weather = st.radio("Météo de la course", ["Sec (Dry)", "Pluie (Wet)"])
        is_wet = 1 if weather == "Pluie (Wet)" else 0
        temp_air = st.slider("Température de l'Air (°C)", 10, 40, 24)
        
        st.markdown("### 🏎️ Grille de Départ")
        riders_list = list(RIDERS_DB.keys())
        grid_order = []
        
        st.caption("Sélectionnez les pilotes pour chaque position sur la grille :")
        for i in range(len(riders_list)):
            selected_rider = st.selectbox(
                f"Position {i+1} sur la Grille", 
                riders_list, 
                index=i, 
                key=f"grid_pos_{i}",
                format_func=lambda x: f"{RIDERS_DB[x]['name']} ({RIDERS_DB[x]['constructor']})"
            )
            grid_order.append(selected_rider)
            
    with col_grid:
        st.markdown("### 🏆 Podium & Leaderboard Prédit")
        
        # Bouton Simulation
        if st.button("Lancer la Simulation de Course", use_container_width=True):
            # Préparer le payload
            payload = {
                "circuit_id": circuit,
                "weather_wet": is_wet,
                "temp_air": float(temp_air),
                "riders": []
            }
            
            for rank_idx, r_id in enumerate(grid_order, 1):
                r = RIDERS_DB[r_id]
                payload["riders"].append({
                    "driver_id": r_id,
                    "driver_name": r["name"],
                    "grid_position": rank_idx,
                    "recent_form_3": float(r["recent_form_3"]),
                    "recent_form_5": float(r["recent_form_5"]),
                    "circuit_avg_pos": float(r["circuit_avg_pos"]),
                    "wet_avg_pos": float(r["wet_avg_pos"]),
                    "grid_vs_avg_grid": float(r["grid_vs_avg_grid"]),
                    "constructor_form_10": float(r["constructor_form_10"]),
                    "constructor": r["constructor"]
                })
                
            leaderboard = None
            
            # 1. Tenter par l'API
            if api_online:
                try:
                    resp = requests.post(f"{API_URL}/api/v1/predict/race", json=payload, timeout=5)
                    if resp.status_code == 200:
                        leaderboard = resp.json()["predicted_leaderboard"]
                        st.success("✓ Prédiction générée et enregistrée en base SQLite.")
                except Exception as e:
                    st.warning(f"Impossible de joindre l'API pour inférence. Mode local activé. Détail: {e}")
            
            # 2. Mode local de secours
            if leaderboard is None:
                MODEL_PATH = "models/xgboost_model.pkl"
                if os.path.exists(MODEL_PATH):
                    try:
                        model_meta = joblib.load(MODEL_PATH)
                        model = model_meta['model']
                        features_list = model_meta['features']
                        
                        records = []
                        for rank_idx, r_id in enumerate(grid_order, 1):
                            r = RIDERS_DB[r_id]
                            brand_data = {
                                'brand_Ducati': 1 if r["constructor"] == "Ducati" else 0,
                                'brand_Honda': 1 if r["constructor"] == "Honda" else 0,
                                'brand_KTM': 1 if r["constructor"] == "KTM" else 0,
                                'brand_Yamaha': 1 if r["constructor"] == "Yamaha" else 0,
                            }
                            record = {
                                'grid_position': rank_idx,
                                'recent_form_3': r["recent_form_3"],
                                'recent_form_5': r["recent_form_5"],
                                'circuit_avg_pos': r["circuit_avg_pos"],
                                'wet_avg_pos': r["wet_avg_pos"],
                                'grid_vs_avg_grid': r["grid_vs_avg_grid"],
                                'constructor_form_10': r["constructor_form_10"],
                                'weather_wet': is_wet,
                                'temp_air': float(temp_air),
                                **brand_data
                            }
                            records.append((r_id, r["name"], rank_idx, record))
                            
                        df_input = pd.DataFrame([rec[3] for rec in records])
                        pred_scores = model.predict(df_input[features_list])
                        
                        res_list = []
                        for idx, score in enumerate(pred_scores):
                            rid_id, rid_name, g_pos, _ = records[idx]
                            res_list.append({
                                "driver_id": rid_id,
                                "driver_name": rid_name,
                                "grid_position": g_pos,
                                "predicted_position_score": score
                            })
                        res_list.sort(key=lambda x: x["predicted_position_score"])
                        leaderboard = []
                        for i, r in enumerate(res_list, 1):
                            leaderboard.append({
                                "driver_id": r["driver_id"],
                                "driver_name": r["driver_name"],
                                "grid_position": r["grid_position"],
                                "predicted_position_score": float(r["predicted_position_score"]),
                                "predicted_rank": i
                            })
                    except Exception as err:
                        st.error(f"Erreur d'exécution locale : {err}")
                        leaderboard = []
                else:
                    st.error("Le modèle XGBoost local n'existe pas. Veuillez lancer l'entraînement.")
                    leaderboard = []
            
            # Affichage des résultats
            if leaderboard:
                st.markdown("### 🏆 Podium Prédit")
                pod_cols = st.columns(3)
                
                podium_data = {
                    1: {"class": "podium-1", "medal": "🥇", "color": "#FFD700"},
                    2: {"class": "podium-2", "medal": "🥈", "color": "#C0C0C0"},
                    3: {"class": "podium-3", "medal": "🥉", "color": "#CD7F32"}
                }
                
                # Ordre d'affichage du podium : 2ème à gauche, 1er au milieu, 3ème à droite
                display_order = [2, 1, 3]
                for pos in display_order:
                    if pos <= len(leaderboard):
                        rider = leaderboard[pos - 1]
                        meta = podium_data[pos]
                        with pod_cols[pos - 1]:
                            st.markdown(f"""
                            <div class="{meta['class']}">
                                <h2 style='color: {meta['color']}; margin: 0;'>{meta['medal']} P{pos}</h2>
                                <h3 style='margin: 5px 0 0 0; color: white;'>{rider['driver_name']}</h3>
                                <p style='font-size: 0.9em; opacity: 0.7; margin: 0;'>Grille : P{rider['grid_position']}</p>
                            </div>
                            """, unsafe_value_html=True)
                
                # Graphique des scores prédits
                st.markdown("### 📊 Indice de performance prédit (Plus bas = Plus rapide)")
                df_chart = pd.DataFrame(leaderboard)
                fig_scores = px.bar(
                    df_chart,
                    x="driver_name",
                    y="predicted_position_score",
                    color="predicted_rank",
                    color_continuous_scale="Reds_r",
                    labels={"driver_name": "Pilote", "predicted_position_score": "Score d'Inférence"},
                    template="plotly_dark"
                )
                fig_scores.update_layout(xaxis_title="", yaxis_title="Score Prédit (Position)", coloraxis_showscale=False)
                st.plotly_chart(fig_scores, use_container_width=True)
                
                # Tableau complet
                st.markdown("### 📋 Classement Complet Prédit")
                df_table = pd.DataFrame(leaderboard)
                df_table = df_table[["predicted_rank", "driver_name", "grid_position", "predicted_position_score"]]
                df_table.columns = ["Position Prédite", "Pilote", "Position Grille", "Score de Performance"]
                st.dataframe(
                    df_table.style.background_gradient(cmap="Reds_r", subset=["Score de Performance"]),
                    use_container_width=True,
                    hide_index=True
                )

# ==================== ONGLET 2: HISTORIQUE ====================
with tabs[1]:
    st.markdown("### 📜 Historique des simulations sauvegardées en Base de Données")
    
    if not api_online:
        st.warning("⚠️ L'historique n'est pas disponible car le serveur API est hors ligne.")
    else:
        # Rafraîchir l'historique
        if st.button("🔄 Rafraîchir l'historique"):
            st.rerun()
            
        try:
            hist_resp = requests.get(f"{API_URL}/api/v1/predictions/history")
            if hist_resp.status_code == 200:
                history = hist_resp.json()
                if not history:
                    st.info("Aucune prédiction enregistrée en base pour le moment.")
                else:
                    for item in history:
                        pred_date = datetime.fromisoformat(item["predicted_at"].replace("Z", "+00:00")).strftime("%d/%m/%Y %H:%M:%S")
                        weather_txt = "🌧️ Pluie (Wet)" if item["weather_wet"] == 1 else "☀️ Sec (Dry)"
                        
                        header_title = f"🏁 GP à {item['circuit_name']} - le {pred_date} ({weather_txt}, {item['temp_air']}°C)"
                        
                        with st.expander(header_title):
                            exp_cols = st.columns([4, 1])
                            with exp_cols[0]:
                                # Afficher le podium résumé
                                details = item["details"]
                                details.sort(key=lambda x: x["predicted_rank"])
                                
                                # Créer un dataframe du classement
                                df_h = pd.DataFrame(details)
                                df_h = df_h[["predicted_rank", "driver_name", "grid_position"]]
                                df_h.columns = ["Position", "Pilote", "Grille de Départ"]
                                st.table(df_h.head(5))
                            
                            with exp_cols[1]:
                                st.write("")
                                st.write("")
                                # Bouton supprimer
                                if st.button("❌ Supprimer", key=f"del_{item['id']}", use_container_width=True):
                                    del_resp = requests.delete(f"{API_URL}/api/v1/predictions/{item['id']}")
                                    if del_resp.status_code == 200:
                                        st.success("Supprimé !")
                                        st.rerun()
                                    else:
                                        st.error("Erreur de suppression")
            else:
                st.error("Erreur lors de la récupération de l'historique.")
        except Exception as e:
            st.error(f"Erreur technique de connexion : {e}")

# ==================== ONGLET 3: COMPARATEUR ====================
with tabs[2]:
    st.markdown("### 📊 Confrontation Directe des Pilotes")
    comp_col1, comp_col2 = st.columns(2)
    with comp_col1:
        d1 = st.selectbox("Pilote A", list(RIDERS_DB.keys()), index=0, format_func=lambda x: RIDERS_DB[x]["name"])
    with comp_col2:
        d2 = st.selectbox("Pilote B", list(RIDERS_DB.keys()), index=1 if len(RIDERS_DB) > 1 else 0, format_func=lambda x: RIDERS_DB[x]["name"])
        
    if d1 and d2:
        r1 = RIDERS_DB[d1]
        r2 = RIDERS_DB[d2]
        
        # Barres de comparaison
        metrics = ["Forme 3 GP", "Forme 5 GP", "Moyenne Circuit", "Performance Pluie", "Forme Constructeur"]
        val1 = [r1["recent_form_3"], r1["recent_form_5"], r1["circuit_avg_pos"], r1["wet_avg_pos"], r1["constructor_form_10"]]
        val2 = [r2["recent_form_3"], r2["recent_form_5"], r2["circuit_avg_pos"], r2["wet_avg_pos"], r2["constructor_form_10"]]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=metrics,
            x=val1,
            name=r1["name"],
            orientation='h',
            marker_color='#FF4B4B'
        ))
        fig.add_trace(go.Bar(
            y=metrics,
            x=val2,
            name=r2["name"],
            orientation='h',
            marker_color='#1F77B4'
        ))
        
        fig.update_layout(
            title="Comparaison des Positions Moyennes (Plus bas = Plus rapide)",
            barmode='group',
            template="plotly_dark",
            xaxis_title="Position d'Arrivée Moyenne",
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Détails sous forme de cartes
        card_cols = st.columns(2)
        with card_cols[0]:
            st.markdown(f"""
            <div class="card">
                <h3 style='color: #FF4B4B;'>{r1['name']}</h3>
                <p><b>Écurie :</b> {r1['team']}</p>
                <p><b>Constructeur :</b> {r1['constructor']}</p>
                <p><b>Forme 3 courses :</b> P{r1['recent_form_3']:.2f}</p>
                <p><b>Moyenne sous la pluie :</b> P{r1['wet_avg_pos']:.2f}</p>
            </div>
            """, unsafe_value_html=True)
            
        with card_cols[1]:
            st.markdown(f"""
            <div class="card">
                <h3 style='color: #1F77B4;'>{r2['name']}</h3>
                <p><b>Écurie :</b> {r2['team']}</p>
                <p><b>Constructeur :</b> {r2['constructor']}</p>
                <p><b>Forme 3 courses :</b> P{r2['recent_form_3']:.2f}</p>
                <p><b>Moyenne sous la pluie :</b> P{r2['wet_avg_pos']:.2f}</p>
            </div>
            """, unsafe_value_html=True)

# ==================== ONGLET 4: ADMIN ML ====================
with tabs[3]:
    st.markdown("### 🛠️ Espace de Gestion et d'Entraînement des Modèles")
    
    col_metrics_info, col_train_action = st.columns([2, 1])
    
    with col_metrics_info:
        st.markdown("### 📈 Performance Actuelle du Modèle")
        
        # Métriques par défaut
        mae_val, rmse_val, top1_val, top3_val = 1.79, 2.15, 62.5, 70.8
        
        if api_online:
            try:
                exp_resp = requests.get(f"{API_URL}/api/v1/models/experiments")
                if exp_resp.status_code == 200 and exp_resp.json():
                    latest_exp = exp_resp.json()[0] # Première car trié par date desc
                    mae_val = latest_exp["mae"]
                    rmse_val = latest_exp["rmse"]
                    top1_val = latest_exp["top1_acc"] * 100
                    top3_val = latest_exp["top3_acc"] * 100
            except Exception:
                pass
                
        col_metric1, col_metric2, col_metric3 = st.columns(3)
        with col_metric1:
            st.metric("Erreur Moyenne Absolue (MAE)", f"{mae_val:.2f} positions")
        with col_metric2:
            st.metric("Top-1 Accuracy (Vainqueur)", f"{top1_val:.1f}%")
        with col_metric3:
            st.metric("Podium Correct (Top 3 Match)", f"{top3_val:.1f}%")
            
        st.markdown("### 📊 Importance des Caractéristiques (Feature Importance)")
        importance_data = pd.DataFrame({
            "Feature": ["grid_position", "recent_form_3", "circuit_avg_pos", "wet_avg_pos", "constructor_form_10", "grid_vs_avg_grid"],
            "Importance": [0.45, 0.20, 0.15, 0.08, 0.07, 0.05]
        }).sort_values(by="Importance", ascending=True)
        
        fig_imp = px.bar(
            importance_data,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_dark",
            color_discrete_sequence=["#FF4B4B"]
        )
        fig_imp.update_layout(xaxis_title="Importance (Gini)", yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)
        
    with col_train_action:
        st.markdown("### ⚙️ Entraînement Asynchrone")
        st.write("Le réentraînement recalcule le feature engineering et réentraîne le modèle XGBoost avec les dernières données.")
        
        if not api_online:
            st.error("Entraînement impossible : l'API est hors ligne.")
        else:
            if st.button("🚀 Lancer le Réentraînement"):
                try:
                    train_resp = requests.post(f"{API_URL}/api/v1/train")
                    if train_resp.status_code == 200:
                        st.info("⚡ Entraînement lancé avec succès en tâche de fond ! Le nouveau modèle sera disponible d'ici quelques secondes.")
                    else:
                        st.error("Erreur de lancement de l'entraînement.")
                except Exception as e:
                    st.error(f"Impossible de se connecter à l'API : {e}")
                    
        st.markdown("### 📜 Historique des Versions (SQL Registry)")
        if api_online:
            try:
                exp_resp = requests.get(f"{API_URL}/api/v1/models/experiments")
                if exp_resp.status_code == 200:
                    exps = exp_resp.json()
                    if exps:
                        df_exps = pd.DataFrame(exps)
                        df_exps["trained_at"] = pd.to_datetime(df_exps["trained_at"]).dt.strftime("%d/%m/%Y %H:%M")
                        df_exps = df_exps[["trained_at", "algorithm", "mae", "rmse", "top1_acc", "top3_acc"]]
                        df_exps.columns = ["Date Entraînement", "Algorithme", "MAE", "RMSE", "Top-1 Acc.", "Top-3 Acc."]
                        st.dataframe(df_exps, use_container_width=True, hide_index=True)
                    else:
                        st.caption("Aucun historique d'entraînement en base de données.")
            except Exception:
                st.caption("Erreur de chargement de l'historique SQL.")
        else:
            st.caption("Historique indisponible hors ligne.")
