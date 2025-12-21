"""
Configuration MLflow pour le projet de prédiction de churn
"""

import mlflow
import os
from datetime import datetime


class MLflowConfig:
    """Classe de configuration MLflow"""
    
    def __init__(self, experiment_name="Churn_Prediction"):
        self.experiment_name = experiment_name
        self.setup()
    
    def setup(self):
        """Configurer MLflow"""
        
        # Configuration du backend
        backend_store = os.getenv("MLFLOW_BACKEND_STORE", "local")
        
        if backend_store == "sqlite":
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            print("✅ MLflow configuré avec backend SQLite")
        elif backend_store == "remote":
            remote_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
            mlflow.set_tracking_uri(remote_uri)
            print(f"✅ MLflow configuré avec URI distant: {remote_uri}")
        else:
            # Local file system
            mlflow.set_tracking_uri("file://./mlruns")
            print("✅ MLflow configuré avec stockage local")
        
        # Définir ou créer l'expérience
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(self.experiment_name)
                print(f"✅ Expérience créée: {self.experiment_name} (ID: {experiment_id})")
            else:
                print(f"✅ Expérience existante: {self.experiment_name} (ID: {experiment.experiment_id})")
            
            mlflow.set_experiment(self.experiment_name)
        
        except Exception as e:
            print(f"⚠️  Erreur de configuration MLflow: {e}")
            print("📝 Utilisation du stockage local par défaut")
            mlflow.set_tracking_uri("file://./mlruns")
            mlflow.set_experiment(self.experiment_name)
    
    def create_run_name(self, model_type, optimize=False):
        """Créer un nom de run significatif"""
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        opt_tag = "_opt" if optimize else ""
        return f"{model_type}{opt_tag}_{timestamp}"
    
    def get_artifact_path(self):
        """Obtenir le chemin des artefacts"""
        return "./mlruns"


# Singleton instance
mlflow_config = MLflowConfig()
