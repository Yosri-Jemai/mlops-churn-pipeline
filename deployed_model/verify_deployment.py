from model_pipeline import ChurnPipeline
import joblib

# Charger le modèle pour vérification
artifacts = joblib.load('XGBoost.pkl')
print('Modèle déployé avec succès!')
print('Contenu:', list(artifacts.keys()))
