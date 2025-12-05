from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np
from typing import List, Optional, Dict, Any
import logging
from datetime import datetime
import os
import json
from model_pipeline import load_data, prepare_data, train_model, evaluate_model, save_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="API de Prédiction de Churn Client",
    description="API pour prédire la probabilité de départ des clients et réentraîner le modèle",
    version="1.0.0"
)

class ClientData(BaseModel):
    State: str
    Account_length: int
    Area_code: int
    International_plan: str
    Voice_mail_plan: str
    Number_vmail_messages: int
    Total_day_minutes: float
    Total_day_calls: int
    Total_day_charge: float
    Total_eve_minutes: float
    Total_eve_calls: int
    Total_eve_charge: float
    Total_night_minutes: float
    Total_night_calls: int
    Total_night_charge: float
    Total_intl_minutes: float
    Total_intl_calls: int
    Total_intl_charge: float
    Customer_service_calls: int

class RetrainRequest(BaseModel):
    train_data_path: str = "churn-bigml-80.csv"
    test_data_path: str = "churn-bigml-20.csv"
    model_type: str = "xgboost"
    optimize: bool = False
    n_trials: int = 50
    save_model: bool = True

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    churn_status: str
    timestamp: str

class RetrainResponse(BaseModel):
    status: str
    message: str
    metrics: Optional[Dict[str, float]] = None
    model_path: Optional[str] = None
    timestamp: str

# Global variables for model and preprocessing objects
model = None
scaler = None
encoder_state = None
encoder_area = None
feature_names = None

def load_artifacts():
    global model, scaler, encoder_state, encoder_area, feature_names
    try:
        # Load all artifacts saved by your training pipeline
        with open("XGBoost.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("encoder_state.pkl", "rb") as f:
            encoder_state = pickle.load(f)
        with open("encoder_area.pkl", "rb") as f:
            encoder_area = pickle.load(f)
        
        # Try to load feature names if available
        try:
            with open("feature_names.pkl", "rb") as f:
                feature_names = pickle.load(f)
        except:
            feature_names = None
        
        logger.info("✅ All artifacts loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error loading artifacts: {str(e)}")
        return False

@app.on_event("startup")
async def startup_event():
    logger.info("Démarrage de l'application FastAPI...")
    if load_artifacts():
        logger.info("✅ Modèle et préprocesseurs chargés avec succès")
    else:
        logger.warning("❌ Échec du chargement des artefacts")

@app.get("/")
async def root():
    return {"message": "API Churn Prediction", "status": "active"}

@app.get("/health")
async def health_check():
    model_status = "loaded" if model is not None else "not loaded"
    scaler_status = "loaded" if scaler is not None else "not loaded"
    return {
        "status": "healthy", 
        "model_status": model_status,
        "scaler_status": scaler_status,
        "encoder_state_status": "loaded" if encoder_state is not None else "not loaded",
        "encoder_area_status": "loaded" if encoder_area is not None else "not loaded"
    }

def preprocess_input(data: dict):
    """Apply the same preprocessing as in the training pipeline"""
    
    # Create DataFrame
    df = pd.DataFrame([data])
    
    # Rename columns to match training data format
    column_mapping = {
        'Account_length': 'Account length',
        'Area_code': 'Area code', 
        'International_plan': 'International plan',
        'Voice_mail_plan': 'Voice mail plan',
        'Number_vmail_messages': 'Number vmail messages',
        'Total_day_minutes': 'Total day minutes',
        'Total_day_calls': 'Total day calls',
        'Total_day_charge': 'Total day charge',
        'Total_eve_minutes': 'Total eve minutes',
        'Total_eve_calls': 'Total eve calls',
        'Total_eve_charge': 'Total eve charge',
        'Total_night_minutes': 'Total night minutes',
        'Total_night_calls': 'Total night calls',
        'Total_night_charge': 'Total night charge',
        'Total_intl_minutes': 'Total intl minutes',
        'Total_intl_calls': 'Total intl calls',
        'Total_intl_charge': 'Total intl charge',
        'Customer_service_calls': 'Customer service calls'
    }
    df = df.rename(columns=column_mapping)
    
    # 1. Binary encoding
    df["International plan"] = df["International plan"].map({"No": 0, "Yes": 1})
    df["Voice mail plan"] = df["Voice mail plan"].map({"No": 0, "Yes": 1})
    
    # 2. One-hot encoding for state and area code
    state_encoded = encoder_state.transform(df[["State"]])
    area_encoded = encoder_area.transform(df[["Area code"]])
    
    state_encoded_df = pd.DataFrame(
        state_encoded, 
        columns=encoder_state.get_feature_names_out(["State"])
    )
    area_encoded_df = pd.DataFrame(
        area_encoded, 
        columns=encoder_area.get_feature_names_out(["Area code"])
    )
    
    # 3. Combine features
    df = df.drop(["State", "Area code"], axis=1)
    df = pd.concat([df, state_encoded_df, area_encoded_df], axis=1)
    
    # 4. Feature engineering (same as in prepare_data)
    df["Total calls"] = (
        df["Total day calls"] + 
        df["Total eve calls"] + 
        df["Total night calls"] + 
        df["Total intl calls"]
    )
    df["Total charge"] = (
        df["Total day charge"] + 
        df["Total eve charge"] + 
        df["Total night charge"] + 
        df["Total intl charge"]
    )
    df["CScalls Rate"] = df["Customer service calls"] / df["Account length"]
    
    # 5. Drop correlated columns (same as in training)
    correlated_columns = [
        "Total day minutes", "Total eve minutes", "Total night minutes", 
        "Total intl minutes", "Voice mail plan"
    ]
    df = df.drop([col for col in correlated_columns if col in df.columns], axis=1)
    
    # 6. Reorder columns to match training data if feature names are available
    if feature_names is not None:
        # Add missing columns with 0 values
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        # Reorder columns to match training
        df = df[feature_names]
    
    return df

@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(client_data: ClientData):
    if model is None or scaler is None:
        raise HTTPException(503, detail="Modèle ou préprocesseurs non chargés")
    
    try:
        # Convert to dict and preprocess
        input_dict = client_data.dict()
        processed_df = preprocess_input(input_dict)
        
        # Scale features
        scaled_features = scaler.transform(processed_df)
        
        # Make prediction
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            churn_status="Churn" if prediction == 1 else "No Churn",
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Erreur prédiction: {str(e)}")
        raise HTTPException(500, detail=f"Erreur de prédiction: {str(e)}")

def retrain_model_task(train_data_path: str, test_data_path: str, model_type: str, 
                      optimize: bool, n_trials: int, save_model_flag: bool):
    """Background task for model retraining"""
    global model, scaler, encoder_state, encoder_area, feature_names
    
    try:
        logger.info(f"🚀 Début du réentraînement du modèle...")
        
        # Check if data files exist
        if not os.path.exists(train_data_path):
            raise FileNotFoundError(f"Fichier d'entraînement introuvable: {train_data_path}")
        if not os.path.exists(test_data_path):
            raise FileNotFoundError(f"Fichier de test introuvable: {test_data_path}")
        
        # Load and prepare data
        train_df, test_df = load_data(train_data_path, test_data_path)
        prepared_data = prepare_data(train_df, test_df)
        
        # Train model
        new_model = train_model(
            prepared_data["X_train_scaled"],
            prepared_data["y_train"],
            model_type=model_type,
            optimize=optimize,
            n_trials=n_trials
        )
        
        # Evaluate model
        metrics = evaluate_model(
            new_model,
            prepared_data["X_test_scaled"],
            prepared_data["y_test"],
            f"Modèle {model_type} réentraîné"
        )
        
        # Save model and artifacts if requested
        if save_model_flag:
            save_model(
                model=new_model,
                scaler=prepared_data["scaler"],
                encoder_state=prepared_data["encoder_state"],
                encoder_area=prepared_data["encoder_area"],
                model_path="XGBoost.pkl",
                scaler_path="scaler.pkl",
                encoder_state_path="encoder_state.pkl",
                encoder_area_path="encoder_area.pkl"
            )
            
            # Save feature names
            with open("feature_names.pkl", "wb") as f:
                pickle.dump(prepared_data["feature_names"], f)
            
            # Reload artifacts
            load_artifacts()
            
            logger.info("✅ Modèle réentraîné et artefacts mis à jour")
        
        # Save training results to file for retrieval
        results = {
            "status": "success",
            "message": "Modèle réentraîné avec succès",
            "metrics": {
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "log_loss": metrics["log_loss"],
                "cohen_kappa": metrics["cohen_kappa"],
                "mcc": metrics["mcc"]
            },
            "model_path": "XGBoost.pkl" if save_model_flag else None,
            "timestamp": datetime.now().isoformat()
        }
        
        with open("retrain_results.json", "w") as f:
            json.dump(results, f)
            
        logger.info("✅ Réentraînement terminé avec succès")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du réentraînement: {str(e)}")
        
        # Save error results
        error_results = {
            "status": "error",
            "message": f"Erreur lors du réentraînement: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }
        
        with open("retrain_results.json", "w") as f:
            json.dump(error_results, f)

@app.post("/retrain", response_model=RetrainResponse)
async def retrain_model(
    background_tasks: BackgroundTasks,
    retrain_request: RetrainRequest
):
    """
    Réentraîner le modèle avec de nouvelles données
    """
    try:
        # Start retraining in background
        background_tasks.add_task(
            retrain_model_task,
            retrain_request.train_data_path,
            retrain_request.test_data_path,
            retrain_request.model_type,
            retrain_request.optimize,
            retrain_request.n_trials,
            retrain_request.save_model
        )
        
        return RetrainResponse(
            status="started",
            message="Réentraînement du modèle démarré en arrière-plan",
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Erreur lors du démarrage du réentraînement: {str(e)}")
        raise HTTPException(500, detail=f"Erreur lors du démarrage du réentraînement: {str(e)}")

@app.get("/retrain/status")
async def get_retrain_status():
    """
    Obtenir le statut du dernier réentraînement
    """
    try:
        if os.path.exists("retrain_results.json"):
            with open("retrain_results.json", "r") as f:
                results = json.load(f)
            return results
        else:
            return {
                "status": "unknown",
                "message": "Aucun réentraînement effectué récemment",
                "timestamp": datetime.now().isoformat()
            }
    except Exception as e:
        raise HTTPException(500, detail=f"Erreur lors de la récupération du statut: {str(e)}")

@app.post("/retrain/sync", response_model=RetrainResponse)
async def retrain_model_sync(retrain_request: RetrainRequest):
    """
    Réentraîner le modèle de façon synchrone (attendre la fin)
    """
    try:
        logger.info("🚀 Début du réentraînement synchrone...")
        
        # Check if data files exist
        if not os.path.exists(retrain_request.train_data_path):
            raise HTTPException(400, detail=f"Fichier d'entraînement introuvable: {retrain_request.train_data_path}")
        if not os.path.exists(retrain_request.test_data_path):
            raise HTTPException(400, detail=f"Fichier de test introuvable: {retrain_request.test_data_path}")
        
        # Load and prepare data
        train_df, test_df = load_data(retrain_request.train_data_path, retrain_request.test_data_path)
        prepared_data = prepare_data(train_df, test_df)
        
        # Train model
        new_model = train_model(
            prepared_data["X_train_scaled"],
            prepared_data["y_train"],
            model_type=retrain_request.model_type,
            optimize=retrain_request.optimize,
            n_trials=retrain_request.n_trials
        )
        
        # Evaluate model
        metrics = evaluate_model(
            new_model,
            prepared_data["X_test_scaled"],
            prepared_data["y_test"],
            f"Modèle {retrain_request.model_type} réentraîné"
        )
        
        # Save model and artifacts if requested
        model_path = None
        if retrain_request.save_model:
            save_model(
                model=new_model,
                scaler=prepared_data["scaler"],
                encoder_state=prepared_data["encoder_state"],
                encoder_area=prepared_data["encoder_area"],
                model_path="XGBoost.pkl",
                scaler_path="scaler.pkl",
                encoder_state_path="encoder_state.pkl",
                encoder_area_path="encoder_area.pkl"
            )
            
            # Save feature names
            with open("feature_names.pkl", "wb") as f:
                pickle.dump(prepared_data["feature_names"], f)
            
            # Reload artifacts
            load_artifacts()
            
            model_path = "XGBoost.pkl"
            logger.info("✅ Modèle réentraîné et artefacts mis à jour")
        
        return RetrainResponse(
            status="success",
            message="Modèle réentraîné avec succès",
            metrics={
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "log_loss": metrics["log_loss"],
                "cohen_kappa": metrics["cohen_kappa"],
                "mcc": metrics["mcc"]
            },
            model_path=model_path,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du réentraînement synchrone: {str(e)}")
        raise HTTPException(500, detail=f"Erreur lors du réentraînement: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
