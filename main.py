#!/usr/bin/env python3
"""
Pipeline de prédiction de churn avec intégration MLflow
Script principal pour exécuter le pipeline ML
"""

import argparse
import os
import sys
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from datetime import datetime
from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# ============================
# NEW: Elasticsearch logger setup
# ============================
from elasticsearch import Elasticsearch
import json
import socket

def setup_logger(es_host="elasticsearch", es_port=9200, index="mlflow-metrics"):
    """
    Setup a simple logger that sends logs to Elasticsearch
    """
    es = Elasticsearch([{"host": es_host, "port": es_port, "scheme": "http"}])

    hostname = socket.gethostname()

    class Logger:
        def info(self, msg: dict):
            doc = {
                "level": "INFO",
                "host": hostname,
                "timestamp": datetime.now(),
                **msg,
            }
            es.index(index=index, body=doc)

        def error(self, msg: dict):
            doc = {
                "level": "ERROR",
                "host": hostname,
                "timestamp": datetime.now(),
                **msg,
            }
            es.index(index=index, body=doc)

    return Logger()
# ============================


def setup_mlflow():
    """Configurer MLflow pour le suivi des expériences"""

    # Définir l'URI de tracking (local par défaut)
    tracking_uri = "http://127.0.0.1:5000"

    # Essayer de se connecter au serveur MLflow
    try:
        mlflow.set_tracking_uri(tracking_uri)
        print(f"MLflow tracking URI configuré: {tracking_uri}")

        # Vérifier la connexion
        mlflow_client = mlflow.tracking.MlflowClient()
        print("✅ Connexion à MLflow établie avec succès!")

    except Exception as e:
        print(f"⚠️  Impossible de se connecter au serveur MLflow: {e}")
        print("Création d'un stockage local...")
        mlflow.set_tracking_uri("file://./mlruns")

    # Définir le nom de l'expérience
    experiment_name = "Churn_Prediction_Project"
    mlflow.set_experiment(experiment_name)

    return experiment_name


def main():
    """
    Fonction principale pour exécuter le pipeline ML
    avec intégration complète MLflow
    """

    # Configuration MLflow
    experiment_name = setup_mlflow()

    # ============================
    # NEW: Setup Elasticsearch logger
    # ============================
    logger = setup_logger(es_host="elasticsearch", es_port=9200, index="mlflow-metrics")
    logger.info({"event": "pipeline_start", "experiment": experiment_name})
    # ============================

    parser = argparse.ArgumentParser(
        description="Pipeline de prédiction de churn avec MLflow"
    )

    # Arguments pour les chemins de fichiers
    parser.add_argument(
        "--train",
        type=str,
        default="churn-bigml-80.csv",
        help="Chemin vers le fichier d'entraînement",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="churn-bigml-20.csv",
        help="Chemin vers le fichier de test",
    )

    # Arguments pour les étapes séparées
    parser.add_argument(
        "--load", action="store_true", help="Charger uniquement les données"
    )
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train_model", action="store_true", help="Entraîner le modèle"
    )
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle")
    parser.add_argument(
        "--save", type=str, default="XGBoost.pkl", help="Nom du fichier de sauvegarde"
    )
    parser.add_argument("--load_model", type=str, help="Charger un modèle existant")
    parser.add_argument(
        "--optimize", action="store_true", help="Optimiser les hyperparamètres"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="xgboost",
        choices=["xgboost", "random_forest"],
        help="Type de modèle à utiliser (xgboost ou random_forest)",
    )
    parser.add_argument(
        "--run_name", type=str, help="Nom personnalisé pour la run MLflow"
    )
    parser.add_argument(
        "--tags", type=str, help="Tags pour MLflow au format 'tag1:value1,tag2:value2'"
    )

    args = parser.parse_args()

    # Variables pour stocker les données entre les étapes
    prepared_data = None
    trained_model = None

    # Démarrer une run MLflow
    run_name = (
        args.run_name or f"{args.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    with mlflow.start_run(run_name=run_name) as run:
        print("=" * 70)
        print("🚀 DÉMARRAGE DU PIPELINE ML - SUIVI MLFLOW ACTIVÉ")
        print("=" * 70)
        print(f"📊 Expérience: {experiment_name}")
        print(f"🏃 Run: {run_name}")
        print(f"🔧 Modèle: {args.model_type.upper()}")
        print(f"🎯 Optimisation: {'Activée' if args.optimize else 'Désactivée'}")
        print("=" * 70)
        
        # Log run information
        mlflow.log_param("run_id", run.info.run_id)
        mlflow.log_param("experiment_id", run.info.experiment_id)
        mlflow.log_param("full_command", " ".join(sys.argv))
        
        # Parse and log tags if provided
        if args.tags:
            try:
                tags = dict(item.split(":") for item in args.tags.split(","))
                for key, value in tags.items():
                    mlflow.set_tag(key.strip(), value.strip())
                print(f"🏷️  Tags ajoutés: {tags}")
            except:
                print("⚠️  Format de tags invalide. Utilisez 'tag1:value1,tag2:value2'")
        
        # Étape 1: Chargement du modèle existant
        if args.load_model:
            print("\n" + "=" * 60)
            print("📂 CHARGEMENT DU MODÈLE EXISTANT")
            print("=" * 60)
            try:
                model, scaler, encoder_state, encoder_area = load_model(
                    args.load_model, "scaler.pkl", "encoder_state.pkl", "encoder_area.pkl"
                )
                print(f"✅ Modèle chargé depuis: {args.load_model}")
                
                mlflow.set_tag("model_loaded", True)
                mlflow.log_param("loaded_model_path", args.load_model)
                
                # Pour l'évaluation, nous avons besoin de données de test
                if args.evaluate and args.train and args.test:
                    print("Chargement des données pour l'évaluation...")
                    train_df, test_df = load_data(args.train, args.test)
                    prepared_data = prepare_data(train_df, test_df)
                    
                    print("\n" + "=" * 50)
                    print("📈 ÉVALUATION DU MODÈLE CHARGÉ")
                    print("=" * 50)
                    
                    evaluate_model(
                        model,
                        prepared_data["X_test_scaled"],
                        prepared_data["y_test"],
                        "Modèle chargé",
                    )
                    mlflow.set_tag("evaluation_completed", True)
                
                return
            
            except Exception as e:
                print(f"❌ Erreur lors du chargement du modèle: {e}")
                mlflow.set_tag("error", f"load_model_failed: {str(e)}")
                return
        
        # Étape 2: Chargement des données
        if args.load:
            print("\n" + "=" * 60)
            print("📊 CHARGEMENT DES DONNÉES")
            print("=" * 60)
            
            if not args.train or not args.test:
                print("❌ ERREUR: --train et --test sont requis pour --load")
                mlflow.set_tag("error", "missing_train_test_args")
                return
            
            if not os.path.exists(args.train):
                print(f"❌ ERREUR: Fichier d'entraînement introuvable: {args.train}")
                mlflow.set_tag("error", f"train_file_not_found: {args.train}")
                return
            
            if not os.path.exists(args.test):
                print(f"❌ ERREUR: Fichier de test introuvable: {args.test}")
                mlflow.set_tag("error", f"test_file_not_found: {args.test}")
                return
            
            try:
                train_df, test_df = load_data(args.train, args.test)
                mlflow.log_param("train_file", args.train)
                mlflow.log_param("test_file", args.test)
                mlflow.set_tag("data_loaded", True)
                print("✅ Données chargées avec succès!")
            
            except Exception as e:
                print(f"❌ Erreur lors du chargement des données: {e}")
                mlflow.set_tag("error", f"load_data_failed: {str(e)}")
                return
        
        # Étape 3: Préparation des données
        if args.prepare:
            print("\n" + "=" * 60)
            print("🔧 PRÉPARATION DES DONNÉES")
            print("=" * 60)
            
            try:
                if "train_df" not in locals() or "test_df" not in locals():
                    train_df, test_df = load_data(args.train, args.test)
                
                prepared_data = prepare_data(train_df, test_df)
                mlflow.set_tag("data_prepared", True)
                print("✅ Données préparées avec succès!")
            
            except Exception as e:
                print(f"❌ Erreur lors de la préparation: {e}")
                mlflow.set_tag("error", f"prepare_data_failed: {str(e)}")
                return
        
        # Étape 4: Entraînement du modèle
        if args.train_model:
            print("\n" + "=" * 60)
            print("🏋️‍♂️ ENTRAÎNEMENT DU MODÈLE")
            print("=" * 60)
            
            if prepared_data is None:
                print("❌ ERREUR: Les données doivent être préparées d'abord (utilisez --prepare)")
                mlflow.set_tag("error", "data_not_prepared")
                return
            
            try:
                trained_model = train_model(
                    prepared_data["X_train_scaled"],
                    prepared_data["y_train"],
                    model_type=args.model_type,
                    optimize=args.optimize,
                )
                mlflow.set_tag("model_trained", True)
                mlflow.set_tag("model_type", args.model_type)
                print(f"✅ Modèle {args.model_type.upper()} entraîné avec succès!")
            
            except Exception as e:
                print(f"❌ Erreur lors de l'entraînement: {e}")
                mlflow.set_tag("error", f"train_model_failed: {str(e)}")
                return
        
        # Étape 5: Évaluation du modèle
        if args.evaluate:
            print("\n" + "=" * 60)
            print("📈 ÉVALUATION DU MODÈLE")
            print("=" * 60)
            
            if trained_model is None:
                print("❌ ERREUR: Aucun modèle disponible pour l'évaluation")
                mlflow.set_tag("error", "no_model_for_evaluation")
                return
            
            if prepared_data is None:
                print("❌ ERREUR: Les données de test doivent être préparées d'abord (utilisez --prepare)")
                mlflow.set_tag("error", "test_data_not_prepared")
                return
            
            print("\n" + "=" * 50)
            print(f"📊 ÉVALUATION {args.model_type.upper()}")
            print("=" * 50)
            
            try:
                evaluation_results = evaluate_model(
                    trained_model,
                    prepared_data["X_test_scaled"],
                    prepared_data["y_test"],
                    args.model_type.upper(),
                )
                mlflow.set_tag("evaluated", True)
                
                # Log du succès de l'évaluation
                if evaluation_results["accuracy"] > 0.8:
                    mlflow.set_tag("performance", "excellent")
                elif evaluation_results["accuracy"] > 0.7:
                    mlflow.set_tag("performance", "good")
                else:
                    mlflow.set_tag("performance", "needs_improvement")
            
            except Exception as e:
                print(f"❌ Erreur lors de l'évaluation: {e}")
                mlflow.set_tag("error", f"evaluate_model_failed: {str(e)}")
                return
        
        # Étape 6: Sauvegarde du modèle
        if args.save and trained_model is not None and prepared_data is not None:
            print("\n" + "=" * 60)
            print("💾 SAUVEGARDE DU MODÈLE")
            print("=" * 60)
            
            try:
                save_model(
                    model=trained_model,
                    scaler=prepared_data["scaler"],
                    encoder_state=prepared_data["encoder_state"],
                    encoder_area=prepared_data["encoder_area"],
                    model_path=args.save,
                    scaler_path="scaler.pkl",
                    encoder_state_path="encoder_state.pkl",
                    encoder_area_path="encoder_area.pkl",
                )
                mlflow.set_tag("model_saved", True)
                mlflow.log_param("saved_model_path", args.save)
                print(f"✅ Modèle sauvegardé: {args.save}")
            
            except Exception as e:
                print(f"❌ Erreur lors de la sauvegarde: {e}")
                mlflow.set_tag("error", f"save_model_failed: {str(e)}")
        
        # Mode automatique: exécution complète si aucun argument d'étape n'est spécifié
        if not any(
            [args.load, args.prepare, args.train_model, args.evaluate, args.load_model]
        ):
            print("\n" + "=" * 60)
            print("🤖 EXÉCUTION AUTOMATIQUE COMPLÈTE")
            print("=" * 60)
            
            if not args.train or not args.test:
                print("❌ ERREUR: --train et --test sont requis pour l'exécution automatique")
                mlflow.set_tag("error", "missing_train_test_auto")
                return
            
            try:
                # Chargement des données
                train_df, test_df = load_data(args.train, args.test)
                mlflow.set_tag("auto_mode", True)
                
                # Préparation des données
                prepared_data = prepare_data(train_df, test_df)
                
                # Entraînement
                trained_model = train_model(
                    prepared_data["X_train_scaled"],
                    prepared_data["y_train"],
                    model_type=args.model_type,
                    optimize=args.optimize,
                )
                
                # Évaluation
                print("\n" + "=" * 50)
                print(f"📊 ÉVALUATION {args.model_type.upper()}")
                print("=" * 50)
                
                evaluate_model(
                    trained_model,
                    prepared_data["X_test_scaled"],
                    prepared_data["y_test"],
                    args.model_type.upper(),
                )
                
                # Sauvegarde
                save_model(
                    model=trained_model,
                    scaler=prepared_data["scaler"],
                    encoder_state=prepared_data["encoder_state"],
                    encoder_area=prepared_data["encoder_area"],
                    model_path=args.save,
                    scaler_path="scaler.pkl",
                    encoder_state_path="encoder_state.pkl",
                    encoder_area_path="encoder_area.pkl",
                )
                
                mlflow.set_tag("pipeline_completed", True)
                print("\n" + "=" * 70)
                print("✅ PIPELINE COMPLET TERMINÉ AVEC SUCCÈS!")
                print(f"📊 Consultez les résultats sur l'interface MLflow")
                print(f"🌐 http://localhost:5000")
                print("=" * 70)
            
            except Exception as e:
                print(f"❌ Erreur lors de l'exécution automatique: {e}")
                mlflow.set_tag("error", f"auto_pipeline_failed: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # Fin de la run MLflow
        print("\n" + "=" * 70)
        print("🏁 FIN DU PIPELINE")
        print("=" * 70)
        print(f"📋 Run MLflow: {run.info.run_id}")
        print(f"📊 Expérience: {experiment_name}")
        print(f"🔗 Interface MLflow: http://localhost:5000")
        print("=" * 70)

        # ============================
        # NEW: Log pipeline end in Elasticsearch
        logger.info({
            "event": "pipeline_end",
            "run_id": run.info.run_id,
            "status": "completed"
        })
        # ============================


if __name__ == "__main__":
    main()
