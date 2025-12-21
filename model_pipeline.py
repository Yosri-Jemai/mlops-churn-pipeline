"""
Model Pipeline for Churn Prediction
Module contenant les fonctions modularisées pour le pipeline ML
avec intégration MLflow
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    log_loss,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve
)
from sklearn.model_selection import cross_val_score
from imblearn.combine import SMOTEENN
from scipy.stats import zscore
import optuna
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.models import infer_signature
import json
import warnings
warnings.filterwarnings('ignore')

def load_data(train_path="churn-bigml-80.csv", test_path="churn-bigml-20.csv"):
    """
    Charger uniquement les données brutes (sans prétraitement).

    Args:
        train_path (str): Chemin vers le fichier CSV d'entraînement
        test_path (str): Chemin vers le fichier CSV de test

    Returns:
        tuple: (train_df, test_df)
    """
    print("Chargement des données brutes...")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"Données chargées: {train_df.shape[0]} échantillons d'entraînement, {test_df.shape[0]} échantillons de test.\n")
    
    # Log data information to MLflow
    mlflow.log_param("train_samples", train_df.shape[0])
    mlflow.log_param("test_samples", test_df.shape[0])
    mlflow.log_param("train_features", train_df.shape[1])
    
    return train_df, test_df


def prepare_data(train_df, test_df):
    """
    Prétraiter les données pour le pipeline ML.

    Args:
        train_df (DataFrame): Données d'entraînement brutes
        test_df (DataFrame): Données de test brutes

    Returns:
        dict: Dictionnaire contenant les données préparées et objets utiles
    """
    print("Prétraitement des données...")

    X_train = train_df.copy()
    X_test = test_df.copy()

    # Log preprocessing steps
    mlflow.log_param("preprocessing", "standard_pipeline")
    mlflow.log_param("binary_encoding", True)
    mlflow.log_param("onehot_encoding", True)
    mlflow.log_param("outlier_removal", True)
    mlflow.log_param("smoteenn", True)

    # Conversion Churn
    X_train["Churn"] = X_train["Churn"].astype(int)
    X_test["Churn"] = X_test["Churn"].astype(int)

    # Encodage binaire
    X_train["International plan"] = X_train["International plan"].map(
        {"No": 0, "Yes": 1}
    )
    X_test["International plan"] = X_test["International plan"].map({"No": 0, "Yes": 1})
    X_train["Voice mail plan"] = X_train["Voice mail plan"].map({"No": 0, "Yes": 1})
    X_test["Voice mail plan"] = X_test["Voice mail plan"].map({"No": 0, "Yes": 1})

    # One-hot encoding
    encoder_state = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_area = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    encoded_states_train = encoder_state.fit_transform(X_train[["State"]])
    encoded_states_test = encoder_state.transform(X_test[["State"]])
    encoded_states_df_train = pd.DataFrame(
        encoded_states_train, columns=encoder_state.get_feature_names_out(["State"])
    )
    encoded_states_df_test = pd.DataFrame(
        encoded_states_test, columns=encoder_state.get_feature_names_out(["State"])
    )

    encoded_area_train = encoder_area.fit_transform(X_train[["Area code"]])
    encoded_area_test = encoder_area.transform(X_test[["Area code"]])
    encoded_area_df_train = pd.DataFrame(
        encoded_area_train, columns=encoder_area.get_feature_names_out(["Area code"])
    )
    encoded_area_df_test = pd.DataFrame(
        encoded_area_test, columns=encoder_area.get_feature_names_out(["Area code"])
    )

    X_train = X_train.drop(["State", "Area code"], axis=1)
    X_test = X_test.drop(["State", "Area code"], axis=1)
    X_train = pd.concat(
        [X_train, encoded_states_df_train, encoded_area_df_train], axis=1
    )
    X_test = pd.concat([X_test, encoded_states_df_test, encoded_area_df_test], axis=1)

    # Suppression outliers
    print("Suppression des outliers...")
    selected_normal_columns = [
        "Account length",
        "Total day minutes",
        "Total day calls",
        "Total day charge",
        "Total eve minutes",
        "Total eve calls",
        "Total eve charge",
        "Total night minutes",
        "Total night calls",
        "Total night charge",
    ]
    selected_other_columns = [
        "Total intl minutes",
        "Total intl calls",
        "Total intl charge",
    ]

    z_scores = zscore(X_train[selected_normal_columns])
    abs_z_scores = np.abs(z_scores)
    filtered_entries = (abs_z_scores < 3).all(axis=1)
    initial_samples = X_train.shape[0]
    X_train = X_train[filtered_entries]
    removed_zscore = initial_samples - X_train.shape[0]

    for column in selected_other_columns:
        Q1 = X_train[column].quantile(0.25)
        Q3 = X_train[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        initial_samples = X_train.shape[0]
        X_train = X_train[
            (X_train[column] >= lower_bound) & (X_train[column] <= upper_bound)
        ]
        removed_iqr = initial_samples - X_train.shape[0]
    
    mlflow.log_param("outliers_removed_zscore", removed_zscore)
    mlflow.log_param("outliers_removed_iqr", removed_iqr)

    # Feature engineering
    print("Feature Engineering...")
    mlflow.log_param("feature_engineering", True)
    
    for df in [X_train, X_test]:
        df["Total calls"] = (
            df["Total day calls"]
            + df["Total eve calls"]
            + df["Total night calls"]
            + df["Total intl calls"]
        )
        df["Total charge"] = (
            df["Total day charge"]
            + df["Total eve charge"]
            + df["Total night charge"]
            + df["Total intl charge"]
        )
        df["CScalls Rate"] = df["Customer service calls"] / df["Account length"]

    correlated_columns = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Voice mail plan",
    ]
    X_train.drop(correlated_columns, axis=1, inplace=True)
    X_test.drop(correlated_columns, axis=1, inplace=True)

    y_train = X_train["Churn"]
    X_train = X_train.drop(["Churn"], axis=1)
    y_test = X_test["Churn"]
    X_test = X_test.drop(["Churn"], axis=1)

    # Log class distribution before SMOTEENN
    class_dist_before = y_train.value_counts().to_dict()
    mlflow.log_param("class_0_before", class_dist_before.get(0, 0))
    mlflow.log_param("class_1_before", class_dist_before.get(1, 0))
    
    # SMOTEENN
    print("Application de SMOTEENN...")
    desired_ratio = 30 / 70
    smote_enn = SMOTEENN(sampling_strategy=desired_ratio, random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
    
    # Log class distribution after SMOTEENN
    class_dist_after = pd.Series(y_resampled).value_counts().to_dict()
    mlflow.log_param("class_0_after", class_dist_after.get(0, 0))
    mlflow.log_param("class_1_after", class_dist_after.get(1, 0))
    mlflow.log_param("smoteenn_ratio", desired_ratio)

    # Scaling
    print("Standardisation...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_resampled)
    X_test_scaled = scaler.transform(X_test)

    mlflow.log_param("scaling_method", "StandardScaler")
    mlflow.log_param("final_features", X_resampled.shape[1])
    
    print("Préparation terminée.\n")

    return {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_resampled,
        "y_test": y_test,
        "feature_names": X_resampled.columns.tolist(),
        "scaler": scaler,
        "encoder_state": encoder_state,
        "encoder_area": encoder_area,
    }


def train_model(X_train, y_train, model_type="xgboost", optimize=False, n_trials=50):
    """
    Entraîner le modèle avec suivi MLflow.

    Args:
        X_train: Features d'entraînement
        y_train: Labels d'entraînement
        model_type (str): Type de modèle ('xgboost' ou 'random_forest')
        optimize (bool): Optimiser les hyperparamètres avec Optuna
        n_trials (int): Nombre d'essais pour l'optimisation

    Returns:
        model: Modèle entraîné
    """
    print(f"Entraînement du modèle {model_type.upper()}...")
    
    # Log model type
    mlflow.log_param("model_type", model_type)
    mlflow.log_param("optimize_hyperparams", optimize)
    mlflow.log_param("n_trials", n_trials if optimize else 0)

    if optimize:
        print(f"Optimisation des hyperparamètres ({n_trials} essais)...")

        if model_type == "xgboost":

            def objective(trial):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.01, 0.2, log=True
                    ),
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float(
                        "colsample_bytree", 0.5, 1.0
                    ),
                    "gamma": trial.suggest_float("gamma", 0, 5),
                    "random_state": 42,
                }
                model = XGBClassifier(**params)
                scores = cross_val_score(
                    model, X_train, y_train, cv=3, scoring="accuracy"
                )
                return scores.mean()

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            print(f"Meilleurs hyperparamètres: {study.best_params}")
            
            # Log all best parameters from Optuna
            for key, value in study.best_params.items():
                mlflow.log_param(f"optuna_{key}", value)
            
            # Log best trial value
            mlflow.log_metric("best_cv_accuracy", study.best_value)
            
            # Save Optuna study visualization
            try:
                import optuna.visualization as vis
                fig = vis.plot_optimization_history(study)
                fig.write_image("optuna_history.png")
                mlflow.log_artifact("optuna_history.png", "optuna_plots")
            except:
                pass
            
            model = XGBClassifier(**study.best_params, random_state=42)

        elif model_type == "random_forest":

            def objective(trial):
                params = {
                    "n_estimators": trial.suggest_int(
                        "n_estimators", 100, 500, step=50
                    ),
                    "max_depth": trial.suggest_int("max_depth", 5, 30, step=5),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                    "max_features": trial.suggest_categorical(
                        "max_features", ["sqrt", "log2", None]
                    ),
                    "random_state": 42,
                }
                model = RandomForestClassifier(**params)
                scores = cross_val_score(
                    model, X_train, y_train, cv=3, scoring="accuracy"
                )
                return scores.mean()

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            print(f"Meilleurs hyperparamètres: {study.best_params}")
            
            # Log all best parameters from Optuna
            for key, value in study.best_params.items():
                mlflow.log_param(f"optuna_{key}", value)
            
            # Log best trial value
            mlflow.log_metric("best_cv_accuracy", study.best_value)
            
            model = RandomForestClassifier(**study.best_params, random_state=42)
        else:
            raise ValueError("model_type doit être 'xgboost' ou 'random_forest'")
    else:
        if model_type == "xgboost":
            model = XGBClassifier(
                n_estimators=150,
                learning_rate=0.014,
                max_depth=10,
                min_child_weight=3,
                subsample=0.999,
                colsample_bytree=0.918,
                gamma=1.993,
                random_state=42,
            )
            # Log default parameters
            default_params = {
                "n_estimators": 150,
                "learning_rate": 0.014,
                "max_depth": 10,
                "min_child_weight": 3,
                "subsample": 0.999,
                "colsample_bytree": 0.918,
                "gamma": 1.993,
            }
            for key, value in default_params.items():
                mlflow.log_param(key, value)
                
        elif model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=250,
                max_depth=25,
                min_samples_split=15,
                min_samples_leaf=7,
                max_features=None,
                random_state=42,
            )
            # Log default parameters
            default_params = {
                "n_estimators": 250,
                "max_depth": 25,
                "min_samples_split": 15,
                "min_samples_leaf": 7,
                "max_features": "None",
            }
            for key, value in default_params.items():
                mlflow.log_param(key, value)
        else:
            raise ValueError("model_type doit être 'xgboost' ou 'random_forest'")

    # Train the model
    print("Entraînement en cours...")
    model.fit(X_train, y_train)
    
    # Log training metrics
    train_accuracy = model.score(X_train, y_train)
    mlflow.log_metric("train_accuracy", train_accuracy)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
    mlflow.log_metric("cv_std_accuracy", cv_scores.std())
    
    # Infer signature for the model
    signature = infer_signature(X_train[:10], model.predict(X_train[:10]))
    
    # Log the model based on type
    if model_type == "xgboost":
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="churn_model",
            signature=signature,
            input_example=X_train[:5].tolist(),
            registered_model_name="churn_xgboost"
        )
    else:
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="churn_model",
            signature=signature,
            input_example=X_train[:5].tolist(),
            registered_model_name="churn_randomforest"
        )
    
    print(f"Modèle {model_type.upper()} entraîné et enregistré dans MLflow.\n")
    
    # Log feature importance if available
    try:
        if hasattr(model, 'feature_importances_'):
            feature_importance = dict(zip(range(len(model.feature_importances_)), model.feature_importances_))
            mlflow.log_dict(feature_importance, "feature_importance.json")
    except:
        pass

    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Évaluer les performances du modèle avec suivi MLflow.

    Args:
        model: Modèle entraîné
        X_test: Features de test
        y_test: Labels de test
        model_name (str): Nom du modèle pour l'affichage

    Returns:
        dict: Dictionnaire contenant les métriques d'évaluation
    """
    print(f"Évaluation du modèle {model_name}...")

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    logloss = log_loss(y_test, model.predict_proba(X_test))
    kappa = cohen_kappa_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    # Calculate additional metrics from classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    precision_0 = report.get('0', {}).get('precision', 0)
    recall_0 = report.get('0', {}).get('recall', 0)
    f1_0 = report.get('0', {}).get('f1-score', 0)
    precision_1 = report.get('1', {}).get('precision', 0)
    recall_1 = report.get('1', {}).get('recall', 0)
    f1_1 = report.get('1', {}).get('f1-score', 0)

    # Log metrics to MLflow
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_roc_auc", roc_auc)
    mlflow.log_metric("test_log_loss", logloss)
    mlflow.log_metric("test_cohens_kappa", kappa)
    mlflow.log_metric("test_matthews_corrcoef", mcc)
    mlflow.log_metric("precision_class_0", precision_0)
    mlflow.log_metric("recall_class_0", recall_0)
    mlflow.log_metric("f1_class_0", f1_0)
    mlflow.log_metric("precision_class_1", precision_1)
    mlflow.log_metric("recall_class_1", recall_1)
    mlflow.log_metric("f1_class_1", f1_1)
    
    # Calculate and log confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    mlflow.log_metric("true_negatives", tn)
    mlflow.log_metric("false_positives", fp)
    mlflow.log_metric("false_negatives", fn)
    mlflow.log_metric("true_positives", tp)
    
    # Create and save confusion matrix plot
    plt.figure(figsize=(8, 6))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['No Churn', 'Churn'])
    plt.yticks(tick_marks, ['No Churn', 'Churn'])
    
    # Add text annotations
    thresh = conf_matrix.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(conf_matrix[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if conf_matrix[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    mlflow.log_artifact("confusion_matrix.png", "evaluation_plots")
    
    # Create and save ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig("roc_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    mlflow.log_artifact("roc_curve.png", "evaluation_plots")
    
    # Create and save Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.grid(True, alpha=0.3)
    plt.savefig("precision_recall_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    mlflow.log_artifact("precision_recall_curve.png", "evaluation_plots")
    
    # Save classification report as JSON
    with open("classification_report.json", "w") as f:
        json.dump(report, f, indent=4)
    mlflow.log_artifact("classification_report.json", "evaluation_reports")
    
    # Log model performance summary
    performance_summary = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "log_loss": logloss,
        "cohens_kappa": kappa,
        "matthews_corrcoef": mcc,
        "confusion_matrix": conf_matrix.tolist()
    }
    
    mlflow.log_dict(performance_summary, "performance_summary.json")
    
    # Print results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Log Loss: {logloss:.4f}")
    print(f"Cohen's Kappa: {kappa:.4f}")
    print(f"MCC: {mcc:.4f}")
    print("\nMatrice de confusion:")
    print(conf_matrix)
    print("\nRapport de classification:")
    print(classification_report(y_test, y_pred))
    print(f"\nÉvaluation terminée. Visualisations sauvegardées dans MLflow.\n")

    return {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "log_loss": logloss,
        "cohen_kappa": kappa,
        "mcc": mcc,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
        "confusion_matrix": conf_matrix,
        "classification_report": report
    }


def save_model(
    model,
    scaler,
    encoder_state,
    encoder_area,
    model_path="model.pkl",
    scaler_path="scaler.pkl",
    encoder_state_path="encoder_state.pkl",
    encoder_area_path="encoder_area.pkl",
):
    """
    Sauvegarder le modèle entraîné et les objets de prétraitement.

    Args:
        model: Modèle entraîné
        scaler: Objet StandardScaler
        encoder_state: Encodeur pour State
        encoder_area: Encodeur pour Area code
        model_path (str): Chemin de sauvegarde du modèle
        scaler_path (str): Chemin de sauvegarde du scaler
        encoder_state_path (str): Chemin de sauvegarde de l'encodeur State
        encoder_area_path (str): Chemin de sauvegarde de l'encodeur Area
    """
    print("Sauvegarde du modèle...")

    with open(model_path, "wb") as file:
        pickle.dump(model, file)

    with open(scaler_path, "wb") as file:
        pickle.dump(scaler, file)

    with open(encoder_state_path, "wb") as file:
        pickle.dump(encoder_state, file)

    with open(encoder_area_path, "wb") as file:
        pickle.dump(encoder_area, file)
    
    # Log artifacts to MLflow
    mlflow.log_artifact(model_path, "saved_models")
    mlflow.log_artifact(scaler_path, "preprocessing_objects")
    mlflow.log_artifact(encoder_state_path, "preprocessing_objects")
    mlflow.log_artifact(encoder_area_path, "preprocessing_objects")

    print(f"Modèle sauvegardé: {model_path}\n")
    print(f"Objets de prétraitement sauvegardés dans MLflow.\n")


def load_model(
    model_path="model.pkl",
    scaler_path="scaler.pkl",
    encoder_state_path="encoder_state.pkl",
    encoder_area_path="encoder_area.pkl",
):
    """
    Charger un modèle sauvegardé et les objets de prétraitement.

    Args:
        model_path (str): Chemin du modèle sauvegardé
        scaler_path (str): Chemin du scaler sauvegardé
        encoder_state_path (str): Chemin de l'encodeur State sauvegardé
        encoder_area_path (str): Chemin de l'encodeur Area sauvegardé

    Returns:
        tuple: (model, scaler, encoder_state, encoder_area)
    """
    print("Chargement du modèle...")

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    with open(scaler_path, "rb") as file:
        scaler = pickle.load(file)

    with open(encoder_state_path, "rb") as file:
        encoder_state = pickle.load(file)

    with open(encoder_area_path, "rb") as file:
        encoder_area = pickle.load(file)

    print(f"Modèle chargé: {model_path}\n")

    return model, scaler, encoder_state, encoder_area