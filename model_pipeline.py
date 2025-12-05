"""
Model Pipeline for Churn Prediction
Module contenant les fonctions modularisées pour le pipeline ML
"""

import pandas as pd
import numpy as np
import pickle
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
)
from sklearn.model_selection import cross_val_score
from imblearn.combine import SMOTEENN
from scipy.stats import zscore
import optuna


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

    print("Données chargées.\n")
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
    X_train = X_train[filtered_entries]

    for column in selected_other_columns:
        Q1 = X_train[column].quantile(0.25)
        Q3 = X_train[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        X_train = X_train[
            (X_train[column] >= lower_bound) & (X_train[column] <= upper_bound)
        ]

    # Feature engineering
    print("Feature Engineering...")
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

    # SMOTEENN
    print("Application de SMOTEENN...")
    desired_ratio = 30 / 70
    smote_enn = SMOTEENN(sampling_strategy=desired_ratio, random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)

    # Scaling
    print("Standardisation...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_resampled)
    X_test_scaled = scaler.transform(X_test)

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
    Entraîner le modèle.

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
            model = XGBClassifier(**study.best_params)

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
            model = RandomForestClassifier(**study.best_params)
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
        elif model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=250,
                max_depth=25,
                min_samples_split=15,
                min_samples_leaf=7,
                max_features=None,
                random_state=42,
            )
        else:
            raise ValueError("model_type doit être 'xgboost' ou 'random_forest'")

    model.fit(X_train, y_train)
    print("Entraînement terminé.\n")

    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Évaluer les performances du modèle.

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

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    logloss = log_loss(y_test, model.predict_proba(X_test))
    kappa = cohen_kappa_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Log Loss: {logloss:.4f}")
    print(f"Cohen's Kappa: {kappa:.4f}")
    print(f"MCC: {mcc:.4f}")
    print("\nMatrice de confusion:")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification:")
    print(classification_report(y_test, y_pred))
    print()

    return {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "log_loss": logloss,
        "cohen_kappa": kappa,
        "mcc": mcc,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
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

    print(f"Modèle sauvegardé: {model_path}\n")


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
