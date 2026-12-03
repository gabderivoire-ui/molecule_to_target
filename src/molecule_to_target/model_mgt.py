#IMPORT
import os
from molecule_to_target.registry import load_csv, write_df_to_csv
from datetime import datetime
import getpass
from molecule_to_target.models_dico import MODELS
from molecule_to_target.registry import save_trained_model, load_trained_model
from sklearn.base import is_classifier, is_regressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_squared_error,
)

FOLDER_SAVE_TRAINED_MODELS="../models/"
MODEL_TYPE_CLASSIFIER="C"
MODEL_TYPE_REGRESSION="R"


def instantiate_model_with_params(model_name, params=None):
    """
        input1 : model_name ex. "LinearRegression" (as a string)
        input2 : params dictionnary e.g.
        params = params = {
        "fit_intercept": True,
        "positive": True,
        }
        ouput : instanciated model

        EXAMPLE OF CALL:
            params = {
             "fit_intercept": True,
              "positive": True,
                }
            model = instantiate_model_with_params("LinearRegression", params)

        """
    if params is None:
        params = {}

    valid_params = MODELS[model_name]().get_params().keys()
    filtered_params = {
            k: v
            for k, v in params.items()
            if k in valid_params
        }
    instanciated_model = MODELS[model_name](**filtered_params)
    return(instanciated_model)

def train_model(instanciated_model, X_train, y_train, save_model=True, model_name=None):
    """
        This function trains (=fit) a model on
            X_train: features (after split)
            y_train: target(s) (after split)
        model is the instanciated model
        trained model is saved if save_model==True (default) and a model_name is given

        EXEMPLE OF CALL:
        res = train_model(model, X, y, save_model=True, model_name="linreg")

    """

    trained_model = instanciated_model.fit(X_train, y_train)
    if save_model == True and model_name != None:
        name_saved_model = FOLDER_SAVE_TRAINED_MODELS + model_name + (
        f"_{getpass.getuser()}_"
        f"{datetime.now():%Y%m%d_%H%M%S}.joblib"
            )
        save_trained_model(trained_model, name_saved_model)
    return trained_model


def predict(model_path, X_new):
    """
        This function
        - load model saved previous
        - predict on X
        - returns predictions

    EXAMPLE OF CALL
    y_pred = predict("/home/rdana/code/gabderivoire-ui/molecule_to_target/models/LinearRegression()_rdana_20261203_123940.joblib", X)

    """

    model = load_trained_model(model_path)
    y_pred = model.predict(X_new)
    return y_pred


def evaluate_model(model_path, model_type, X_test, y_test):
    """
        This function
        - load model saved previously (model_path)
        - get as a parameter if model is classifier "C" or regression "R"
        - make a prediction on X_test
        - returns a metrics dictionnary according to model type ("C" or "R")

    EXAMPLE OF CALL
    score = evaluate_model("/home/rdana/code/gabderivoire-ui/molecule_to_target/models/LinearRegression()_rdana_20261203_123940.joblib", MODEL_TYPE_REGRESSOR, X, y)

    """

    y_pred = predict(model_path, X_test)
    if model_type == MODEL_TYPE_CLASSIFIER:
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred)
        }
    elif model_type == MODEL_TYPE_REGRESSION:
        return {
            "r2": r2_score(y_test, y_pred),
            "rmse": mean_squared_error(y_test, y_pred) ** 0.5
        }

    return {"error": 1}

def get_default_score_metric(model_path, X_test, y_test):
    """
    Load trained model
    return r2 for regression or accuracy for classifier
    """
    model = load_trained_model(model_path)
    return model.score(X_test, y_test)
