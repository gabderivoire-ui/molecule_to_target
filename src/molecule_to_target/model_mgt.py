#IMPORT
import os
from molecule_to_target.registry import load_csv, write_df_to_csv
from datetime import datetime
import getpass
from molecule_to_target.models_dico import MODELS
from molecule_to_target.registry import save_trained_model, load_trained_model


FOLDER_SAVE_TRAINED_MODELS="../models/"


def instantiate_model(model_name, params=None):
    """
        input1 : model_name ex. "LinearRegression" (as a string)
        input2 : params dictionnary e.g.
        params = params = {
        "fit_intercept": True,
        "positive": True,
        }
        ouput : instanciated model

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

def train_model(instanciated_model, X_train, y_train, save_model=True):
    """
        This function trains (=fit) a model on
            X_train: features (after split)
            y_train: target(s) (after split)
        model is the instanciated
        trained model is saved if save_model==True (default)

    """

    trained_model = instanciated_model.fit(X_train, y_train)

    name_saved_model = FOLDER_SAVE_TRAINED_MODELS + (
        f"{instanciated_model}_"
        f"{getpass.getuser()}_"
        f"{datetime.now():%Y%m%d_%H%M%S}.joblib"

         )
    save_trained_model(trained_model, name_saved_model)
    return(trained_model)


def predict(model_path, X):
    """
        This function
        - load model saved previous
        - predict on X
        - returns predictions

    """
    model = load_trained_model(model_path)
    y_pred = model.predict(X)
    return(y_pred)
