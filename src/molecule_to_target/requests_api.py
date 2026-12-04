from fastapi import FastAPI

app = FastAPI()           # Instantiate a FastAPI app

# Define a root `/` endpoint
@app.get('/')             # The decorator defines the route used in an API request
def index():              # The Python function with your code
    return {'message': "Bienvenue sur l'API de prédiction d'un score de liaison d'une molécule sur un recepteur"}



