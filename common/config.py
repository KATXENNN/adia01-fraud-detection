"""Configuration centrale : lue depuis les variables d'environnement.
Valeurs par défaut = exécution depuis la machine hôte (Windows)."""
import os

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")
DATA_DIR = os.getenv("DATA_DIR", "data/processed")