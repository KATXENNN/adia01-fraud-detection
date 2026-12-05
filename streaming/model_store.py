"""Stockage du modèle dans MinIO : s3a://mlflow/models/fraud_gbt/<version>/ + fichier LATEST."""
import os

import boto3

BUCKET = "mlflow"
PREFIX = "models/fraud_gbt"


def _s3():
    return boto3.client("s3", endpoint_url=os.getenv("MINIO_ENDPOINT", "http://minio:9000"),
                        aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
                        aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
                        region_name="us-east-1")


def model_path(version: str) -> str:
    return f"s3a://{BUCKET}/{PREFIX}/{version}"


def set_latest(version: str) -> None:
    _s3().put_object(Bucket=BUCKET, Key=f"{PREFIX}/LATEST", Body=version.encode())


def get_latest() -> str:
    return _s3().get_object(Bucket=BUCKET, Key=f"{PREFIX}/LATEST")["Body"].read().decode().strip()
