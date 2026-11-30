"""Crée les buckets MinIO (remplace l'outil mc)."""
import os, time, boto3
from botocore.exceptions import ClientError

s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("MINIO_ENDPOINT", "http://minio:9000"),
    aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
    region_name="us-east-1",
)
for _ in range(30):
    try:
        s3.list_buckets(); break
    except Exception:
        time.sleep(2)
for b in ["bronze", "silver", "gold", "checkpoints", "mlflow"]:
    try:
        s3.create_bucket(Bucket=b)
        print("créé :", b)
    except ClientError as e:
        print("déjà là ou erreur :", b, e.response["Error"]["Code"])
