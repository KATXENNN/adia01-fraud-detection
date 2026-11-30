FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps \
    && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
# Versions figées : Spark 3.5.1 / Delta 3.2.0 / hadoop-aws 3.3.4 / Scala 2.12
RUN pip install --no-cache-dir pyspark==3.5.1 delta-spark==3.2.0 mlflow==2.14.1 \
    pandas pyarrow scikit-learn xgboost lightgbm boto3
