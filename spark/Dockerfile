FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps \
    && rm -rf /var/lib/apt/lists/*
# Couche 1 : le nécessaire pour vos jobs Spark (Job 1, 2)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pyspark==3.5.1 delta-spark==3.2.0 boto3 pandas "pyarrow<16" "numpy<2"
# Couche 2 : le lourd, pour le scoring (Job 3) avec les modèles de Youssef
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install mlflow==2.14.1 scikit-learn xgboost lightgbm
# Java : chemin indépendant de l'architecture (amd64 ou arm64)
RUN ln -s /usr/lib/jvm/java-17-openjdk-* /usr/lib/jvm/java-17
ENV JAVA_HOME=/usr/lib/jvm/java-17
