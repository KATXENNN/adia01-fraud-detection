# Image du producer (rejeu Kafka) : docker compose --profile replay run --rm producer --rate 200
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas==2.2.2 pyarrow==15.0.2 numpy==1.26.4 confluent-kafka==2.4.0
COPY common/ common/
COPY producer/ producer/
ENTRYPOINT ["python", "-m", "producer.replay", "--bootstrap", "redpanda:9092"]
CMD ["--rate", "100"]
