FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY dashboard/requirements.txt ./dashboard/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --retries 5 --timeout 120 -r dashboard/requirements.txt

COPY .streamlit ./.streamlit
COPY common ./common
COPY kpi ./kpi
COPY alerts ./alerts
COPY anomaly_detection ./anomaly_detection
COPY explainability ./explainability
COPY monitoring ./monitoring
COPY dashboard ./dashboard

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
