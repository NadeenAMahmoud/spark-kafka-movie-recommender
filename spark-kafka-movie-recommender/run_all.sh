#!/bin/bash
set -e

echo "============================================"
echo "  Starting Big Data Analytics Project       "
echo "============================================"

# 1. Start Kafka (uses local installation in ~/opt/kafka)
echo "[1/4] Starting Kafka..."
bash setup/start_kafka_local.sh

# 2. Download and Preprocess Data
echo "[2/4] Downloading and preprocessing data..."
spark-submit --master local[*] --driver-memory 4g src/download_data.py

# 3. Train ALS Model
echo "[3/4] Training ALS Model..."
spark-submit --master local[*] --driver-memory 4g src/als_training.py

# 4. Start Streaming Consumer and Producer
echo "[4/4] Starting Real-time Streaming System..."
# The consumer reads only new events, so the producer waits until it is up
echo "Kafka Producer will start in 60 seconds..."
(sleep 60; exec python3 src/kafka_producer.py) &
PRODUCER_PID=$!

echo "Starting Spark Streaming Consumer..."
spark-submit --master local[*] \
    --driver-memory 4g \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 \
    src/streaming_consumer.py

# When consumer is stopped (Ctrl+C), kill producer
kill $PRODUCER_PID
