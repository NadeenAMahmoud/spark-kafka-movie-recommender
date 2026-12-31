#!/bin/bash
# Installs Kafka in ~/opt/kafka if it is missing, starts it and creates the topic.
# Usage: bash setup/start_kafka_local.sh
set -e

KAFKA_VERSION="3.6.1"
SCALA_VERSION="2.13"
KAFKA_NAME="kafka_${SCALA_VERSION}-${KAFKA_VERSION}"
KAFKA_URL="https://archive.apache.org/dist/kafka/${KAFKA_VERSION}/${KAFKA_NAME}.tgz"
KAFKA_DIR="${KAFKA_DIR:-$HOME/opt/kafka}"

if [ ! -d "$KAFKA_DIR" ]; then
    echo "Downloading Kafka to $KAFKA_DIR..."
    mkdir -p "$KAFKA_DIR"
    curl -fL "$KAFKA_URL" | tar -xz -C "$KAFKA_DIR" --strip-components=1
fi

topics() { "$KAFKA_DIR/bin/kafka-topics.sh" --bootstrap-server localhost:9092 "$@"; }

if ! topics --list > /dev/null 2>&1; then
    echo "Starting Zookeeper and Kafka..."
    "$KAFKA_DIR/bin/zookeeper-server-start.sh" -daemon "$KAFKA_DIR/config/zookeeper.properties"
    sleep 5
    "$KAFKA_DIR/bin/kafka-server-start.sh" -daemon "$KAFKA_DIR/config/server.properties"
    sleep 5
fi

topics --create --if-not-exists --topic movie-ratings --partitions 2 --replication-factor 1
echo "Kafka is ready at localhost:9092. Stop it with:"
echo "  $KAFKA_DIR/bin/kafka-server-stop.sh && $KAFKA_DIR/bin/zookeeper-server-stop.sh"
