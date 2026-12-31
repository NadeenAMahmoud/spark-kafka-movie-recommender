#!/bin/bash
# First-time setup on Ubuntu: Java, Python packages, Kafka.
# Usage: bash setup/setup_kafka.sh
set -e
cd "$(dirname "$0")/.."

if ! command -v java > /dev/null; then
    sudo apt-get update -y
    sudo apt-get install -y openjdk-11-jdk
fi

pip3 install -r requirements.txt
bash setup/start_kafka_local.sh
