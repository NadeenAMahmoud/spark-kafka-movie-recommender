"""
kafka_producer.py
-----------------
Python-based Kafka producer that simulates real-time user rating events.

It reads from the original MovieLens ratings data and sends events as JSON
messages to a Kafka topic called 'movie-ratings'.

Topic configuration:
  - Topic: movie-ratings
  - Partitions: 2
  - Partitioning strategy: user_id % 2
    (ensures the same user's events go to the same partition,
     which maintains ordering per user)

Event format:
{
    "user_id": 10,
    "item_id": 200,
    "rating": 4.0,
    "timestamp": "2026-05-12T14:30:00"
}
"""

import json
import time
import random
import os
import csv
from datetime import datetime, timedelta

from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError

# ============================================================
# CONFIGURATION
# ============================================================
KAFKA_BOOTSTRAP = "localhost:9092"
TOPIC_NAME = "movie-ratings"
NUM_PARTITIONS = 2
REPLICATION_FACTOR = 1

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATINGS_CSV = os.path.join(BASE_DIR, "data", "ml-25m", "ratings.csv")

# How many events to send (set to None for all)
MAX_EVENTS = 1000
# Delay between events (seconds) to simulate real-time
SEND_DELAY = 0.1


def create_topic():
    """Create the Kafka topic with 2 partitions if it doesn't exist."""
    print(f"[INFO] Creating Kafka topic '{TOPIC_NAME}' with {NUM_PARTITIONS} partitions...")
    try:
        admin = KafkaAdminClient(bootstrap_servers=KAFKA_BOOTSTRAP)
        topic = NewTopic(
            name=TOPIC_NAME,
            num_partitions=NUM_PARTITIONS,
            replication_factor=REPLICATION_FACTOR,
        )
        admin.create_topics(new_topics=[topic], validate_only=False)
        print(f"[INFO] Topic '{TOPIC_NAME}' created successfully.")
    except TopicAlreadyExistsError:
        print(f"[INFO] Topic '{TOPIC_NAME}' already exists.")
    except Exception as e:
        print(f"[WARNING] Could not create topic: {e}")
        print("[INFO] Make sure Kafka is running. Continuing anyway...")


def custom_partitioner(key, all_partitions, available_partitions):
    """
    Custom partitioner: routes messages based on user_id % num_partitions.
    This ensures that all events from the same user go to the same partition,
    which maintains ordering for per-user processing.
    """
    if key is None:
        # Random partition if no key
        return random.choice(all_partitions)
    # Use user_id (the key) modulo number of partitions
    user_id = int(key.decode("utf-8"))
    return all_partitions[user_id % len(all_partitions)]


def load_ratings_from_csv():
    """Load rating events from the MovieLens CSV file."""
    events = []
    if not os.path.exists(RATINGS_CSV):
        print(f"[WARNING] Ratings CSV not found at {RATINGS_CSV}")
        print("[INFO] Generating synthetic data instead...")
        return generate_synthetic_events()

    print(f"[INFO] Loading ratings from {RATINGS_CSV}...")
    with open(RATINGS_CSV, "r") as f:
        reader = csv.DictReader(f)
        count = 0
        for row in reader:
            event = {
                "user_id": int(row["userId"]),
                "item_id": int(row["movieId"]),
                "rating": float(row["rating"]),
                "timestamp": datetime.now().isoformat(),
            }
            events.append(event)
            count += 1
            if MAX_EVENTS and count >= MAX_EVENTS:
                break

    print(f"[INFO] Loaded {len(events)} events from CSV.")
    return events


def generate_synthetic_events():
    """Generate synthetic rating events if CSV is not available."""
    print("[INFO] Generating synthetic events...")
    events = []
    num_events = MAX_EVENTS or 1000
    for _ in range(num_events):
        event = {
            "user_id": random.randint(1, 500),
            "item_id": random.randint(1, 1000),
            "rating": round(random.uniform(0.5, 5.0) * 2) / 2,  # 0.5 increments
            "timestamp": datetime.now().isoformat(),
        }
        events.append(event)
    print(f"[INFO] Generated {len(events)} synthetic events.")
    return events


def send_events(producer, events):
    """Send events to Kafka topic."""
    print(f"\n[INFO] Sending {len(events)} events to topic '{TOPIC_NAME}'...")
    print(f"[INFO] Delay between events: {SEND_DELAY}s")
    print("-" * 50)

    sent_count = 0
    error_count = 0

    for i, event in enumerate(events):
        try:
            # Use user_id as the key for partitioning
            key = str(event["user_id"]).encode("utf-8")
            value = json.dumps(event).encode("utf-8")

            # Update timestamp to current time (simulate real-time)
            event["timestamp"] = datetime.now().isoformat()
            value = json.dumps(event).encode("utf-8")

            # Send to Kafka
            future = producer.send(
                TOPIC_NAME,
                key=key,
                value=value,
            )
            # Wait for confirmation
            record_metadata = future.get(timeout=10)

            sent_count += 1

            # Print progress every 100 events
            if (i + 1) % 100 == 0 or i == 0:
                print(f"  Sent {i + 1}/{len(events)} | "
                      f"User={event['user_id']}, Item={event['item_id']}, "
                      f"Rating={event['rating']}, "
                      f"Partition={record_metadata.partition}")

            # Simulate real-time delay
            time.sleep(SEND_DELAY)

            # Occasionally send a "late" event (for testing late data handling)
            if random.random() < 0.05:  # 5% chance
                late_event = event.copy()
                late_event["timestamp"] = (
                    datetime.now() - timedelta(minutes=2)
                ).isoformat()
                late_value = json.dumps(late_event).encode("utf-8")
                producer.send(TOPIC_NAME, key=key, value=late_value)
                if (i + 1) % 100 == 0:
                    print(f"  [LATE EVENT] Sent late event for user {event['user_id']}")

        except Exception as e:
            error_count += 1
            print(f"  [ERROR] Failed to send event {i}: {e}")

    producer.flush()
    print("-" * 50)
    print(f"[INFO] Sending complete. Sent: {sent_count}, Errors: {error_count}")


def main():
    """Main function to produce Kafka events."""
    print("=" * 60)
    print("KAFKA PRODUCER - Movie Rating Events")
    print("=" * 60)
    print(f"Bootstrap servers: {KAFKA_BOOTSTRAP}")
    print(f"Topic: {TOPIC_NAME}")
    print(f"Partitions: {NUM_PARTITIONS}")
    print(f"Partitioning strategy: user_id % {NUM_PARTITIONS}")
    print()

    # Create topic
    create_topic()

    # Create producer
    print("[INFO] Creating Kafka producer...")
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: v,  # We serialize manually
        key_serializer=lambda k: k,
        acks="all",  # Wait for all replicas
        retries=3,
    )

    # Load events
    events = load_ratings_from_csv()

    # Send events
    try:
        send_events(producer, events)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user. Shutting down...")
    finally:
        producer.close()
        print("[INFO] Producer closed.")


if __name__ == "__main__":
    main()
