"""
streaming_consumer.py
---------------------
Spark Structured Streaming application that:
  1. Consumes real-time rating events from Kafka topic 'movie-ratings'
  2. Parses JSON safely with error handling for malformed records
  3. Computes windowed analytics (30s window, 10s slide):
     - Average rating per item
     - Number of interactions per user
     - Trending Score (custom metric): count of ratings per item in window
  4. Integrates with the pre-trained ALS model:
     - Generates Top-5 recommendations per incoming user
  5. Triggers alerts:
     - Item average rating > 4.5
     - User activity spike (> 5 interactions in a window)
  6. Handles late data using watermarking (30 seconds)
"""

import os
import time
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, window, avg, count, lit,
    current_timestamp, expr, struct, collect_list,
    to_timestamp, when, desc, row_number, udf
)
from pyspark.sql.types import (
    StructType, StructField, IntegerType, FloatType,
    StringType, TimestampType
)
from pyspark.sql.window import Window as SparkWindow
from pyspark.ml.recommendation import ALSModel

# ============================================================
# CONFIGURATION
# ============================================================
KAFKA_BOOTSTRAP = "localhost:9092"
TOPIC_NAME = "movie-ratings"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "als_model")
CLEANED_PARQUET = os.path.join(BASE_DIR, "data", "cleaned_ratings.parquet")

# Window configuration
WINDOW_DURATION = "30 seconds"
SLIDE_DURATION = "10 seconds"
WATERMARK_DELAY = "30 seconds"

# Alert thresholds
RATING_ALERT_THRESHOLD = 4.5
ACTIVITY_ALERT_THRESHOLD = 5


def create_spark_session():
    """Create Spark session with Kafka dependencies."""
    spark = SparkSession.builder \
        .appName("Movie Rating Streaming Consumer") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "4") \
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    return spark


def define_schema():
    """Define the JSON schema for incoming Kafka messages."""
    return StructType([
        StructField("user_id", IntegerType(), True),
        StructField("item_id", IntegerType(), True),
        StructField("rating", FloatType(), True),
        StructField("timestamp", StringType(), True),
    ])


def read_kafka_stream(spark, schema):
    """
    Read from Kafka topic and parse JSON.
    Uses PERMISSIVE mode to handle malformed records safely.
    """
    print("[INFO] Connecting to Kafka stream...")
    print(f"[INFO] Bootstrap: {KAFKA_BOOTSTRAP}")
    print(f"[INFO] Topic: {TOPIC_NAME}")

    # Read raw stream from Kafka
    raw_stream = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP) \
        .option("subscribe", TOPIC_NAME) \
        .option("startingOffsets", "latest") \
        .option("failOnDataLoss", "false") \
        .load()

    # Parse JSON from the value column
    # The Kafka message value is in bytes, so we cast to string first
    parsed_stream = raw_stream \
        .selectExpr("CAST(value AS STRING) as json_str",
                     "timestamp as kafka_timestamp") \
        .select(
            from_json(col("json_str"), schema).alias("data"),
            col("kafka_timestamp")
        ) \
        .select(
            col("data.user_id").alias("user_id"),
            col("data.item_id").alias("item_id"),
            col("data.rating").alias("rating"),
            to_timestamp(col("data.timestamp")).alias("event_time"),
            col("kafka_timestamp"),
        )

    # Filter out malformed records (where parsing failed -> nulls)
    valid_stream = parsed_stream.filter(
        col("user_id").isNotNull() &
        col("item_id").isNotNull() &
        col("rating").isNotNull() &
        col("event_time").isNotNull()
    )

    print("[INFO] Kafka stream configured with malformed record handling.")
    return valid_stream


def compute_window_analytics(stream):
    """
    Compute windowed analytics with watermarking for late data.

    Window: 30 seconds
    Slide: 10 seconds
    Watermark: 30 seconds (late data beyond this is dropped)

    Metrics:
      1. Average rating per item
      2. Number of interactions per user
      3. Trending Score (count of ratings per item - custom metric)
    """
    print("[INFO] Setting up windowed analytics...")
    print(f"[INFO] Window: {WINDOW_DURATION}, Slide: {SLIDE_DURATION}")
    print(f"[INFO] Watermark: {WATERMARK_DELAY} (late data beyond this is dropped)")

    # Apply watermark for late data handling
    watermarked = stream.withWatermark("event_time", WATERMARK_DELAY)

    # --------------------------------------------------------
    # Metric 1: Average rating per item (windowed)
    # --------------------------------------------------------
    avg_rating_per_item = watermarked \
        .groupBy(
            window(col("event_time"), WINDOW_DURATION, SLIDE_DURATION),
            col("item_id")
        ) \
        .agg(
            avg("rating").alias("avg_rating"),
            count("*").alias("trending_score"),  # Metric 3: Trending Score
        )

    # --------------------------------------------------------
    # Metric 2: Number of interactions per user (windowed)
    # --------------------------------------------------------
    interactions_per_user = watermarked \
        .groupBy(
            window(col("event_time"), WINDOW_DURATION, SLIDE_DURATION),
            col("user_id")
        ) \
        .agg(
            count("*").alias("interaction_count"),
            avg("rating").alias("user_avg_rating"),
        )

    return avg_rating_per_item, interactions_per_user


def setup_alert_system(avg_rating_per_item, interactions_per_user):
    """
    Set up alert triggers:
      - Alert when item avg rating > 4.5 (trending high-quality item)
      - Alert when user has > 5 interactions in a window (activity spike)
    """
    print("[INFO] Setting up alert system...")
    print(f"[INFO] Rating alert threshold: > {RATING_ALERT_THRESHOLD}")
    print(f"[INFO] Activity alert threshold: > {ACTIVITY_ALERT_THRESHOLD} interactions")

    # Alert: High-rated trending items
    trending_alerts = avg_rating_per_item.filter(
        col("avg_rating") > RATING_ALERT_THRESHOLD
    )

    # Alert: User activity spikes
    activity_alerts = interactions_per_user.filter(
        col("interaction_count") > ACTIVITY_ALERT_THRESHOLD
    )

    return trending_alerts, activity_alerts


def generate_recommendations_batch(spark, model, user_ids):
    """
    Generate Top-5 recommendations for a list of user IDs
    using the pre-trained ALS model.
    """
    if not user_ids:
        return []

    # Create a DataFrame of user IDs
    user_df = spark.createDataFrame(
        [(uid,) for uid in user_ids],
        ["user_id"]
    )

    try:
        # Generate recommendations
        recs = model.recommendForUserSubset(user_df, 5)
        results = []
        for row in recs.collect():
            user_recs = {
                "user_id": row["user_id"],
                "recommendations": [
                    {"item_id": r["item_id"], "predicted_rating": round(r["rating"], 2)}
                    for r in row["recommendations"]
                ]
            }
            results.append(user_recs)
        return results
    except Exception as e:
        print(f"[WARNING] Could not generate recommendations: {e}")
        return []


def process_batch_with_ml(batch_df, batch_id, spark, model):
    """
    Process each micro-batch:
      1. Print streaming analytics
      2. Generate recommendations for users in this batch
      3. Print alerts
    """
    if batch_df.isEmpty():
        return

    print(f"\n{'=' * 60}")
    print(f"MICRO-BATCH {batch_id} | {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 60}")

    # Get unique users in this batch
    user_ids = [row["user_id"] for row in
                batch_df.select("user_id").distinct().collect()]
    print(f"[INFO] Users in batch: {user_ids[:10]}{'...' if len(user_ids) > 10 else ''}")

    # Show batch data
    print("\n--- Batch Data ---")
    batch_df.show(10, truncate=False)

    # Generate recommendations
    if model is not None and user_ids:
        print("\n--- Top-5 Recommendations ---")
        start_time = time.time()
        recs = generate_recommendations_batch(spark, model, user_ids[:5])
        latency = time.time() - start_time
        print(f"[LATENCY] Recommendation generation: {latency:.2f} seconds")

        for rec in recs:
            print(f"  User {rec['user_id']}:")
            for i, r in enumerate(rec['recommendations'], 1):
                print(f"    {i}. Item {r['item_id']} "
                      f"(predicted: {r['predicted_rating']})")


def process_item_alerts(batch_df, batch_id):
    """Process and print item rating alerts."""
    if batch_df.isEmpty():
        return

    print(f"\n--- ALERTS (Batch {batch_id}) ---")
    for row in batch_df.collect():
        item_id = row["item_id"]
        avg_r = row["avg_rating"]
        trending = row["trending_score"]
        print(f"  ALERT: Item {item_id} is trending! "
              f"Avg rating: {avg_r:.2f}, "
              f"Trending score: {trending}")


def process_user_alerts(batch_df, batch_id):
    """Process and print user activity spike alerts."""
    if batch_df.isEmpty():
        return

    for row in batch_df.collect():
        user_id = row["user_id"]
        interactions = row["interaction_count"]
        print(f"  ALERT: User {user_id} activity spike! "
              f"{interactions} interactions in window")


def main():
    """Main function to run the streaming consumer."""
    print("=" * 60)
    print("STREAMING CONSUMER - Movie Ratings")
    print("=" * 60)

    # Create Spark session
    spark = create_spark_session()
    schema = define_schema()

    # Load pre-trained ALS model
    print(f"\n[INFO] Loading ALS model from {MODEL_DIR}...")
    model = None
    try:
        model = ALSModel.load(MODEL_DIR)
        print("[INFO] ALS model loaded successfully!")
    except Exception as e:
        print(f"[WARNING] Could not load ALS model: {e}")
        print("[INFO] Recommendations will not be generated.")

    # Read Kafka stream
    stream = read_kafka_stream(spark, schema)

    # Compute windowed analytics
    avg_rating_per_item, interactions_per_user = compute_window_analytics(stream)

    # Setup alerts
    trending_alerts, activity_alerts = setup_alert_system(
        avg_rating_per_item, interactions_per_user
    )

    # --------------------------------------------------------
    # START STREAMING QUERIES
    # --------------------------------------------------------
    print("\n[INFO] Starting streaming queries...")

    # Query 1: Raw stream with ML integration (foreachBatch)
    query_ml = stream.writeStream \
        .outputMode("append") \
        .foreachBatch(
            lambda df, bid: process_batch_with_ml(df, bid, spark, model)
        ) \
        .trigger(processingTime="10 seconds") \
        .start()

    # Query 2: Windowed average rating per item
    query_avg = avg_rating_per_item.writeStream \
        .outputMode("update") \
        .format("console") \
        .option("truncate", "false") \
        .trigger(processingTime="10 seconds") \
        .queryName("avg_rating_per_item") \
        .start()

    # Query 3: Windowed interactions per user
    query_interactions = interactions_per_user.writeStream \
        .outputMode("update") \
        .format("console") \
        .option("truncate", "false") \
        .trigger(processingTime="10 seconds") \
        .queryName("interactions_per_user") \
        .start()

    # Query 4: Trending item alerts
    query_trending = trending_alerts.writeStream \
        .outputMode("update") \
        .foreachBatch(process_item_alerts) \
        .trigger(processingTime="10 seconds") \
        .queryName("trending_alerts") \
        .start()

    # Query 5: User activity alerts
    query_activity = activity_alerts.writeStream \
        .outputMode("update") \
        .foreachBatch(process_user_alerts) \
        .trigger(processingTime="10 seconds") \
        .queryName("activity_alerts") \
        .start()

    print("\n[INFO] All streaming queries started!")
    print("[INFO] Press Ctrl+C to stop.")
    print("-" * 60)

    # Wait for termination
    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down streaming queries...")
        query_ml.stop()
        query_avg.stop()
        query_interactions.stop()
        query_trending.stop()
        query_activity.stop()
        spark.stop()
        print("[INFO] All queries stopped. Goodbye!")


if __name__ == "__main__":
    main()
