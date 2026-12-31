"""
als_training.py
---------------
Trains an ALS (Alternating Least Squares) recommendation model using Spark MLlib.

Steps:
  1. Load cleaned ratings data
  2. Split into 80% training / 20% testing
  3. Train ALS model
  4. Evaluate using RMSE
  5. If RMSE > 1.5, tune regParam
  6. Save the best model
  7. Generate sample recommendations
"""

import os
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CLEANED_PARQUET = os.path.join(DATA_DIR, "cleaned_ratings.parquet")
MODEL_DIR = os.path.join(BASE_DIR, "models", "als_model")
MOVIES_PARQUET = os.path.join(DATA_DIR, "movies.parquet")


def train_and_evaluate(spark):
    """Train ALS model and evaluate with RMSE."""
    print("\n" + "=" * 60)
    print("ALS MODEL TRAINING")
    print("=" * 60)

    # Load cleaned data
    print("[INFO] Loading cleaned ratings data...")
    ratings_df = spark.read.parquet(CLEANED_PARQUET)
    total_records = ratings_df.count()
    print(f"[INFO] Loaded {total_records} ratings")

    # --------------------------------------------------------
    # TRAIN/TEST SPLIT (80/20)
    # --------------------------------------------------------
    print("[INFO] Splitting data: 80% training, 20% testing...")
    (training, testing) = ratings_df.randomSplit([0.8, 0.2], seed=42)
    print(f"[INFO] Training set: {training.count()} records")
    print(f"[INFO] Testing set:  {testing.count()} records")

    # --------------------------------------------------------
    # INITIAL MODEL TRAINING
    # --------------------------------------------------------
    print("\n--- Initial Model Training ---")
    initial_params = {
        "rank": 10,
        "maxIter": 10,
        "regParam": 0.1,
    }
    print(f"[INFO] Parameters: {initial_params}")

    als = ALS(
        rank=initial_params["rank"],
        maxIter=initial_params["maxIter"],
        regParam=initial_params["regParam"],
        userCol="user_id",
        itemCol="item_id",
        ratingCol="rating",
        coldStartStrategy="drop",  # drop NaN predictions for cold-start
        seed=42,
    )

    start_time = time.time()
    model = als.fit(training)
    training_time = time.time() - start_time
    print(f"[INFO] Training completed in {training_time:.2f} seconds")

    # --------------------------------------------------------
    # EVALUATION (RMSE)
    # --------------------------------------------------------
    print("\n--- Model Evaluation ---")
    predictions = model.transform(testing)
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )
    rmse = evaluator.evaluate(predictions)
    print(f"[RESULT] Initial RMSE = {rmse:.4f}")

    best_rmse = rmse
    best_model = model
    best_params = initial_params.copy()

    # --------------------------------------------------------
    # HYPERPARAMETER TUNING (if RMSE > 1.5)
    # --------------------------------------------------------
    if rmse > 1.5:
        print(f"\n[WARNING] RMSE ({rmse:.4f}) > 1.5. Starting hyperparameter tuning...")
        print("[INFO] Tuning regParam values: [0.01, 0.05, 0.1, 0.2]")

        reg_params = [0.01, 0.05, 0.2]  # 0.1 already tried above
        for reg in reg_params:
            print(f"\n  Testing regParam = {reg}...")
            als_tuned = ALS(
                rank=10,
                maxIter=10,
                regParam=reg,
                userCol="user_id",
                itemCol="item_id",
                ratingCol="rating",
                coldStartStrategy="drop",
                seed=42,
            )
            tuned_model = als_tuned.fit(training)
            tuned_predictions = tuned_model.transform(testing)
            tuned_rmse = evaluator.evaluate(tuned_predictions)
            print(f"  RMSE with regParam={reg}: {tuned_rmse:.4f}")

            if tuned_rmse < best_rmse:
                best_rmse = tuned_rmse
                best_model = tuned_model
                best_params["regParam"] = reg
                print(f"  [IMPROVED] New best RMSE: {best_rmse:.4f}")

        print(f"\n[RESULT] Best RMSE after tuning: {best_rmse:.4f}")
        print(f"[RESULT] Best parameters: {best_params}")
    else:
        print(f"[INFO] RMSE ({rmse:.4f}) <= 1.5. No tuning needed.")

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------
    print(f"\n[INFO] Saving best model to {MODEL_DIR}...")
    best_model.write().overwrite().save(MODEL_DIR)
    print("[INFO] Model saved successfully!")

    # --------------------------------------------------------
    # GENERATE SAMPLE RECOMMENDATIONS
    # --------------------------------------------------------
    print("\n--- Sample Recommendations ---")
    # Get 5 sample users
    sample_users = ratings_df.select("user_id").distinct().limit(5)
    print("[INFO] Generating Top-5 recommendations for 5 sample users...")

    user_recs = best_model.recommendForUserSubset(sample_users, 5)

    # Load movie titles for better display
    try:
        movies_df = spark.read.parquet(MOVIES_PARQUET)
        has_movies = True
    except Exception:
        has_movies = False

    for row in user_recs.collect():
        user_id = row["user_id"]
        recs = row["recommendations"]
        print(f"\n  User {user_id}:")
        for i, rec in enumerate(recs, 1):
            item_id = rec["item_id"]
            pred_rating = rec["rating"]
            if has_movies:
                movie_row = movies_df.filter(col("movieId") == item_id).first()
                title = movie_row["title"] if movie_row else f"Movie {item_id}"
            else:
                title = f"Movie {item_id}"
            print(f"    {i}. {title} (predicted rating: {pred_rating:.2f})")

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Dataset size:       {total_records}")
    print(f"  Training set:       {training.count()}")
    print(f"  Testing set:        {testing.count()}")
    print(f"  Best RMSE:          {best_rmse:.4f}")
    print(f"  Best rank:          {best_params['rank']}")
    print(f"  Best regParam:      {best_params['regParam']}")
    print(f"  Best maxIter:       {best_params['maxIter']}")
    print(f"  Training time:      {training_time:.2f}s")
    print(f"  Model saved to:     {MODEL_DIR}")
    print("=" * 60)

    return best_model, best_rmse, best_params


def main():
    """Main entry point."""
    spark = SparkSession.builder \
        .appName("ALS Model Training") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try:
        model, rmse, params = train_and_evaluate(spark)
        print("\n[SUCCESS] ALS training complete. You can now run kafka_producer.py")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
