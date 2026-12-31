"""
download_data.py
----------------
Downloads the MovieLens 25M dataset and preprocesses it for the recommendation system.
The dataset contains 25 million ratings from 162,000 users on 62,000 movies.

Output: cleaned Parquet file at data/cleaned_ratings.parquet
"""

import os
import sys
import zipfile
import urllib.request

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, isnan, isnull
from pyspark.sql.types import IntegerType, FloatType, LongType

# ============================================================
# CONFIGURATION
# ============================================================
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ZIP_PATH = os.path.join(DATA_DIR, "ml-25m.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-25m")
RAW_RATINGS = os.path.join(EXTRACT_DIR, "ratings.csv")
CLEANED_PARQUET = os.path.join(DATA_DIR, "cleaned_ratings.parquet")
MOVIES_CSV = os.path.join(EXTRACT_DIR, "movies.csv")
MOVIES_PARQUET = os.path.join(DATA_DIR, "movies.parquet")


def download_dataset():
    """Download the MovieLens 25M dataset if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(RAW_RATINGS):
        print(f"[INFO] Raw ratings file already exists at {RAW_RATINGS}. Skipping download.")
        return

    if not os.path.exists(ZIP_PATH):
        print(f"[INFO] Downloading MovieLens 25M dataset from {DATASET_URL}...")
        print("[INFO] This may take a few minutes (the file is ~250 MB)...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print(f"[INFO] Download complete. Saved to {ZIP_PATH}")
    else:
        print(f"[INFO] Zip file already exists at {ZIP_PATH}. Skipping download.")

    # Extract the zip file
    print("[INFO] Extracting dataset...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("[INFO] Extraction complete.")


def preprocess_data(spark):
    """
    Clean and validate the ratings data.
    Steps:
      1. Load raw CSV
      2. Cast columns to correct types
      3. Remove rows with null/NaN values
      4. Filter out invalid ratings (must be between 0.5 and 5.0)
      5. Remove duplicate entries
      6. Save as Parquet
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # Load raw CSV
    print("[INFO] Loading raw ratings CSV...")
    raw_df = spark.read.csv(RAW_RATINGS, header=True, inferSchema=True)
    print(f"[INFO] Raw dataset size: {raw_df.count()} records")
    print(f"[INFO] Schema:")
    raw_df.printSchema()

    # Rename columns to match our format (userId -> user_id, movieId -> item_id)
    df = raw_df.withColumnRenamed("userId", "user_id") \
               .withColumnRenamed("movieId", "item_id") \
               .withColumnRenamed("rating", "rating") \
               .withColumnRenamed("timestamp", "timestamp")

    # Cast to correct types
    df = df.withColumn("user_id", col("user_id").cast(IntegerType())) \
           .withColumn("item_id", col("item_id").cast(IntegerType())) \
           .withColumn("rating", col("rating").cast(FloatType())) \
           .withColumn("timestamp", col("timestamp").cast(LongType()))

    # Count before cleaning
    total_before = df.count()
    print(f"[INFO] Total records before cleaning: {total_before}")

    # Remove nulls
    df_no_nulls = df.dropna()
    nulls_removed = total_before - df_no_nulls.count()
    print(f"[INFO] Null records removed: {nulls_removed}")

    # Filter valid ratings (0.5 to 5.0)
    df_valid = df_no_nulls.filter(
        (col("rating") >= 0.5) & (col("rating") <= 5.0)
    )
    invalid_removed = df_no_nulls.count() - df_valid.count()
    print(f"[INFO] Invalid rating records removed: {invalid_removed}")

    # Remove duplicates (same user rating same item)
    df_dedup = df_valid.dropDuplicates(["user_id", "item_id"])
    dupes_removed = df_valid.count() - df_dedup.count()
    print(f"[INFO] Duplicate records removed: {dupes_removed}")

    # Final count
    final_count = df_dedup.count()
    print(f"[INFO] Final cleaned dataset size: {final_count}")

    # Show some statistics
    print("\n--- Dataset Statistics ---")
    print(f"Number of unique users: {df_dedup.select('user_id').distinct().count()}")
    print(f"Number of unique items: {df_dedup.select('item_id').distinct().count()}")
    df_dedup.select("rating").describe().show()

    # Save as Parquet
    print(f"[INFO] Saving cleaned data to {CLEANED_PARQUET}...")
    df_dedup.write.mode("overwrite").parquet(CLEANED_PARQUET)
    print("[INFO] Cleaned data saved successfully!")

    # Also save movies data for reference
    if os.path.exists(MOVIES_CSV):
        print(f"[INFO] Saving movies data to {MOVIES_PARQUET}...")
        movies_df = spark.read.csv(MOVIES_CSV, header=True, inferSchema=True)
        movies_df.write.mode("overwrite").parquet(MOVIES_PARQUET)
        print("[INFO] Movies data saved.")

    return df_dedup


def main():
    """Main function to download and preprocess the MovieLens dataset."""
    # Step 1: Download
    download_dataset()

    # Step 2: Create Spark session
    spark = SparkSession.builder \
        .appName("MovieLens Data Preprocessing") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try:
        # Step 3: Preprocess
        df = preprocess_data(spark)

        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE")
        print("=" * 60)
        print(f"Cleaned data saved to: {CLEANED_PARQUET}")
        print("You can now run als_training.py to train the model.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
