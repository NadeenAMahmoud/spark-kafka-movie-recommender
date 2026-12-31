# Movie Recommendations with Spark and Kafka

A recommendation system that combines a model trained on past ratings with a live stream of new ones. Spark's ALS learns from MovieLens 25M, a Kafka producer replays ratings as events, and a Spark Structured Streaming job reads them, prints top-5 recommendations and flags trending movies.

## Architecture

```mermaid
flowchart LR
    A[MovieLens 25M] --> B[download_data.py] --> C[als_training.py] --> M[(ALS model)]
    A --> P[kafka_producer.py] --> K[[Kafka topic<br/>movie-ratings]] --> S[streaming_consumer.py]
    M --> S
    S --> R[Top-5 recommendations]
    S --> T[Window metrics and alerts]
```

## Parts

| File | What it does |
|---|---|
| `src/download_data.py` | downloads MovieLens, removes invalid and duplicate ratings, saves Parquet |
| `src/als_training.py` | 80/20 split, trains ALS (rank 10, 10 iterations, regParam 0.1), reports RMSE |
| `src/kafka_producer.py` | sends 1,000 ratings as JSON, about 5% with an old timestamp to test late data |
| `src/streaming_consumer.py` | 30-second windows sliding every 10 seconds, 30-second watermark, recommendations and alerts |

The stream computes the average rating per movie, interactions per user, and a trending score (ratings per movie in a window). It raises an alert when a movie averages above 4.5 or a user sends more than 5 ratings in a window.

## Run

Written for Ubuntu with Java 11, Spark 3.5 and Kafka 3.6.1. Training was tested with 9 GB of driver memory; lower values may be slow.

```bash
bash setup/setup_kafka.sh

spark-submit --driver-memory 4g src/download_data.py
spark-submit --driver-memory 4g src/als_training.py

# terminal 1
spark-submit --driver-memory 4g \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 src/streaming_consumer.py

# terminal 2
python3 src/kafka_producer.py
```

`setup_kafka.sh` installs Java if it is missing, the Python packages and Kafka, then starts Kafka. After the first time, `bash setup/start_kafka_local.sh` is enough. Both use `~/opt/kafka`; set `KAFKA_DIR` to use another folder. `bash run_all.sh` runs all the steps in order.

## Results

| | |
|---|---|
| Ratings | 25,000,095 |
| Training / test | 20,001,537 / 4,998,558 |
| Test RMSE | 0.8063 |

Output of the training run: [results/als_training_output.txt](results/als_training_output.txt).

## Testing

```bash
python3 tests/test_streaming.py
```

| Part | Status |
|---|---|
| Data preparation and ALS training | run on the full MovieLens 25M |
| Parsing, window metrics, alerts, event creation | covered by the test |
| Streaming job with recommendations | run on 1,000 producer events read from files instead of Kafka |
| Complete run through a Kafka broker, setup scripts | not covered by these tests |

## Limitations

- The sample recommendations lean towards obscure movies, and some predicted ratings go above 5. Plain ALS does this for movies with very few ratings; a minimum rating count would help.
- An alert needs only one rating, so a movie with a single 5-star event is reported as trending. A minimum count per window would fix this.
- The producer replays the first 1,000 rows of the ratings file, which belong to only four users.
- The model is not updated by the stream. New events trigger recommendations from the saved model.
- Users who are not in the training data get no recommendations.
- `kafka_producer.py` defines a `user_id % 2` partitioner but does not pass it to the producer, so Kafka's default key hashing is used. Events from one user still go to one partition.

## Data

[MovieLens 25M](https://grouplens.org/datasets/movielens/25m/), downloaded by the script. Its license does not allow redistribution, so it is not included.

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4. https://doi.org/10.1145/2827872
