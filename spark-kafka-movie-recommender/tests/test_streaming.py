"""Checks parsing, window metrics, alerts and event creation without a Kafka broker.

From the repository root: python3 tests/test_streaming.py
"""
import json
import os
import sys
import unittest

from pyspark.sql import SparkSession

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import kafka_producer
import streaming_consumer


def message(user, item, rating, time="2026-05-12T14:30:00"):
    return json.dumps({"user_id": user, "item_id": item, "rating": rating, "timestamp": time})


class FakeKafka:
    """Stands in for spark.readStream and returns fixed messages."""

    def __init__(self, messages):
        self.readStream, self.messages = self, messages

    def format(self, name):
        return self

    def option(self, key, value):
        return self

    def load(self):
        return self.messages


class StreamingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder.master("local[1]").config("spark.sql.shuffle.partitions", "2").getOrCreate()
        cls.spark.sparkContext.setLogLevel("ERROR")
        values = [message(1, 10, 5.0)] * 6 + [message(2, 20, 3.0), "not json", '{"user_id": 3}']
        raw = cls.spark.createDataFrame([(v,) for v in values], ["value"]).selectExpr("value", "current_timestamp() as timestamp")
        cls.events = streaming_consumer.read_kafka_stream(FakeKafka(raw), streaming_consumer.define_schema())
        cls.items, cls.users = streaming_consumer.compute_window_analytics(cls.events)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_malformed_messages_are_dropped(self):
        self.assertEqual(self.events.count(), 7)

    def test_window_metrics(self):
        rows = {(r.item_id, r.avg_rating, r.trending_score) for r in self.items.collect()}
        self.assertEqual(rows, {(10, 5.0, 6), (20, 3.0, 1)})
        self.assertEqual(self.items.count(), 6)  # each event falls into three 30-second windows, 10 seconds apart

    def test_alerts(self):
        movies, users = streaming_consumer.setup_alert_system(self.items, self.users)
        self.assertEqual({r.item_id for r in movies.collect()}, {10})
        self.assertEqual({r.user_id for r in users.collect()}, {1})

    def test_synthetic_events(self):
        for event in kafka_producer.generate_synthetic_events()[:50]:
            self.assertEqual(set(event), {"user_id", "item_id", "rating", "timestamp"})
            self.assertTrue(0.5 <= event["rating"] <= 5.0)


if __name__ == "__main__":
    unittest.main()
