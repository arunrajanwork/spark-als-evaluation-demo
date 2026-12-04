"""Train Spark ALS locally and report errors alongside prediction coverage."""
import argparse
import math

from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, functions as F, types as T

RATINGS = T.StructType([
    T.StructField("user", T.IntegerType(), False),
    T.StructField("movie", T.IntegerType(), False),
    T.StructField("rating", T.DoubleType(), False),
])


def synthetic_split(spark):
    # Two cohorts prefer different genres. Jitter avoids perfectly identical users.
    users = spark.range(1, 25).select(F.col("id").cast("int").alias("user"))
    movies = spark.range(1, 17).select(F.col("id").cast("int").alias("movie"))
    rows = users.crossJoin(movies).withColumn(
        "rating",
        F.when(F.col("user") % 2 == F.col("movie") % 2, 4.4).otherwise(2.1)
        + ((F.col("user") * F.col("movie")) % 5 - 2) / 10,
    )
    held_out = (F.col("user") + F.col("movie") * 2) % 5 == 0
    # A user with no training history makes the coverage question observable.
    cold = spark.range(1).select(
        F.lit(99).alias("user"), F.lit(1).alias("movie"), F.lit(4.0).alias("rating")
    )
    return rows.where(~held_out), rows.where(held_out).unionByName(cold)


def load_ratings(spark, path):
    return spark.read.schema(RATINGS).option("header", True).option(
        "enforceSchema", False
    ).option("mode", "FAILFAST").csv(path)


def validate_split(train, holdout):
    for name, frame in (("training", train), ("holdout", holdout)):
        if frame.take(1) == []:
            raise ValueError(f"{name} ratings are empty")
        invalid = frame.where(
            F.col("user").isNull() | F.col("movie").isNull()
            | F.col("rating").isNull() | F.isnan("rating")
            | ~F.col("rating").between(1, 5)
        )
        if invalid.take(1):
            raise ValueError(f"{name} must have integer IDs and ratings between 1 and 5")
        if frame.groupBy("user", "movie").count().where("count > 1").take(1):
            raise ValueError(f"{name} contains duplicate user/movie pairs")
    if train.join(holdout, ["user", "movie"], "left_semi").take(1):
        raise ValueError("training and holdout overlap by user/movie pair")


def evaluate(train, holdout, rank):
    model = ALS(
        userCol="user", itemCol="movie", ratingCol="rating",
        rank=rank, maxIter=10, regParam=0.09, seed=17,
        numUserBlocks=2, numItemBlocks=2,
        coldStartStrategy="nan",
    ).fit(train)
    predicted = model.transform(holdout)
    scored = predicted.where(F.col("prediction").isNotNull() & ~F.isnan("prediction"))
    mean = train.agg(F.avg("rating")).first()[0]
    summary = scored.agg(
        F.count("*").alias("count"),
        F.avg(F.pow(F.col("rating") - F.col("prediction"), 2)).alias("als_error"),
        F.avg(F.pow(F.col("rating") - F.lit(mean), 2)).alias("baseline_error"),
    ).first()
    held_out = holdout.count()
    count = summary["count"]
    print(f"Held out: {held_out}; scored: {count}; coverage: {count / held_out:.1%}")
    if not count:
        return
    print(f"Training mean baseline RMSE on scored rows: {math.sqrt(summary['baseline_error']):.4f}")
    print(f"ALS RMSE on the same rows: {math.sqrt(summary['als_error']):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", help="training CSV with header user,movie,rating")
    parser.add_argument("--holdout", help="holdout CSV with header user,movie,rating")
    parser.add_argument("--rank", type=int, default=2, help="number of latent factors")
    args = parser.parse_args()
    if (args.train is None) != (args.holdout is None):
        parser.error("provide both --train and --holdout")
    if args.rank < 1:
        parser.error("--rank must be positive")
    spark = (
        SparkSession.builder.master("local[2]").appName("als-evaluation")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        if args.train is None:
            train, holdout = synthetic_split(spark)
        else:
            train, holdout = load_ratings(spark, args.train), load_ratings(spark, args.holdout)
        validate_split(train, holdout)
        evaluate(train, holdout, args.rank)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
