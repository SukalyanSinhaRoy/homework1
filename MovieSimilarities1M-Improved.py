import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    collect_list,
    udf,
    broadcast
)
from pyspark.sql.types import StructType, StructField
from pyspark.sql.types import IntegerType, FloatType, DoubleType
from math import sqrt

# -----------------------------------------
# Create Spark Session
# -----------------------------------------
spark = SparkSession.builder \
    .appName("MovieSimilaritiesDataFrame") \
    .config("spark.driver.memory", "5g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# -----------------------------------------
# Paths
# -----------------------------------------
MOVIES_PATH = "./ml-100k/u.item"
RATINGS_PATH = "./ml-100k/u.data"

# -----------------------------------------
# Load Movie Names
# -----------------------------------------
movies = spark.read \
    .option("delimiter", "|") \
    .csv(MOVIES_PATH) \
    .select(
        col("_c0").cast("int").alias("movieID"),
        col("_c1").alias("title")
    )

# -----------------------------------------
# Load Ratings
# -----------------------------------------
ratings = spark.read \
    .option("delimiter", "\t") \
    .csv(RATINGS_PATH) \
    .select(
        col("_c0").cast("int").alias("userID"),
        col("_c1").cast("int").alias("movieID"),
        col("_c2").cast("float").alias("rating")
    )

# -----------------------------------------
# Self Join on userID
# -----------------------------------------
moviePairs = ratings.alias("r1").join(
    ratings.alias("r2"),
    col("r1.userID") == col("r2.userID")
).where(
    col("r1.movieID") < col("r2.movieID")
)

# -----------------------------------------
# Group Ratings Together
# -----------------------------------------
ratingPairs = moviePairs.groupBy(
    col("r1.movieID").alias("movie1"),
    col("r2.movieID").alias("movie2")
).agg(
    collect_list("r1.rating").alias("ratings1"),
    collect_list("r2.rating").alias("ratings2")
)

# -----------------------------------------
# Cosine Similarity UDF
# -----------------------------------------
schema = StructType([
    StructField("score", DoubleType()),
    StructField("numPairs", IntegerType())
])

def cosineSimilarity(r1, r2):

    sum_xx = 0
    sum_yy = 0
    sum_xy = 0

    for x, y in zip(r1, r2):
        sum_xx += x * x
        sum_yy += y * y
        sum_xy += x * y

    denominator = sqrt(sum_xx) * sqrt(sum_yy)

    score = sum_xy / denominator if denominator else 0.0

    return (
        float(score),
        len(r1)
    )

cosineUDF = udf(cosineSimilarity, schema)

# -----------------------------------------
# Compute Similarities
# -----------------------------------------
similarities = ratingPairs.withColumn(
    "similarity",
    cosineUDF("ratings1", "ratings2")
).select(
    "movie1",
    "movie2",
    col("similarity.score").alias("score"),
    col("similarity.numPairs").alias("strength")
)

# Save as Parquet instead of CSV
similarities.write \
    .mode("overwrite") \
    .parquet("./movie-sims")
# -----------------------------------------
# Query Similar Movies
# -----------------------------------------
if len(sys.argv) > 1:

    movieID = int(sys.argv[1])

    results = similarities.filter(
        (
            (col("movie1") == movieID) |
            (col("movie2") == movieID)
        ) &
        (col("score") > 0.97) &
        (col("strength") > 50)
    ).orderBy(col("score").desc())

    movieNames = broadcast(movies)

    finalResults = results \
        .join(movieNames,
              results.movie2 == movieNames.movieID,
              "left")

    finalResults.show(10, False)

spark.stop()