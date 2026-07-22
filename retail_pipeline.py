from __future__ import annotations

import argparse
import re
from typing import Iterable

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.window import Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DecimalType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


DEFAULT_BUCKET = "s3://project2-994327025820-us-east-2-an"
DEFAULT_CATALOG = "glue_catalog"
DEFAULT_DATABASE = "retail_iceberg"

NULL_TEXT_VALUES = ["", "null", "n/a", "na", "none", "-", "?"]
MAX_LOYALTY_POINTS = 100000

CUSTOMER_COLUMNS = [
    "customer_id",
    "first_name",
    "last_name",
    "email",
    "phone",
    "signup_date",
    "country",
    "state",
    "postal_code",
    "is_active",
    "loyalty_points",
]

PRODUCT_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "brand",
    "price",
    "cost",
    "stock_quantity",
    "weight_kg",
    "created_date",
    "is_active",
]

ORDER_COLUMNS = [
    "order_id",
    "customer_id",
    "product_id",
    "order_date",
    "ship_date",
    "quantity",
    "unit_price",
    "discount_pct",
    "total_amount",
    "payment_method",
    "order_status",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retail PySpark and Iceberg pipeline")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    return parser.parse_args()


def validate_identifier(value: str, name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{name} must contain only letters, numbers, and underscores")
    return value


def s3_path(bucket: str, suffix: str) -> str:
    return f"{bucket.rstrip('/')}/{suffix.lstrip('/')}"


def build_spark(warehouse: str, catalog: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName("RetailDataPipeline")
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        .config(
            f"spark.sql.catalog.{catalog}",
            "org.apache.iceberg.spark.SparkCatalog",
        )
        .config(f"spark.sql.catalog.{catalog}.type", "glue")
        .config(f"spark.sql.catalog.{catalog}.warehouse", warehouse)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
        .getOrCreate()
    )


def string_schema(columns: Iterable[str]) -> StructType:
    return StructType([StructField(name, StringType(), True) for name in columns])


def read_raw_csv(spark: SparkSession, path: str, columns: list[str]) -> DataFrame:
    return (
        spark.read
        .schema(string_schema(columns))
        .option("header", True)
        .option("mode", "PERMISSIVE")
        .option("quote", '"')
        .option("escape", '"')
        .option("multiLine", False)
        .csv(path)
    )


def clean_raw_strings(df: DataFrame) -> DataFrame:
    cleaned = df

    for column_name, data_type in df.dtypes:
        if data_type != "string":
            continue

        value = F.regexp_replace(
            F.col(column_name),
            r"[\u0000-\u001F\u007F\u00A0]",
            " ",
        )
        value = F.trim(F.regexp_replace(value, r"\s+", " "))

        cleaned = cleaned.withColumn(
            column_name,
            F.when(
                F.lower(value).isin(*NULL_TEXT_VALUES),
                F.lit(None).cast("string"),
            ).otherwise(value),
        )

    return cleaned


def parse_date(column: F.Column, formats: list[str]) -> F.Column:
    return F.coalesce(*[F.to_date(column, date_format) for date_format in formats])


def parse_decimal(
    column: F.Column,
    precision: int = 18,
    scale: int = 2,
) -> F.Column:
    value = F.regexp_replace(F.trim(column), r"[$€£\s]", "")

    decimal_comma = value.rlike(r"^-?(?:\d+,\d{1,6})$")
    value = F.when(
        decimal_comma & ~value.contains("."),
        F.regexp_replace(value, ",", "."),
    ).otherwise(F.regexp_replace(value, ",", ""))

    valid_number = value.rlike(r"^-?(?:\d+(?:\.\d+)?|\.\d+)$")

    return F.when(
        valid_number,
        value.cast(DecimalType(precision, scale)),
    ).otherwise(F.lit(None).cast(DecimalType(precision, scale)))


def parse_integer(column: F.Column) -> F.Column:
    value = F.trim(column)
    return F.when(
        value.rlike(r"^-?\d+$"),
        value.cast(IntegerType()),
    ).otherwise(F.lit(None).cast(IntegerType()))


def parse_boolean(column: F.Column) -> F.Column:
    value = F.lower(F.trim(column))

    return (
        F.when(value.isin("true", "yes", "y", "1", "t"), F.lit(True))
        .when(value.isin("false", "no", "n", "0", "f"), F.lit(False))
        .otherwise(F.lit(None).cast("boolean"))
    )


def failure_reason(*conditions_and_messages: tuple[F.Column, str]) -> F.Column:
    messages = [
        F.when(condition, F.lit(message))
        for condition, message in conditions_and_messages
    ]
    return F.concat_ws("; ", *messages)


def add_loaded_at(df: DataFrame) -> DataFrame:
    return df.withColumn("loaded_at", F.current_timestamp())


def normalize_country(column: F.Column) -> F.Column:
    value = F.lower(F.trim(column))

    return (
        F.when(
            value.isin(
                "usa",
                "us",
                "u.s.a.",
                "united states",
                "united states of america",
            ),
            F.lit("United States"),
        )
        .when(value == "canada", F.lit("Canada"))
        .when(value == "mexico", F.lit("Mexico"))
        .otherwise(F.initcap(F.trim(column)))
    )


def normalize_state(column: F.Column) -> F.Column:
    value = F.lower(F.trim(column))

    return (
        F.when(value == "minnesota", F.lit("MN"))
        .when(value == "wisconsin", F.lit("WI"))
        .when(value == "ontario", F.lit("ON"))
        .otherwise(F.upper(F.regexp_replace(F.trim(column), r"[^A-Za-z]", "")))
    )


def normalize_brand(column: F.Column) -> F.Column:
    value = F.lower(F.trim(column))

    return (
        F.when(value == "ikea", F.lit("IKEA"))
        .when(value == "lg", F.lit("LG"))
        .when(value == "bic", F.lit("BIC"))
        .when(value == "jbl", F.lit("JBL"))
        .otherwise(F.initcap(F.trim(column)))
    )


def normalize_payment_method(column: F.Column) -> F.Column:
    value = F.lower(F.regexp_replace(F.trim(column), r"\s+", " "))

    return (
        F.when(value.isin("credit card", "visa", "mastercard", "master card"), "Credit Card")
        .when(value.isin("debit", "debit card"), "Debit Card")
        .when(value == "paypal", "PayPal")
        .when(value == "apple pay", "Apple Pay")
        .when(value == "google pay", "Google Pay")
        .when(value == "cash", "Cash")
        .otherwise(F.initcap(F.trim(column)))
    )


def clean_customers(raw_df: DataFrame) -> tuple[DataFrame, DataFrame, int]:
    df = clean_raw_strings(raw_df)

    df = (
        df.withColumn("raw_email", F.col("email"))
        .withColumn("raw_phone", F.col("phone"))
        .withColumn("raw_signup_date", F.col("signup_date"))
        .withColumn("raw_postal_code", F.col("postal_code"))
        .withColumn("raw_is_active", F.col("is_active"))
        .withColumn("raw_loyalty_points", F.col("loyalty_points"))
    )

    original_email = F.col("raw_email")
    original_phone = F.col("raw_phone")
    original_signup_date = F.col("raw_signup_date")
    original_postal_code = F.col("raw_postal_code")
    original_is_active = F.col("raw_is_active")
    original_loyalty_points = F.col("raw_loyalty_points")

    email_valid = original_email.rlike(
        r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
        r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
    )

    phone_digits = F.regexp_replace(original_phone, r"\D", "")
    phone_digits = F.when(
        (F.length(phone_digits) == 11) & phone_digits.startswith("1"),
        F.substring(phone_digits, 2, 10),
    ).otherwise(phone_digits)
    phone_valid = F.length(phone_digits) == 10

    signup_date = parse_date(
        original_signup_date,
        ["yyyy-MM-dd", "yyyy/MM/dd", "dd-MM-yyyy", "dd/MM/yyyy", "MM-dd-yyyy"],
    )

    country = normalize_country(F.col("country"))
    state = normalize_state(F.col("state"))
    postal_code = F.upper(F.regexp_replace(original_postal_code, r"\s+", ""))

    postal_valid = (
        F.when(
            country == "United States",
            postal_code.rlike(r"^\d{5}(?:-\d{4})?$"),
        )
        .when(
            country == "Canada",
            postal_code.rlike(r"^[A-Z]\d[A-Z]\d[A-Z]\d$"),
        )
        .when(country == "Mexico", postal_code.rlike(r"^\d{5}$"))
        .otherwise(postal_code.rlike(r"^[A-Z0-9-]{3,10}$"))
    )

    parsed_active = parse_boolean(original_is_active)
    parsed_loyalty = parse_integer(original_loyalty_points)

    quality_notes = failure_reason(
        (
            original_email.isNotNull() & ~F.coalesce(email_valid, F.lit(False)),
            "invalid email removed",
        ),
        (
            original_phone.isNotNull() & ~F.coalesce(phone_valid, F.lit(False)),
            "invalid phone removed",
        ),
        (
            original_signup_date.isNotNull() & signup_date.isNull(),
            "invalid signup date removed",
        ),
        (
            original_postal_code.isNotNull() & ~F.coalesce(postal_valid, F.lit(False)),
            "invalid postal code removed",
        ),
        (
            original_is_active.isNotNull() & parsed_active.isNull(),
            "invalid active flag changed to false",
        ),
        (
            parsed_loyalty.isNull()
            | (parsed_loyalty < 0)
            | (parsed_loyalty > MAX_LOYALTY_POINTS),
            "invalid loyalty points changed to zero",
        ),
    )

    df = (
        df.withColumn("first_name", F.initcap(F.col("first_name")))
        .withColumn("last_name", F.initcap(F.col("last_name")))
        .withColumn(
            "email",
            F.when(email_valid, F.lower(original_email)).otherwise(
                F.lit(None).cast("string")
            ),
        )
        .withColumn(
            "phone",
            F.when(phone_valid, phone_digits).otherwise(F.lit(None).cast("string")),
        )
        .withColumn("signup_date", signup_date)
        .withColumn("country", country)
        .withColumn("state", state)
        .withColumn(
            "postal_code",
            F.when(postal_valid, postal_code).otherwise(F.lit(None).cast("string")),
        )
        .withColumn("is_active", F.coalesce(parsed_active, F.lit(False)))
        .withColumn(
            "loyalty_points",
            F.when(
                parsed_loyalty.isNull()
                | (parsed_loyalty < 0)
                | (parsed_loyalty > MAX_LOYALTY_POINTS),
                F.lit(0),
            ).otherwise(parsed_loyalty),
        )
        .withColumn("quality_notes", quality_notes)
    )

    completeness = (
        F.col("email").isNotNull().cast("int")
        + F.col("phone").isNotNull().cast("int")
        + F.col("signup_date").isNotNull().cast("int")
        + F.col("postal_code").isNotNull().cast("int")
    )

    window = Window.partitionBy("customer_id").orderBy(
        completeness.desc(),
        F.col("email").asc_nulls_last(),
    )

    df = df.withColumn("_row_number", F.row_number().over(window))
    duplicate_count = df.filter(F.col("_row_number") > 1).count()

    duplicate_rows = (
        df.filter(F.col("_row_number") > 1)
        .drop("_row_number")
        .withColumn("rejection_reason", F.lit("duplicate customer_id"))
    )

    candidates = df.filter(F.col("_row_number") == 1).drop("_row_number")

    customer_id_valid = F.col("customer_id").rlike(r"^\d{4,}$")
    rejection_reason = failure_reason(
        (
            ~F.coalesce(customer_id_valid, F.lit(False)),
            "invalid customer_id",
        ),
        (F.col("first_name").isNull(), "missing first_name"),
        (F.col("last_name").isNull(), "missing last_name"),
    )

    candidates = candidates.withColumn("rejection_reason", rejection_reason)

    rejected = (
        candidates.filter(F.col("rejection_reason") != "")
        .unionByName(duplicate_rows, allowMissingColumns=True)
    )

    clean = (
        candidates.filter(F.col("rejection_reason") == "")
        .drop("rejection_reason")
        .withColumn(
            "full_name",
            F.concat_ws(" ", F.col("first_name"), F.col("last_name")),
        )
        .select(
            "customer_id",
            "first_name",
            "last_name",
            "full_name",
            "email",
            "phone",
            "signup_date",
            "country",
            "state",
            "postal_code",
            "is_active",
            "loyalty_points",
            "quality_notes",
        )
    )

    return add_loaded_at(clean), add_loaded_at(rejected), duplicate_count


def clean_products(raw_df: DataFrame) -> tuple[DataFrame, DataFrame, int]:
    df = clean_raw_strings(raw_df)

    df = (
        df.withColumn("raw_price", F.col("price"))
        .withColumn("raw_cost", F.col("cost"))
        .withColumn("raw_stock_quantity", F.col("stock_quantity"))
        .withColumn("raw_weight_kg", F.col("weight_kg"))
        .withColumn("raw_created_date", F.col("created_date"))
        .withColumn("raw_is_active", F.col("is_active"))
    )

    raw_price = F.col("raw_price")
    raw_cost = F.col("raw_cost")
    raw_stock = F.col("raw_stock_quantity")
    raw_weight = F.col("raw_weight_kg")
    raw_created_date = F.col("raw_created_date")
    raw_active = F.col("raw_is_active")

    price = parse_decimal(raw_price)
    cost = parse_decimal(raw_cost)
    stock_quantity = parse_integer(raw_stock)
    weight_kg = parse_decimal(raw_weight, 10, 3)
    created_date = parse_date(
        raw_created_date,
        ["yyyy-MM-dd", "yyyy/MM/dd", "dd-MM-yyyy", "MM-dd-yyyy"],
    )
    is_active = parse_boolean(raw_active)

    quality_notes = failure_reason(
        (
            raw_stock.isNotNull() & (stock_quantity.isNull() | (stock_quantity < 0)),
            "invalid stock quantity changed to zero",
        ),
        (
            raw_weight.isNotNull() & (weight_kg.isNull() | (weight_kg <= 0)),
            "invalid weight removed",
        ),
        (
            raw_created_date.isNotNull() & created_date.isNull(),
            "invalid created date removed",
        ),
        (
            raw_active.isNotNull() & is_active.isNull(),
            "invalid active flag changed to false",
        ),
        (
            price.isNotNull() & cost.isNotNull() & (cost > price),
            "cost is greater than price",
        ),
    )

    df = (
        df.withColumn("product_name", F.initcap(F.col("product_name")))
        .withColumn("category", F.initcap(F.col("category")))
        .withColumn("brand", normalize_brand(F.col("brand")))
        .withColumn("price", price)
        .withColumn("cost", cost)
        .withColumn(
            "stock_quantity",
            F.when(
                stock_quantity.isNull() | (stock_quantity < 0),
                F.lit(0),
            ).otherwise(stock_quantity),
        )
        .withColumn(
            "weight_kg",
            F.when(weight_kg > 0, weight_kg).otherwise(
                F.lit(None).cast(DecimalType(10, 3))
            ),
        )
        .withColumn("created_date", created_date)
        .withColumn("is_active", F.coalesce(is_active, F.lit(False)))
        .withColumn("quality_notes", quality_notes)
    )

    completeness = (
        F.col("price").isNotNull().cast("int")
        + F.col("cost").isNotNull().cast("int")
        + F.col("created_date").isNotNull().cast("int")
        + F.col("brand").isNotNull().cast("int")
    )

    window = Window.partitionBy("product_id").orderBy(
        completeness.desc(),
        F.col("product_name").asc_nulls_last(),
    )

    df = df.withColumn("_row_number", F.row_number().over(window))
    duplicate_count = df.filter(F.col("_row_number") > 1).count()

    duplicate_rows = (
        df.filter(F.col("_row_number") > 1)
        .drop("_row_number")
        .withColumn("rejection_reason", F.lit("duplicate product_id"))
    )

    candidates = df.filter(F.col("_row_number") == 1).drop("_row_number")

    product_id_valid = F.col("product_id").rlike(r"^P\d{4}$")
    rejection_reason = failure_reason(
        (
            ~F.coalesce(product_id_valid, F.lit(False)),
            "invalid product_id",
        ),
        (F.col("product_name").isNull(), "missing product_name"),
        (F.col("price").isNull() | (F.col("price") <= 0), "invalid price"),
        (F.col("cost").isNull() | (F.col("cost") < 0), "invalid cost"),
    )

    candidates = candidates.withColumn("rejection_reason", rejection_reason)

    rejected = (
        candidates.filter(F.col("rejection_reason") != "")
        .unionByName(duplicate_rows, allowMissingColumns=True)
    )

    clean = (
        candidates.filter(F.col("rejection_reason") == "")
        .drop("rejection_reason")
        .withColumn(
            "margin_amount",
            F.round(F.col("price") - F.col("cost"), 2).cast(DecimalType(18, 2)),
        )
        .withColumn(
            "margin_pct",
            F.when(
                F.col("price") > 0,
                F.round(
                    ((F.col("price") - F.col("cost")) / F.col("price")) * 100,
                    2,
                ),
            ).cast(DecimalType(7, 2)),
        )
        .select(
            "product_id",
            "product_name",
            "category",
            "brand",
            "price",
            "cost",
            "margin_amount",
            "margin_pct",
            "stock_quantity",
            "weight_kg",
            "created_date",
            "is_active",
            "quality_notes",
        )
    )

    return add_loaded_at(clean), add_loaded_at(rejected), duplicate_count


def clean_orders(
    raw_df: DataFrame,
    customers: DataFrame,
    products: DataFrame,
) -> tuple[DataFrame, DataFrame, int]:
    df = clean_raw_strings(raw_df)

    df = (
        df.withColumn("raw_order_date", F.col("order_date"))
        .withColumn("raw_ship_date", F.col("ship_date"))
        .withColumn("raw_quantity", F.col("quantity"))
        .withColumn("raw_unit_price", F.col("unit_price"))
        .withColumn("raw_discount_pct", F.col("discount_pct"))
        .withColumn("raw_total_amount", F.col("total_amount"))
    )

    raw_order_date = F.col("raw_order_date")
    raw_ship_date = F.col("raw_ship_date")
    raw_quantity = F.col("raw_quantity")
    raw_unit_price = F.col("raw_unit_price")
    raw_discount = F.col("raw_discount_pct")
    raw_total = F.col("raw_total_amount")

    order_date = parse_date(
        raw_order_date,
        ["yyyy-MM-dd", "yyyy/MM/dd", "MM-dd-yyyy", "MM/dd/yyyy", "dd-MM-yyyy"],
    )
    ship_date = parse_date(
        raw_ship_date,
        ["yyyy-MM-dd", "yyyy/MM/dd", "MM-dd-yyyy", "MM/dd/yyyy", "dd-MM-yyyy"],
    )
    quantity = parse_integer(raw_quantity)
    source_unit_price = parse_decimal(raw_unit_price)
    parsed_discount = parse_decimal(raw_discount, 7, 2)
    discount_pct = F.coalesce(parsed_discount, F.lit(0).cast(DecimalType(7, 2)))
    source_total_amount = parse_decimal(raw_total)

    df = (
        df.withColumn("order_date", order_date)
        .withColumn("ship_date", ship_date)
        .withColumn("quantity", quantity)
        .withColumn("source_unit_price", source_unit_price)
        .withColumn("discount_pct", discount_pct)
        .withColumn("source_total_amount", source_total_amount)
        .withColumn(
            "payment_method",
            normalize_payment_method(F.col("payment_method")),
        )
        .withColumn("order_status", F.initcap(F.lower(F.col("order_status"))))
    )

    customer_keys = customers.select(
        F.col("customer_id").alias("_valid_customer_id")
    )
    product_lookup = products.select(
        F.col("product_id").alias("_valid_product_id"),
        F.col("price").alias("_product_price"),
    )

    df = (
        df.join(
            customer_keys,
            df.customer_id == customer_keys._valid_customer_id,
            "left",
        )
        .join(
            product_lookup,
            df.product_id == product_lookup._valid_product_id,
            "left",
        )
    )

    unit_price = F.when(
        F.col("source_unit_price") > 0,
        F.col("source_unit_price"),
    ).otherwise(F.col("_product_price"))

    gross_amount = F.round(
        F.col("quantity") * unit_price,
        2,
    ).cast(DecimalType(18, 2))

    total_amount = F.round(
        gross_amount
        * (F.lit(1) - (F.col("discount_pct") / F.lit(100))),
        2,
    ).cast(DecimalType(18, 2))

    discount_amount = F.round(
        gross_amount - total_amount,
        2,
    ).cast(DecimalType(18, 2))

    amount_difference = F.when(
        F.col("source_total_amount").isNotNull(),
        F.round(F.abs(F.col("source_total_amount") - total_amount), 2),
    ).cast(DecimalType(18, 2))

    quality_notes = failure_reason(
        (
            raw_discount.isNotNull() & parsed_discount.isNull(),
            "invalid discount changed to zero",
        ),
        (
            (
                F.col("source_unit_price").isNull()
                | (F.col("source_unit_price") <= 0)
            )
            & F.col("_product_price").isNotNull(),
            "invalid unit price replaced with product price",
        ),
        (
            F.col("source_total_amount").isNull(),
            "missing total amount recalculated",
        ),
        (
            amount_difference > F.lit(0.02),
            "source total did not match calculated total",
        ),
    )

    df = (
        df.withColumn("unit_price", unit_price.cast(DecimalType(18, 2)))
        .withColumn("gross_amount", gross_amount)
        .withColumn("discount_amount", discount_amount)
        .withColumn("total_amount", total_amount)
        .withColumn("amount_difference", amount_difference)
        .withColumn("quality_notes", quality_notes)
        .withColumn(
            "days_to_ship",
            F.when(
                F.col("ship_date").isNotNull() & F.col("order_date").isNotNull(),
                F.datediff(F.col("ship_date"), F.col("order_date")),
            ),
        )
    )

    completeness = (
        F.col("order_date").isNotNull().cast("int")
        + F.col("quantity").isNotNull().cast("int")
        + F.col("unit_price").isNotNull().cast("int")
        + F.col("_valid_customer_id").isNotNull().cast("int")
        + F.col("_valid_product_id").isNotNull().cast("int")
    )

    window = Window.partitionBy("order_id").orderBy(
        completeness.desc(),
        F.col("order_date").asc_nulls_last(),
    )

    df = df.withColumn("_row_number", F.row_number().over(window))
    duplicate_count = df.filter(F.col("_row_number") > 1).count()

    duplicate_rows = (
        df.filter(F.col("_row_number") > 1)
        .drop("_row_number")
        .withColumn("rejection_reason", F.lit("duplicate order_id"))
    )

    candidates = df.filter(F.col("_row_number") == 1).drop("_row_number")

    customer_id_format_valid = F.col("customer_id").rlike(r"^\d{4,}$")
    product_id_format_valid = F.col("product_id").rlike(r"^P\d{4}$")
    order_id_valid = F.col("order_id").rlike(r"^\d+$")
    valid_status = F.col("order_status").isin(
        "Pending",
        "Processing",
        "Shipped",
        "Delivered",
        "Cancelled",
        "Returned",
    )
    shipped_status = F.col("order_status").isin("Shipped", "Delivered")

    rejection_reason = failure_reason(
        (
            ~F.coalesce(order_id_valid, F.lit(False)),
            "invalid order_id",
        ),
        (
            ~F.coalesce(customer_id_format_valid, F.lit(False)),
            "invalid customer_id",
        ),
        (
            customer_id_format_valid
            & F.col("_valid_customer_id").isNull(),
            "customer_id not found",
        ),
        (
            ~F.coalesce(product_id_format_valid, F.lit(False)),
            "invalid product_id",
        ),
        (
            product_id_format_valid
            & F.col("_valid_product_id").isNull(),
            "product_id not found",
        ),
        (F.col("order_date").isNull(), "invalid order_date"),
        (
            F.col("quantity").isNull() | (F.col("quantity") <= 0),
            "quantity must be greater than zero",
        ),
        (
            F.col("unit_price").isNull() | (F.col("unit_price") <= 0),
            "unit_price must be greater than zero",
        ),
        (
            F.col("discount_pct").isNull()
            | (F.col("discount_pct") < 0)
            | (F.col("discount_pct") > 100),
            "discount_pct must be between 0 and 100",
        ),
        (
            F.col("ship_date").isNotNull()
            & F.col("order_date").isNotNull()
            & (F.col("ship_date") < F.col("order_date")),
            "ship_date is before order_date",
        ),
        (
            shipped_status & F.col("ship_date").isNull(),
            "shipped order is missing ship_date",
        ),
        (
            F.col("payment_method").isNull(),
            "missing payment_method",
        ),
        (
            ~F.coalesce(valid_status, F.lit(False)),
            "invalid order_status",
        ),
    )

    candidates = candidates.withColumn("rejection_reason", rejection_reason)

    rejected = (
        candidates.filter(F.col("rejection_reason") != "")
        .unionByName(duplicate_rows, allowMissingColumns=True)
    )

    clean = (
        candidates.filter(F.col("rejection_reason") == "")
        .drop(
            "rejection_reason",
            "_valid_customer_id",
            "_valid_product_id",
            "_product_price",
        )
        .select(
            "order_id",
            "customer_id",
            "product_id",
            "order_date",
            "ship_date",
            "quantity",
            "unit_price",
            "discount_pct",
            "gross_amount",
            "discount_amount",
            "total_amount",
            "source_total_amount",
            "amount_difference",
            "payment_method",
            "order_status",
            "days_to_ship",
            "quality_notes",
        )
    )

    rejected = rejected.drop(
        "_valid_customer_id",
        "_valid_product_id",
        "_product_price",
    )

    return add_loaded_at(clean), add_loaded_at(rejected), duplicate_count


def create_curated_tables(
    customers: DataFrame,
    products: DataFrame,
    orders: DataFrame,
) -> dict[str, DataFrame]:
    customer_fields = customers.select(
        "customer_id",
        "full_name",
        "country",
        "state",
    )

    product_fields = products.select(
        "product_id",
        "product_name",
        "category",
        "brand",
        F.col("cost").alias("unit_cost"),
    )

    sales = (
        orders.join(customer_fields, "customer_id", "left")
        .join(product_fields, "product_id", "left")
        .withColumn(
            "estimated_cost",
            F.round(
                F.col("quantity") * F.col("unit_cost"),
                2,
            ).cast(DecimalType(18, 2)),
        )
        .withColumn(
            "estimated_profit",
            F.round(
                F.col("total_amount") - F.col("estimated_cost"),
                2,
            ).cast(DecimalType(18, 2)),
        )
        .withColumn(
            "recognized_revenue",
            F.when(
                F.col("order_status").isin("Delivered", "Shipped"),
                F.col("total_amount"),
            )
            .otherwise(F.lit(0))
            .cast(DecimalType(18, 2)),
        )
        .select(
            "order_id",
            "order_date",
            "ship_date",
            "customer_id",
            "full_name",
            "country",
            "state",
            "product_id",
            "product_name",
            "category",
            "brand",
            "quantity",
            "unit_price",
            "discount_pct",
            "gross_amount",
            "discount_amount",
            "total_amount",
            "recognized_revenue",
            "unit_cost",
            "estimated_cost",
            "estimated_profit",
            "payment_method",
            "order_status",
            "days_to_ship",
        )
    )

    sales_by_product = (
        sales.groupBy(
            "product_id",
            "product_name",
            "category",
            "brand",
        )
        .agg(
            F.countDistinct("order_id").alias("order_count"),
            F.sum("quantity").alias("units_sold"),
            F.round(F.sum("total_amount"), 2)
            .cast(DecimalType(18, 2))
            .alias("order_value"),
            F.round(F.sum("recognized_revenue"), 2)
            .cast(DecimalType(18, 2))
            .alias("recognized_revenue"),
            F.round(F.sum("estimated_profit"), 2)
            .cast(DecimalType(18, 2))
            .alias("estimated_profit"),
        )
    )

    sales_by_customer = (
        sales.groupBy(
            "customer_id",
            "full_name",
            "country",
            "state",
        )
        .agg(
            F.countDistinct("order_id").alias("order_count"),
            F.sum("quantity").alias("units_purchased"),
            F.round(F.sum("total_amount"), 2)
            .cast(DecimalType(18, 2))
            .alias("order_value"),
            F.round(F.sum("recognized_revenue"), 2)
            .cast(DecimalType(18, 2))
            .alias("recognized_revenue"),
        )
    )

    monthly_sales = (
        sales.withColumn(
            "order_month",
            F.trunc(F.col("order_date"), "month"),
        )
        .groupBy("order_month")
        .agg(
            F.countDistinct("order_id").alias("order_count"),
            F.sum("quantity").alias("units_sold"),
            F.round(F.sum("total_amount"), 2)
            .cast(DecimalType(18, 2))
            .alias("order_value"),
            F.round(F.sum("recognized_revenue"), 2)
            .cast(DecimalType(18, 2))
            .alias("recognized_revenue"),
            F.round(F.sum("estimated_profit"), 2)
            .cast(DecimalType(18, 2))
            .alias("estimated_profit"),
        )
        .orderBy("order_month")
    )

    return {
        "curated_sales": add_loaded_at(sales),
        "sales_by_product": add_loaded_at(sales_by_product),
        "sales_by_customer": add_loaded_at(sales_by_customer),
        "monthly_sales": add_loaded_at(monthly_sales),
    }


def write_iceberg(
    df: DataFrame,
    catalog: str,
    database: str,
    table_name: str,
) -> str:
    full_name = f"{catalog}.{database}.{table_name}"

    (
        df.writeTo(full_name)
        .using("iceberg")
        .tableProperty("format-version", "2")
        .tableProperty("write.format.default", "parquet")
        .createOrReplace()
    )

    return full_name


def export_csv(df: DataFrame, output_path: str) -> None:
    (
        df.write
        .mode("overwrite")
        .option("header", True)
        .option("nullValue", "")
        .option("emptyValue", "")
        .option("dateFormat", "yyyy-MM-dd")
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
        .csv(output_path)
    )


def build_quality_summary(
    spark: SparkSession,
    source_counts: dict[str, int],
    accepted_counts: dict[str, int],
    rejected_counts: dict[str, int],
    duplicate_counts: dict[str, int],
    target_counts: dict[str, int],
) -> DataFrame:
    rows = []

    for dataset in ["customers", "products", "orders"]:
        source_count = source_counts[dataset]
        accepted_count = accepted_counts[dataset]
        rejected_count = rejected_counts[dataset]
        target_count = target_counts[dataset]

        rows.append(
            (
                dataset,
                source_count,
                accepted_count,
                rejected_count,
                duplicate_counts[dataset],
                target_count,
                source_count == accepted_count + rejected_count,
                accepted_count == target_count,
            )
        )

    schema = StructType(
        [
            StructField("dataset", StringType(), False),
            StructField("source_count", LongType(), False),
            StructField("accepted_count", LongType(), False),
            StructField("rejected_count", LongType(), False),
            StructField("duplicate_count", LongType(), False),
            StructField("target_count", LongType(), False),
            StructField("source_balance_matches", BooleanType(), False),
            StructField("target_count_matches", BooleanType(), False),
        ]
    )

    return add_loaded_at(spark.createDataFrame(rows, schema=schema))


def main() -> None:
    args = parse_args()
    catalog = validate_identifier(args.catalog, "catalog")
    database = validate_identifier(args.database, "database")
    bucket = args.bucket.rstrip("/")

    warehouse = s3_path(bucket, "warehouse/")
    snowflake_stage = s3_path(bucket, "snowflake_stage/")

    spark = build_spark(warehouse, catalog)
    spark.sparkContext.setLogLevel("WARN")

    try:
        input_paths = {
            "customers": s3_path(bucket, "customers.csv"),
            "products": s3_path(bucket, "products.csv"),
            "orders": s3_path(bucket, "orders.csv"),
        }

        raw_customers = read_raw_csv(
            spark,
            input_paths["customers"],
            CUSTOMER_COLUMNS,
        )
        raw_products = read_raw_csv(
            spark,
            input_paths["products"],
            PRODUCT_COLUMNS,
        )
        raw_orders = read_raw_csv(
            spark,
            input_paths["orders"],
            ORDER_COLUMNS,
        )

        source_counts = {
            "customers": raw_customers.count(),
            "products": raw_products.count(),
            "orders": raw_orders.count(),
        }

        customers, rejected_customers, customer_duplicates = clean_customers(
            raw_customers
        )
        products, rejected_products, product_duplicates = clean_products(
            raw_products
        )
        orders, rejected_orders, order_duplicates = clean_orders(
            raw_orders,
            customers,
            products,
        )

        datasets = {
            "customers": customers.cache(),
            "products": products.cache(),
            "orders": orders.cache(),
            "rejected_customers": rejected_customers.cache(),
            "rejected_products": rejected_products.cache(),
            "rejected_orders": rejected_orders.cache(),
        }
        datasets.update(
            {
                name: df.cache()
                for name, df in create_curated_tables(
                    datasets["customers"],
                    datasets["products"],
                    datasets["orders"],
                ).items()
            }
        )

        accepted_counts = {
            "customers": datasets["customers"].count(),
            "products": datasets["products"].count(),
            "orders": datasets["orders"].count(),
        }
        rejected_counts = {
            "customers": datasets["rejected_customers"].count(),
            "products": datasets["rejected_products"].count(),
            "orders": datasets["rejected_orders"].count(),
        }
        duplicate_counts = {
            "customers": customer_duplicates,
            "products": product_duplicates,
            "orders": order_duplicates,
        }

        spark.sql(
            f"CREATE NAMESPACE IF NOT EXISTS {catalog}.{database}"
        )

        iceberg_tables = {}
        for table_name, df in datasets.items():
            iceberg_tables[table_name] = write_iceberg(
                df,
                catalog,
                database,
                table_name,
            )

        target_counts = {
            dataset: spark.table(iceberg_tables[dataset]).count()
            for dataset in ["customers", "products", "orders"]
        }

        quality_summary = build_quality_summary(
            spark,
            source_counts,
            accepted_counts,
            rejected_counts,
            duplicate_counts,
            target_counts,
        ).cache()

        quality_table = write_iceberg(
            quality_summary,
            catalog,
            database,
            "data_quality_summary",
        )

        for dataset in ["customers", "products", "orders"]:
            if accepted_counts[dataset] != target_counts[dataset]:
                raise RuntimeError(
                    f"Count validation failed for {dataset}: "
                    f"{accepted_counts[dataset]} accepted rows and "
                    f"{target_counts[dataset]} Iceberg rows"
                )

            if (
                source_counts[dataset]
                != accepted_counts[dataset] + rejected_counts[dataset]
            ):
                raise RuntimeError(
                    f"Source balance failed for {dataset}: "
                    f"{source_counts[dataset]} source rows, "
                    f"{accepted_counts[dataset]} accepted rows, and "
                    f"{rejected_counts[dataset]} rejected rows"
                )

        snowflake_exports = {
            "dim_customers": datasets["customers"],
            "dim_products": datasets["products"],
            "fact_orders": datasets["orders"],
            "curated_sales": datasets["curated_sales"],
            "agg_sales_by_product": datasets["sales_by_product"],
            "agg_sales_by_customer": datasets["sales_by_customer"],
            "agg_monthly_sales": datasets["monthly_sales"],
            "data_quality_summary": quality_summary,
        }

        for table_name, df in snowflake_exports.items():
            export_csv(
                df,
                s3_path(snowflake_stage, f"{table_name}/"),
            )

        print("\nPipeline completed successfully.")
        print(f"Iceberg namespace: {catalog}.{database}")
        print(f"Snowflake export path: {snowflake_stage}")

        spark.table(quality_table).show(truncate=False)
        datasets["curated_sales"].orderBy("order_id").show(50, truncate=False)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
