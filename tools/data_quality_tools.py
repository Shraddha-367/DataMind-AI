import math

from contextlib import closing
from statistics import quantiles
from langchain_core.tools import tool

from tools.sql_tools import get_connection


# Allowed database tables and required columns

TABLE_COLUMNS = {
    "customers": [
        "customer_id", "name", "city", "segment"
    ],
    "products": [
        "product_id", "product_name",
        "category", "unit_cost"
    ],
    "sales": [
        "sale_id", "customer_id", "product_id",
        "sale_date", "quantity", "unit_price"
    ]
}


def fetch_rows(query, params=()):
    """Execute an internal read-only quality check."""

    with closing(get_connection()) as conn:
        cursor = conn.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]


# TOOL 1: Missing value detection

@tool
def check_missing_values(table_name: str) -> dict:
    """Count missing required values in an allowed table:
    customers, products or sales."""

    if table_name not in TABLE_COLUMNS:
        return {"error": "Invalid table name."}

    results = {}

    for column in TABLE_COLUMNS[table_name]:

        query = f"""
        SELECT COUNT(*) AS missing_count
        FROM {table_name}
        WHERE {column} IS NULL
        """

        rows = fetch_rows(query)

        results[column] = rows[0]["missing_count"]

    return {
        "table": table_name,
        "missing_by_column": results,
        "total_missing": sum(results.values())
    }


# TOOL 2: Duplicate detection

@tool
def check_duplicates(table_name: str) -> dict:
    """Detect potentially duplicated records using
    matching non-ID business fields."""

    if table_name not in TABLE_COLUMNS:
        return {"error": "Invalid table name."}

    columns = TABLE_COLUMNS[table_name][1:]

    group_columns = ", ".join(columns)

    query = f"""
    SELECT COUNT(*) AS duplicate_groups,
           COALESCE(SUM(record_count - 1), 0)
               AS extra_records
    FROM (
        SELECT COUNT(*) AS record_count
        FROM {table_name}
        GROUP BY {group_columns}
        HAVING COUNT(*) > 1
    )
    """

    result = fetch_rows(query)[0]

    return {
        "table": table_name,
        "duplicate_groups": result["duplicate_groups"],
        "potential_duplicate_records":
            result["extra_records"],
        "note": "Matching records require business review."
    }


# TOOL 3: Business rule validation

@tool
def check_invalid_values() -> dict:
    """Check sales quantities, prices, product costs,
    dates and required text fields for invalid values."""

    rules = {
        "invalid_quantity": """
            SELECT COUNT(*) AS count FROM sales
            WHERE typeof(quantity) != 'integer'
            OR quantity <= 0
        """,

        "invalid_unit_price": """
            SELECT COUNT(*) AS count FROM sales
            WHERE typeof(unit_price)
                NOT IN ('integer', 'real')
            OR unit_price < 0
        """,

        "invalid_unit_cost": """
            SELECT COUNT(*) AS count FROM products
            WHERE typeof(unit_cost)
                NOT IN ('integer', 'real')
            OR unit_cost < 0
        """,

        "invalid_sale_date": """
            SELECT COUNT(*) AS count FROM sales
            WHERE sale_date IS NULL
            OR date(sale_date, '+0 days') IS NULL
            OR date(sale_date, '+0 days') != sale_date
        """,

        "blank_customer_fields": """
            SELECT COUNT(*) AS count FROM customers
            WHERE trim(name) = ''
            OR trim(city) = ''
            OR trim(segment) = ''
        """,

        "blank_product_fields": """
            SELECT COUNT(*) AS count FROM products
            WHERE trim(product_name) = ''
            OR trim(category) = ''
        """
    }

    results = {}

    for rule, query in rules.items():

        results[rule] = fetch_rows(query)[0]["count"]

    return {
        "validation_results": results,
        "total_rule_violations": sum(results.values())
    }


# TOOL 4: Referential integrity

@tool
def check_referential_integrity() -> dict:
    """Check whether sales reference existing
    customers and products."""

    customer_query = """
        SELECT COUNT(*) AS count
        FROM sales s
        LEFT JOIN customers c
            ON s.customer_id = c.customer_id
        WHERE c.customer_id IS NULL
    """

    product_query = """
        SELECT COUNT(*) AS count
        FROM sales s
        LEFT JOIN products p
            ON s.product_id = p.product_id
        WHERE p.product_id IS NULL
    """

    invalid_customers = fetch_rows(
        customer_query
    )[0]["count"]

    invalid_products = fetch_rows(
        product_query
    )[0]["count"]

    return {
        "invalid_customer_references": invalid_customers,
        "invalid_product_references": invalid_products,
        "total_invalid_references":
            invalid_customers + invalid_products
    }


# TOOL 5: Statistical outlier detection

@tool
def detect_quantity_outliers() -> dict:
    """Detect potential sales quantity outliers using
    the IQR method separately for each product."""

    rows = fetch_rows("""
        SELECT sale_id, product_id, quantity
        FROM sales
        WHERE typeof(quantity) = 'integer'
        AND quantity > 0
    """)

    groups = {}

    for row in rows:

        groups.setdefault(
            row["product_id"], []
        ).append(row)

    results = []

    for product_id, records in groups.items():

        values = [
            row["quantity"] for row in records
        ]

        if len(values) < 4:

            results.append({
                "product_id": product_id,
                "status": "insufficient_data",
                "observations": len(values)
            })

            continue

        q1, median, q3 = quantiles(
            values,
            n=4,
            method="inclusive"
        )

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = [
            row for row in records
            if row["quantity"] < lower
            or row["quantity"] > upper
        ]

        results.append({
            "product_id": product_id,
            "status": "checked",
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": len(outliers),
            "outliers": outliers[:20]
        })

    return {
        "method": "IQR by product",
        "results": results,
        "note": "Outliers are not necessarily errors."
    }


# TOOL 6: Consolidated data quality audit

@tool
def generate_quality_report() -> dict:
    """Run all data quality checks and generate
    a consolidated database quality report."""

    missing = []
    duplicates = []
    record_counts = {}

    for table in TABLE_COLUMNS:

        count = fetch_rows(
            f"SELECT COUNT(*) AS count FROM {table}"
        )[0]["count"]

        record_counts[table] = count

        missing.append(
            check_missing_values.invoke({
                "table_name": table
            })
        )

        duplicates.append(
            check_duplicates.invoke({
                "table_name": table
            })
        )

    validity = check_invalid_values.invoke({})
    integrity = check_referential_integrity.invoke({})
    outliers = detect_quantity_outliers.invoke({})

    total_missing = sum(
        item["total_missing"] for item in missing
    )

    total_duplicates = sum(
        item["potential_duplicate_records"]
        for item in duplicates
    )

    total_outliers = sum(
        item.get("outlier_count", 0)
        for item in outliers["results"]
    )

    # Rule-level pass/fail score
    checks = {
        "non_empty_tables": all(
            count > 0
            for count in record_counts.values()
        ),
        "completeness": total_missing == 0,
        "validity":
            validity["total_rule_violations"] == 0,
        "referential_integrity":
            integrity["total_invalid_references"] == 0
    }

    passed = sum(checks.values())

    score = round(
        passed / len(checks) * 100,
        2
    )

    critical_pass = all(checks.values())

    if not critical_pass:
        status = "FAIL"

    elif total_duplicates or total_outliers:
        status = "REVIEW_REQUIRED"

    else:
        status = "PASS"

    return {
        "quality_score": score,
        "status": status,
        "critical_checks": checks,
        "record_counts": record_counts,
        "missing_values": missing,
        "potential_duplicates": duplicates,
        "validity": validity,
        "referential_integrity": integrity,
        "outlier_analysis": outliers,
        "limitations": [
            "Score measures selected rules only.",
            "Real-world accuracy is not verified.",
            "Outliers may be legitimate observations.",
            "Data freshness is not evaluated.",
            "Insufficient samples limit outlier detection."
        ]
    }
