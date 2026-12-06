import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "business.db"


def setup_database():

    connection = sqlite3.connect(DB_PATH)

    connection.execute("PRAGMA foreign_keys = ON")

    try:
        cursor = connection.cursor()

        # Create customers table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                city TEXT NOT NULL,
                segment TEXT NOT NULL
            )
        """)

        # Create products table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS products (
                product_id INTEGER PRIMARY KEY,
                product_name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_cost REAL NOT NULL
                    CHECK(unit_cost >= 0)
            )
        """)

        # Create sales table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sales (
                sale_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                sale_date TEXT NOT NULL,
                quantity INTEGER NOT NULL
                    CHECK(quantity > 0),
                unit_price REAL NOT NULL
                    CHECK(unit_price >= 0),

                FOREIGN KEY(customer_id)
                    REFERENCES customers(customer_id),

                FOREIGN KEY(product_id)
                    REFERENCES products(product_id)
            )
        """)

        # Insert customers
        customers = [
            (1, "Customer A", "Nagpur", "Retail"),
            (2, "Customer B", "Mumbai", "Premium"),
            (3, "Customer C", "Pune", "Retail"),
            (4, "Customer D", "Delhi", "Corporate"),
            (5, "Customer E", "Bangalore", "Premium")
        ]

        cursor.executemany("""
            INSERT OR IGNORE INTO customers
            VALUES (?, ?, ?, ?)
        """, customers)

        # Insert products
        products = [
            (1, "Laptop", "Electronics", 35000),
            (2, "Smartphone", "Electronics", 15000),
            (3, "Headphones", "Electronics", 1000),
            (4, "T-Shirt", "Fashion", 300),
            (5, "Shoes", "Fashion", 1200),
            (6, "Office Chair", "Furniture", 3000)
        ]

        cursor.executemany("""
            INSERT OR IGNORE INTO products
            VALUES (?, ?, ?, ?)
        """, products)

        # Insert sales transactions
        sales = [
            (1, 1, 1, "2026-10-05", 5, 50000),
            (2, 2, 2, "2026-10-08", 10, 22000),
            (3, 3, 3, "2026-10-12", 20, 2000),
            (4, 4, 4, "2026-10-15", 100, 800),
            (5, 5, 5, "2026-10-20", 30, 2500),
            (6, 4, 6, "2026-10-25", 20, 6000),

            (7, 1, 1, "2026-11-05", 3, 50000),
            (8, 2, 2, "2026-11-08", 7, 22000),
            (9, 3, 3, "2026-11-12", 15, 2000),
            (10, 4, 4, "2026-11-15", 80, 800),
            (11, 5, 5, "2026-11-20", 25, 2500),
            (12, 4, 6, "2026-11-25", 20, 6000)
        ]
        # Values ko directly SQL string mein concatenate karne ke bajay parameters ke through
        #  pass karte hain. Isse values safely bind hoti hain aur SQL injection prevent karne mein help milti hai.
        cursor.executemany("""
            INSERT OR IGNORE INTO sales
            VALUES (?, ?, ?, ?, ?, ?)
        """, sales)

        connection.commit()

        print("Database created successfully!")
        print("Database location:", DB_PATH)

        for table in ["customers", "products", "sales"]:

            count = cursor.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table}: {count} records")

    finally:
        connection.close()


if __name__ == "__main__":
    setup_database()
