"""Create data/enterprise_ops.db with sample logistics data.
Run: uv run python scripts/seed_db.py
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "enterprise_ops.db"

SCHEMA = """
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS inventory;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    tier        TEXT NOT NULL
);
CREATE TABLE products (
    sku        TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    category   TEXT NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE inventory (
    sku       TEXT NOT NULL REFERENCES products(sku),
    warehouse TEXT NOT NULL,
    quantity  INTEGER NOT NULL,
    PRIMARY KEY (sku, warehouse)
);
CREATE TABLE orders (
    order_id         INTEGER PRIMARY KEY,
    customer_id      INTEGER NOT NULL REFERENCES customers(customer_id),
    sku              TEXT NOT NULL REFERENCES products(sku),
    quantity         INTEGER NOT NULL,
    status           TEXT NOT NULL,
    destination_city TEXT NOT NULL,
    order_date       TEXT NOT NULL
);
"""

CUSTOMERS = [
    (1, "Cascade Logistics", "Seattle", "Gold"),
    (2, "Rainier Foods", "Tacoma", "Silver"),
    (3, "Pacific Retail Co", "Portland", "Gold"),
    (4, "Evergreen Clinics", "Spokane", "Bronze"),
    (5, "Sound Hardware", "Bellevue", "Silver"),
    (6, "Columbia Outfitters", "Vancouver", "Bronze"),
]

PRODUCTS = [
    ("SKU-90210", "Industrial Cooling Unit", "HVAC", 1850.00),
    ("SKU-10452", "Pallet Jack", "Equipment", 420.00),
    ("SKU-33018", "Thermal Shipping Box", "Packaging", 35.50),
    ("SKU-55120", "Barcode Scanner", "Electronics", 289.99),
    ("SKU-71007", "Safety Helmet", "Safety", 24.75),
    ("SKU-88341", "Forklift Battery", "Equipment", 3200.00),
]

INVENTORY = [
    ("SKU-90210", "Seattle", 42),
    ("SKU-90210", "Portland", 15),
    ("SKU-10452", "Seattle", 8),
    ("SKU-33018", "Seattle", 600),
    ("SKU-33018", "Spokane", 240),
    ("SKU-55120", "Portland", 37),
    ("SKU-71007", "Seattle", 310),
    ("SKU-71007", "Spokane", 95),
    ("SKU-88341", "Portland", 4),
    ("SKU-88341", "Seattle", 0),
]

ORDERS = [
    (4485, 2, "SKU-33018", 120, "SHIPPED", "Tacoma", "2026-11-02"),
    (4487, 3, "SKU-55120", 10, "DELIVERED", "Portland", "2026-11-03"),
    (4489, 4, "SKU-71007", 50, "SHIPPED", "Spokane", "2026-11-05"),
    (4490, 5, "SKU-10452", 2, "PENDING", "Bellevue", "2026-11-06"),
    (4492, 1, "SKU-90210", 12, "PENDING", "Seattle", "2026-11-08"),
    (4494, 6, "SKU-88341", 1, "BACKORDERED", "Vancouver", "2026-11-09"),
    (4496, 1, "SKU-33018", 200, "PENDING", "Seattle", "2026-11-10"),
    (4498, 3, "SKU-90210", 3, "SHIPPED", "Portland", "2026-11-11"),
]


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)
        conn.executemany("INSERT INTO inventory VALUES (?, ?, ?)", INVENTORY)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", ORDERS)
    total = len(CUSTOMERS) + len(PRODUCTS) + len(INVENTORY) + len(ORDERS)
    print(f"Created {DB_PATH} with {total} rows")


if __name__ == "__main__":
    main()