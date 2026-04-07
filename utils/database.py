import sqlite3

DB_NAME = "database.db"


def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        bank TEXT,
        amount REAL,
        is_fraud INTEGER
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        bank TEXT,
        probability REAL,
        decision TEXT
    )
    """)

    conn.commit()
    conn.close()


def insert_transaction(bank, amount, is_fraud):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("INSERT INTO transactions (bank, amount, is_fraud) VALUES (?, ?, ?)",
              (bank, amount, is_fraud))

    conn.commit()
    conn.close()


def insert_prediction(bank, probability, decision):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("INSERT INTO predictions (bank, probability, decision) VALUES (?, ?, ?)",
              (bank, probability, decision))

    conn.commit()
    conn.close()