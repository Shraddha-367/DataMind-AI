import sqlite3
from pathlib import Path
# Sirf system prompt mein "Don't delete data" likhna sufficient nahi hai.
#  Actual security application aur database level par enforce karni chahiye.
# Ye concept Defense in Depth kehlata hai.
DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "business.db"
)

MAX_ROWS = 100


def get_connection():

    # Open database in read-only mode
    connection = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA query_only = ON")

    return connection


def list_tables() -> list[str]:
    """List all business tables available in the database."""

    print("[TOOL EXECUTED] list_tables")

    connection = get_connection()

    try:
        rows = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        return [row["name"] for row in rows]

    finally:
        connection.close()


def get_database_schema() -> str:
    """Return the complete schema of all database tables.

    This function takes no arguments.
    Do not provide a table name or any other parameter.
    """

    print("[TOOL EXECUTED] get_database_schema")

    connection = get_connection()

    try:
        rows = connection.execute("""
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        schema = "\n\n".join(
            row["sql"] for row in rows
            if row["sql"]
        )

        return schema

    finally:
        connection.close()


def sql_authorizer(action, arg1, arg2, db, source):

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE
    }

    if action not in allowed_actions:
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_FUNCTION:
        if (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


def execute_sql(query: str) -> dict:
    """Execute a read-only SELECT or WITH query and return up to 100 rows."""

    print("[TOOL EXECUTED] execute_sql")
    print("[SQL QUERY]", query)

    query = query.strip()

    if not query.upper().startswith(("SELECT", "WITH")):
        return {
            "error": "Only read-only SELECT queries are allowed."
        }

    connection = get_connection()

    try:

        # Restrict database operations
        connection.set_authorizer(sql_authorizer)

        # Limit expensive query execution
        operations = 0

        def progress_handler():
            nonlocal operations
            operations += 1000
            return int(operations > 1000000)

        connection.set_progress_handler(
            progress_handler, 1000
        )

        cursor = connection.execute(query)

        rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(rows) > MAX_ROWS

        rows = rows[:MAX_ROWS]

        return {
            "columns": [
                column[0]
                for column in cursor.description
            ],
            "rows": [dict(row) for row in rows],
            "row_count": len(rows),
            "truncated": truncated
        }

    except sqlite3.Error as error:

        return {"error": str(error)}

    finally:
        connection.close()
