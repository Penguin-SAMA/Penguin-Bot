"""Tables shared by independently usable SQLite stores."""

# Growth writes the reflection and cursor; chat-history deletion must be able to
# snapshot and remove it even when the growth manager was never constructed.
REFLECTION_SCHEMA = """
    CREATE TABLE IF NOT EXISTS reflections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        summary TEXT NOT NULL,
        last_message_id INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_reflections_user ON reflections(user_id, id DESC);

    CREATE TABLE IF NOT EXISTS reflection_cursors (
        user_id TEXT PRIMARY KEY,
        last_message_id INTEGER NOT NULL
    );
"""
