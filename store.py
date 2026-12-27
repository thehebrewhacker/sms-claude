"""Where everything is saved: each phone number's account, chat history and memory.

Uses Postgres (for example a free Neon database) when DATABASE_URL is set, so
nothing is lost when the app redeploys. Without DATABASE_URL it falls back to a
local SQLite file, which is handy for testing on your own computer.
"""

import os
import re
import secrets
import sqlite3
import threading
import time

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
DB_PATH = os.environ.get("DB_PATH", "conversations.db")
USE_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))

if USE_POSTGRES:
    import psycopg

    # A fresh connection for each statement. A long-lived pool got stuck after the app
    # sat idle for hours (every call then timed out), and a texting app is quiet enough
    # that opening a connection each time costs little.
    _CONNECT = {"autocommit": True, "connect_timeout": 5}
else:
    _sqlite_lock = threading.Lock()

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        phone TEXT PRIMARY KEY,
        status TEXT NOT NULL DEFAULT 'pending',
        name TEXT NOT NULL DEFAULT '',
        memory TEXT NOT NULL DEFAULT '',
        gmail_address TEXT NOT NULL DEFAULT '',
        gmail_secret TEXT NOT NULL DEFAULT '',
        created_at DOUBLE PRECISION NOT NULL,
        last_seen DOUBLE PRECISION NOT NULL DEFAULT 0,
        last_notice DOUBLE PRECISION NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        id {serial},
        phone TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS messages_phone_id ON messages (phone, id)",
    """CREATE TABLE IF NOT EXISTS link_tokens (
        token TEXT PRIMARY KEY,
        phone TEXT NOT NULL,
        purpose TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS media (
        id TEXT PRIMARY KEY,
        data {blob} NOT NULL,
        content_type TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS reminders (
        id {serial},
        phone TEXT NOT NULL,
        due_at DOUBLE PRECISION NOT NULL,
        body TEXT NOT NULL,
        repeat TEXT NOT NULL DEFAULT '',
        tz TEXT NOT NULL DEFAULT '',
        created_at DOUBLE PRECISION NOT NULL,
        sent_at DOUBLE PRECISION NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX IF NOT EXISTS reminders_due ON reminders (sent_at, due_at)",
    """CREATE TABLE IF NOT EXISTS lists (
        phone TEXT NOT NULL,
        name TEXT NOT NULL,
        items TEXT NOT NULL DEFAULT '',
        updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (phone, name)
    )""",
    """CREATE TABLE IF NOT EXISTS calendars (
        phone TEXT PRIMARY KEY,
        secret TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS usage_counts (
        phone TEXT NOT NULL,
        kind TEXT NOT NULL,
        day TEXT NOT NULL,
        count INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (phone, kind, day)
    )""",
    """CREATE TABLE IF NOT EXISTS admins (
        phone TEXT PRIMARY KEY,
        added_by TEXT NOT NULL DEFAULT '',
        created_at DOUBLE PRECISION NOT NULL
    )""",
]


def _sql(query):
    return query.replace("?", "%s") if USE_POSTGRES else query


def _run(query, params=(), fetch=None):
    """Run one statement. fetch is None, 'one' or 'all'."""
    if USE_POSTGRES:
        for attempt in range(2):
            try:
                with psycopg.connect(DATABASE_URL, **_CONNECT) as conn:
                    cur = conn.execute(_sql(query), params)
                    if fetch == "one":
                        return cur.fetchone()
                    if fetch == "all":
                        return cur.fetchall()
                    return cur.rowcount
            except psycopg.OperationalError:
                # Neon may still be waking up: try once more, then give up.
                if attempt:
                    raise
    with _sqlite_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            cur = conn.execute(query, params)
            result = cur.fetchone() if fetch == "one" else cur.fetchall() if fetch == "all" else cur.rowcount
            conn.commit()
            return result
        finally:
            conn.close()


def init():
    serial = "BIGSERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    blob = "BYTEA" if USE_POSTGRES else "BLOB"
    for statement in SCHEMA:
        _run(statement.replace("{serial}", serial).replace("{blob}", blob))


# ---------- phone numbers ----------

def normalize_phone(text):
    """Turn '555-123-4567', '(555) 123 4567' or '+1 555 123 4567' into '+15551234567'."""
    text = (text or "").strip()
    digits = re.sub(r"\D", "", text)
    if text.startswith("+") and 8 <= len(digits) <= 15:
        return "+" + digits
    if len(digits) == 10:
        return "+1" + digits
    if len(digits) == 11 and digits.startswith("1"):
        return "+" + digits
    return None


# ---------- accounts ----------

USER_FIELDS = ("phone", "status", "name", "memory", "gmail_address", "gmail_secret",
               "created_at", "last_seen", "last_notice")


def get_user(phone):
    row = _run(f"SELECT {', '.join(USER_FIELDS)} FROM users WHERE phone = ?", (phone,), "one")
    return dict(zip(USER_FIELDS, row)) if row else None


def ensure_user(phone, status="pending"):
    """Make an account for this number if there isn't one yet, and return it."""
    _run("INSERT INTO users (phone, status, created_at) VALUES (?, ?, ?) ON CONFLICT (phone) DO NOTHING",
         (phone, status, time.time()))
    return get_user(phone)


def set_status(phone, status, name=None):
    ensure_user(phone, status)
    if name is None:
        _run("UPDATE users SET status = ? WHERE phone = ?", (status, phone))
    else:
        _run("UPDATE users SET status = ?, name = ? WHERE phone = ?", (status, name, phone))


def list_users(status="active"):
    rows = _run("SELECT phone, name FROM users WHERE status = ? ORDER BY created_at", (status,), "all")
    return [(p, n) for p, n in rows]


def touch(phone):
    _run("UPDATE users SET last_seen = ? WHERE phone = ?", (time.time(), phone))


def set_last_notice(phone):
    _run("UPDATE users SET last_notice = ? WHERE phone = ?", (time.time(), phone))


def set_memory(phone, memory):
    _run("UPDATE users SET memory = ? WHERE phone = ?", (memory, phone))


def set_gmail(phone, address, secret):
    _run("UPDATE users SET gmail_address = ?, gmail_secret = ? WHERE phone = ?", (address, secret, phone))


def delete_user_data(phone):
    """Everything saved for this number: history, memory, email connection."""
    _run("DELETE FROM messages WHERE phone = ? OR phone LIKE ?", (phone, f"call:{phone}:%"))
    _run("DELETE FROM link_tokens WHERE phone = ?", (phone,))
    _run("UPDATE users SET memory = '', gmail_address = '', gmail_secret = '' WHERE phone = ?", (phone,))
    _run("DELETE FROM reminders WHERE phone = ?", (phone,))
    _run("DELETE FROM lists WHERE phone = ?", (phone,))
    _run("DELETE FROM calendars WHERE phone = ?", (phone,))


# ---------- admins added by text (on top of the ADMIN_NUMBERS setting) ----------

def add_admin(phone, added_by=""):
    _run("INSERT INTO admins (phone, added_by, created_at) VALUES (?, ?, ?) ON CONFLICT (phone) DO NOTHING",
         (phone, added_by, time.time()))


def remove_admin(phone):
    return _run("DELETE FROM admins WHERE phone = ?", (phone,))


def is_admin(phone):
    return bool(_run("SELECT 1 FROM admins WHERE phone = ?", (phone,), "one"))


def list_admins():
    rows = _run("SELECT a.phone, COALESCE(u.name, '') FROM admins a LEFT JOIN users u ON u.phone = a.phone "
                "ORDER BY a.created_at", (), "all")
    return [(p, n) for p, n in rows]


# ---------- chat history ----------

def load_history(conversation, turns):
    rows = _run("SELECT role, content FROM messages WHERE phone = ? ORDER BY id DESC LIMIT ?",
                (conversation, turns * 2), "all")
    history = [{"role": r, "content": c} for r, c in reversed(rows)]
    # The API requires the conversation to start with a user message.
    while history and history[0]["role"] != "user":
        history.pop(0)
    return history


def save_message(conversation, role, content):
    _run("INSERT INTO messages (phone, role, content, created_at) VALUES (?, ?, ?, ?)",
         (conversation, role, content, time.time()))


def clear_history(conversation):
    _run("DELETE FROM messages WHERE phone = ?", (conversation,))


def messages_since(phone, since):
    row = _run("SELECT COUNT(*) FROM messages WHERE phone = ? AND role = 'user' AND created_at > ?",
               (phone, since), "one")
    return row[0] if row else 0


def prune_history(conversation, keep):
    """Keep the database small: drop all but the newest `keep` messages of a conversation."""
    _run("DELETE FROM messages WHERE phone = ? AND id NOT IN "
         "(SELECT id FROM messages WHERE phone = ? ORDER BY id DESC LIMIT ?)",
         (conversation, conversation, keep))


# ---------- one-time links ----------

def new_link_token(phone, purpose, minutes=15):
    token = secrets.token_urlsafe(24)
    _run("DELETE FROM link_tokens WHERE phone = ? AND purpose = ?", (phone, purpose))
    _run("INSERT INTO link_tokens (token, phone, purpose, expires_at) VALUES (?, ?, ?, ?)",
         (token, phone, purpose, time.time() + minutes * 60))
    return token


def peek_link_token(token, purpose):
    """Return the phone number a link belongs to, if it's still valid. Doesn't use it up."""
    row = _run("SELECT phone, expires_at FROM link_tokens WHERE token = ? AND purpose = ?",
               (token, purpose), "one")
    if not row or row[1] < time.time():
        return None
    return row[0]


def use_link_token(token, purpose):
    phone = peek_link_token(token, purpose)
    if phone:
        _run("DELETE FROM link_tokens WHERE token = ?", (token,))
    return phone


# ---------- pictures Claude drew (kept briefly so Twilio can fetch them) ----------

def save_media(data, content_type="image/png", hours=24):
    _run("DELETE FROM media WHERE expires_at < ?", (time.time(),))
    media_id = secrets.token_urlsafe(16)
    _run("INSERT INTO media (id, data, content_type, expires_at) VALUES (?, ?, ?, ?)",
         (media_id, data, content_type, time.time() + hours * 3600))
    return media_id


def get_media(media_id):
    """Return (bytes, content_type) if the picture exists and hasn't expired, else None."""
    row = _run("SELECT data, content_type, expires_at FROM media WHERE id = ?", (media_id,), "one")
    if not row or row[2] < time.time():
        return None
    return bytes(row[0]), row[1]


# ---------- reminders ----------

MAX_REMINDERS = 25


def add_reminder(phone, due_at, body, repeat="", tz=""):
    row = _run("SELECT COUNT(*) FROM reminders WHERE phone = ? AND sent_at = 0", (phone,), "one")
    if row and row[0] >= MAX_REMINDERS:
        return None
    row = _run("INSERT INTO reminders (phone, due_at, body, repeat, tz, created_at) "
               "VALUES (?, ?, ?, ?, ?, ?) RETURNING id",
               (phone, due_at, body, repeat, tz, time.time()), "one")
    return row[0] if row else None


def list_reminders(phone):
    rows = _run("SELECT id, due_at, body, repeat, tz FROM reminders WHERE phone = ? AND sent_at = 0 "
                "ORDER BY due_at", (phone,), "all")
    return [dict(zip(("id", "due_at", "body", "repeat", "tz"), r)) for r in rows]


def cancel_reminder(phone, reminder_id):
    return _run("DELETE FROM reminders WHERE phone = ? AND id = ? AND sent_at = 0", (phone, reminder_id))


def due_reminders(now):
    rows = _run("SELECT id, phone, due_at, body, repeat, tz FROM reminders WHERE sent_at = 0 AND due_at <= ? "
                "ORDER BY due_at LIMIT 50", (now,), "all")
    return [dict(zip(("id", "phone", "due_at", "body", "repeat", "tz"), r)) for r in rows]


def claim_reminder(reminder_id, now):
    """Mark a reminder sent. Returns True only for the one caller that got it first."""
    return _run("UPDATE reminders SET sent_at = ? WHERE id = ? AND sent_at = 0", (now, reminder_id)) == 1


def advance_reminder(reminder_id, old_due, new_due):
    """Move a repeating reminder to its next time. True only for the caller that moved it."""
    return _run("UPDATE reminders SET due_at = ? WHERE id = ? AND due_at = ? AND sent_at = 0",
                (new_due, reminder_id, old_due)) == 1


def clean_reminders(before):
    _run("DELETE FROM reminders WHERE sent_at > 0 AND sent_at < ?", (before,))


# ---------- lists ----------

MAX_LISTS = 20


def get_list(phone, name):
    row = _run("SELECT items FROM lists WHERE phone = ? AND name = ?", (phone, name), "one")
    return [i for i in row[0].split("\n") if i] if row else None


def list_names(phone):
    rows = _run("SELECT name, items FROM lists WHERE phone = ? ORDER BY updated_at DESC", (phone,), "all")
    return [(r[0], len([i for i in r[1].split("\n") if i])) for r in rows]


def save_list(phone, name, items):
    if get_list(phone, name) is None and len(list_names(phone)) >= MAX_LISTS:
        return False
    _run("INSERT INTO lists (phone, name, items, updated_at) VALUES (?, ?, ?, ?) "
         "ON CONFLICT (phone, name) DO UPDATE SET items = excluded.items, updated_at = excluded.updated_at",
         (phone, name, "\n".join(items), time.time()))
    return True


def delete_list(phone, name):
    return _run("DELETE FROM lists WHERE phone = ? AND name = ?", (phone, name))


# ---------- calendar links (the secret iCal address, encrypted) ----------

def set_calendar(phone, secret):
    if secret:
        _run("INSERT INTO calendars (phone, secret, created_at) VALUES (?, ?, ?) "
             "ON CONFLICT (phone) DO UPDATE SET secret = excluded.secret", (phone, secret, time.time()))
    else:
        _run("DELETE FROM calendars WHERE phone = ?", (phone,))


def get_calendar(phone):
    row = _run("SELECT secret FROM calendars WHERE phone = ?", (phone,), "one")
    return row[0] if row else ""


# ---------- daily counts (for features that cost money, like real images) ----------

def bump_usage(phone, kind, day, limit):
    """Count one use today. Returns False (and counts nothing) once today's limit is reached."""
    row = _run("SELECT count FROM usage_counts WHERE phone = ? AND kind = ? AND day = ?", (phone, kind, day), "one")
    if row and limit and row[0] >= limit:
        return False
    _run("INSERT INTO usage_counts (phone, kind, day, count) VALUES (?, ?, ?, 1) "
         "ON CONFLICT (phone, kind, day) DO UPDATE SET count = usage_counts.count + 1", (phone, kind, day))
    return True
