"""Read the console history menu without scanning each stored telemetry payload."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import threading
import time


def session_index(database, active=None):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    # Samples have monotonically increasing sequence and host timestamps in a
    # session. The existing (session, seq) index covers all counts and both ends.
    query = """
        SELECT s.id, s.created, s.metadata, s.recording, s.ended,
               (SELECT count(*) FROM samples WHERE session=s.id),
               (SELECT stamp FROM samples WHERE session=s.id ORDER BY seq LIMIT 1),
               (SELECT stamp FROM samples WHERE session=s.id ORDER BY seq DESC LIMIT 1)
        FROM (SELECT * FROM sessions ORDER BY created DESC LIMIT 100) s
        ORDER BY s.created DESC
    """
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as database:
        rows = database.execute(query).fetchall()
    sessions = [{"id": identifier, "created": created, "metadata": json.loads(metadata), "images": bool(recording),
                 "ended": ended, "samples": count, "first": first, "last": last}
                for identifier, created, metadata, recording, ended, count, first, last in rows]
    if active is None:
        current = next((row for row in sessions if row["ended"] is None), None)
        if current:
            active = {"id": current["id"], "recording": current["images"], "metadata": current["metadata"], "error": None}
    return {"active": active, "sessions": sessions}


class HistoryIndex:
    def __init__(self, database):
        self.database = database
        self.lock = threading.Lock()
        self.cached = None
        self.refresh_at = 0

    def read(self):
        with self.lock:
            if time.monotonic() >= self.refresh_at:
                self.cached = session_index(self.database)
                self.refresh_at = time.monotonic() + 2
            return self.cached
