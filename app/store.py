"""Persistence for comparison runs and user votes.

SQLite keeps the PoC self-contained. On App Platform the container filesystem is
ephemeral, so production should point this at DigitalOcean Managed PostgreSQL;
the schema is deliberately plain SQL to make that swap trivial.

The votes table is the seed of the learning loop: (prompt, candidates, chosen model)
is exactly a preference pair source for router personalization. Votes record whether
they were cast blind (model names, costs and judge verdict hidden), because only
blind votes are free of brand and judge anchoring.
"""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    prompt TEXT NOT NULL,
    models TEXT NOT NULL,       -- JSON list of requested model ids
    results TEXT NOT NULL,      -- JSON list of ModelResult dicts
    judge TEXT,                 -- JSON verdict (nullable)
    agreement TEXT,             -- JSON agreement result (nullable)
    synthesis TEXT              -- JSON combined answer (nullable, arrives after the verdict)
);
CREATE TABLE IF NOT EXISTS votes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE REFERENCES runs(id),   -- one vote per run
    chosen_model TEXT NOT NULL,
    blind INTEGER NOT NULL DEFAULT 1,                  -- 1 = names, costs and verdict were hidden
    created_at REAL NOT NULL
);
"""


class Store:
    """Thin wrapper over SQLite."""

    def __init__(self, path: str):
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = {row[1] for row in c.execute("PRAGMA table_info(runs)")}
            if "synthesis" not in cols:  # databases created before the column existed
                c.execute("ALTER TABLE runs ADD COLUMN synthesis TEXT")
            vote_cols = {row[1] for row in c.execute("PRAGMA table_info(votes)")}
            if "blind" not in vote_cols:  # older votes were cast with names visible
                c.execute("ALTER TABLE votes ADD COLUMN blind INTEGER NOT NULL DEFAULT 0")
            try:  # one vote per run, also for databases created before the UNIQUE constraint
                c.execute("CREATE UNIQUE INDEX IF NOT EXISTS votes_one_per_run ON votes(run_id)")
            except sqlite3.IntegrityError:
                pass  # old duplicate votes exist; new duplicates are still rejected for new databases

    @contextmanager
    def _conn(self):
        """Short-lived connection per operation (safe across async tasks)."""
        conn = sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def save_run(self, prompt: str, models: list[str], results: list[dict],
                 judge: dict | None, agreement: dict | None) -> str:
        """Store one comparison and return its id."""
        run_id = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs (id, created_at, prompt, models, results, judge, agreement) VALUES (?,?,?,?,?,?,?)",
                (run_id, time.time(), prompt, json.dumps(models), json.dumps(results),
                 json.dumps(judge) if judge else None, json.dumps(agreement) if agreement else None),
            )
        return run_id

    def get_run(self, run_id: str) -> dict | None:
        """One saved run: prompt, models, results, judge verdict and agreement."""
        with self._conn() as c:
            row = c.execute("SELECT prompt, models, results, judge, agreement FROM runs WHERE id=?",
                            (run_id,)).fetchone()
        if not row:
            return None
        prompt, models, results, judge, agreement = row
        return {"prompt": prompt, "models": json.loads(models), "results": json.loads(results),
                "judge": json.loads(judge) if judge else None, "agreement": json.loads(agreement) if agreement else None}

    def save_synthesis(self, run_id: str, synthesis: dict) -> None:
        """Attach the combined answer to a run once it is ready."""
        with self._conn() as c:
            c.execute("UPDATE runs SET synthesis=? WHERE id=?", (json.dumps(synthesis), run_id))

    def add_vote(self, run_id: str, chosen_model: str, blind: bool = True) -> str:
        """Record the preferred answer. Returns "ok", "unknown" (bad run or model) or "duplicate"."""
        with self._conn() as c:
            row = c.execute("SELECT models FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row or chosen_model not in json.loads(row[0]):
                return "unknown"
            try:
                c.execute("INSERT INTO votes (run_id, chosen_model, blind, created_at) VALUES (?,?,?,?)",
                          (run_id, chosen_model, int(blind), time.time()))
            except sqlite3.IntegrityError:
                return "duplicate"
        return "ok"

    def leaderboard(self, blind_only: bool = False) -> list[dict]:
        """Win rate per model: votes won / voted comparisons it appeared in."""
        sql = "SELECT r.models, v.chosen_model FROM votes v JOIN runs r ON r.id = v.run_id"
        with self._conn() as c:
            runs = c.execute(sql + (" WHERE v.blind = 1" if blind_only else "")).fetchall()
        appeared: dict[str, int] = {}
        won: dict[str, int] = {}
        for models_json, chosen in runs:
            for m in json.loads(models_json):
                appeared[m] = appeared.get(m, 0) + 1
            won[chosen] = won.get(chosen, 0) + 1
        board = [{"model": m, "votes": won.get(m, 0), "appeared": n,
                  "win_rate": round(won.get(m, 0) / n, 3)} for m, n in appeared.items()]
        return sorted(board, key=lambda r: (-r["win_rate"], -r["votes"]))

    def export_preferences(self, blind_only: bool = True) -> list[dict]:
        """Preference pairs (prompt, chosen, rejected) for router personalization / DPO.

        Defaults to blind votes only. Skips pairs where both answers came from the same
        underlying model (e.g. the router routed to the chosen model): those carry no signal.
        """
        sql = "SELECT r.prompt, r.results, v.chosen_model, v.blind FROM votes v JOIN runs r ON r.id = v.run_id"
        with self._conn() as c:
            rows = c.execute(sql + (" WHERE v.blind = 1" if blind_only else "")).fetchall()
        pairs = []
        for prompt, results_json, chosen, blind in rows:
            by_model = {r["model"]: r for r in json.loads(results_json) if r.get("ok")}
            if chosen not in by_model:
                continue
            win = by_model[chosen]
            for model, res in by_model.items():
                if model == chosen or (res.get("served_by") or model) == (win.get("served_by") or chosen):
                    continue
                pairs.append({"prompt": prompt, "chosen_model": chosen, "chosen": win["text"],
                              "rejected_model": model, "rejected": res["text"], "blind": bool(blind)})
        return pairs
