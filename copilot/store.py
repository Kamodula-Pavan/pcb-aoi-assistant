"""SQLite defect log. Inspections come from real detector runs; the line,
shift and time stamps in the seeded demo log are simulated and flagged."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SEVERITY = {"open": "critical", "short": "critical", "spur": "major", "spurious_copper": "major",
            "mousebite": "minor", "pin_hole": "minor"}

DDL = """
CREATE TABLE IF NOT EXISTS inspections (
  id INTEGER PRIMARY KEY, image TEXT, line TEXT, shift TEXT, inspected_at TEXT,
  simulated INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS defects (
  id INTEGER PRIMARY KEY, inspection_id INTEGER REFERENCES inspections(id),
  defect_type TEXT, score REAL, x1 INT, y1 INT, x2 INT, y2 INT, severity TEXT,
  report_json TEXT);
CREATE INDEX IF NOT EXISTS ix_def_type ON defects(defect_type);
"""

GROUPS = {"defect_type": "d.defect_type", "line": "i.line", "shift": "i.shift",
          "day": "substr(i.inspected_at, 1, 10)"}


class Store:
    def __init__(self, path: str | Path = "data/defect_log.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(DDL)

    def add_inspection(self, image, line, shift, inspected_at, defects, simulated=False) -> int:
        cur = self.db.execute("INSERT INTO inspections(image,line,shift,inspected_at,simulated) VALUES (?,?,?,?,?)",
                              (image, line, shift, inspected_at, int(simulated)))
        iid = cur.lastrowid
        for d in defects:
            x1, y1, x2, y2 = d["box"]
            self.db.execute("INSERT INTO defects(inspection_id,defect_type,score,x1,y1,x2,y2,severity,report_json) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (iid, d["label"], d["score"], x1, y1, x2, y2, SEVERITY.get(d["label"], "minor"),
                             d.get("report_json")))
        self.db.commit()
        return iid

    def stats(self, defect_type: str = "any", line: str = "any", group_by: str = "none") -> list[dict]:
        """Counts of defects and inspected boards, optionally filtered and grouped.
        Only whitelisted columns reach the SQL, so model output cannot inject SQL."""
        where, args = [], []
        if defect_type not in ("any", "", None):
            where.append("d.defect_type = ?")
            args.append(defect_type)
        if line not in ("any", "", None):
            where.append("i.line = ?")
            args.append(line)
        w = ("WHERE " + " AND ".join(where)) if where else ""
        if group_by in GROUPS:
            g = GROUPS[group_by]
            sql = (f"SELECT {g} AS grp, COUNT(d.id) AS defects, COUNT(DISTINCT i.id) AS boards "
                   f"FROM defects d JOIN inspections i ON i.id = d.inspection_id {w} GROUP BY grp ORDER BY defects DESC")
            return [{"group": r[0], "defects": r[1], "boards_with_defect": r[2]} for r in self.db.execute(sql, args)]
        sql = (f"SELECT COUNT(d.id), COUNT(DISTINCT i.id) FROM defects d "
               f"JOIN inspections i ON i.id = d.inspection_id {w}")
        n, b = self.db.execute(sql, args).fetchone()
        total = self.db.execute("SELECT COUNT(*) FROM inspections" +
                                (" WHERE line = ?" if line not in ("any", "", None) else ""),
                                [line] if line not in ("any", "", None) else []).fetchone()[0]
        return [{"group": "all", "defects": n, "boards_with_defect": b, "boards_inspected": total}]

    def date_range(self) -> tuple[str, str]:
        return self.db.execute("SELECT MIN(inspected_at), MAX(inspected_at) FROM inspections").fetchone()

    def recent(self, limit=20) -> list[dict]:
        q = ("SELECT i.id, i.image, i.line, i.shift, i.inspected_at, COUNT(d.id) FROM inspections i "
             "LEFT JOIN defects d ON d.inspection_id = i.id GROUP BY i.id ORDER BY i.id DESC LIMIT ?")
        return [dict(zip(("id", "image", "line", "shift", "inspected_at", "defects"), r))
                for r in self.db.execute(q, (limit,))]
