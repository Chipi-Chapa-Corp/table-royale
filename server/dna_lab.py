#!/usr/bin/env python3
import concurrent.futures
import gzip
import json
import mimetypes
import os
import re
import secrets
import sqlite3
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HOST = os.environ.get("DNA_HOST", "127.0.0.1")
PORT = int(os.environ.get("DNA_PORT", "4850"))
DB_PATH = os.environ.get("DNA_DB_PATH", os.path.join(ROOT, "data", "dna_lab.db"))
POLICY_PATH = os.environ.get("DNA_POLICY_PATH", os.path.join(ROOT, "assets", "policies", "dna_4fighters.json"))
RUNNER_BIN = os.environ.get("DNA_RUNNER_BIN", os.path.join(ROOT, "target", "release", "arena_runner"))
DIST_DIR = os.path.join(ROOT, "dist")
WEB_DNA_DIR = os.path.join(ROOT, "web_dna")

DNA_FIGHTERS = [
    {"id": "gothic_cabinet", "name": "Gothic Cabinet", "tag": "21.4 kg · Tall Tank"},
    {"id": "wheelchair", "name": "Wheelchair", "tag": "10.6 kg · Wheeled Wildcard"},
    {"id": "step_ladder", "name": "Step Ladder", "tag": "8.3 kg · Light Acrobat"},
    {"id": "electric_stove", "name": "Electric Stove", "tag": "25.5 kg · Iron Brick"},
]
FIGHTER_MAP = {f["id"]: f for f in DNA_FIGHTERS}
FIGHTER_IDS = [f["id"] for f in DNA_FIGHTERS]
FIGHTER_SET = set(FIGHTER_IDS)
DNA_DIM = 8

DB_LOCK = threading.Lock()
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)


def clamp_dna(vals) -> list[float]:
    out = [0.0] * DNA_DIM
    if isinstance(vals, (list, tuple)):
        for i in range(min(DNA_DIM, len(vals))):
            try:
                v = float(vals[i])
                if v == v:  # not NaN
                    out[i] = round(max(-1.0, min(1.0, v)), 3)
            except (TypeError, ValueError):
                pass
    return out


def encode_dna_code(fighter_id: str, dna: list[float]) -> str:
    idx = FIGHTER_IDS.index(fighter_id) if fighter_id in FIGHTER_IDS else 0
    raw = bytes([idx] + [int(round((max(-1.0, min(1.0, v)) + 1.0) * 127.5)) for v in dna])
    hx = raw.hex().upper()
    return f"DNA-{hx[0:2]}-{hx[2:6]}-{hx[6:10]}-{hx[10:14]}-{hx[14:18]}"


def connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    with DB_LOCK, connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS specimens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                fighter_id TEXT NOT NULL,
                dna_json TEXT NOT NULL,
                dna_code TEXT NOT NULL,
                parent_a TEXT,
                parent_b TEXT,
                generation INTEGER NOT NULL DEFAULT 1,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                elo REAL NOT NULL DEFAULT 1500.0,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dna_fights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fighter0 TEXT NOT NULL,
                fighter1 TEXT NOT NULL,
                dna0_json TEXT NOT NULL,
                dna1_json TEXT NOT NULL,
                dna0_code TEXT NOT NULL,
                dna1_code TEXT NOT NULL,
                label0 TEXT NOT NULL,
                label1 TEXT NOT NULL,
                seed INTEGER NOT NULL,
                winner INTEGER,
                reason TEXT NOT NULL,
                duration REAL NOT NULL,
                dmg0 REAL NOT NULL,
                dmg1 REAL NOT NULL,
                brk0 INTEGER NOT NULL,
                brk1 INTEGER NOT NULL,
                replay_gz BLOB NOT NULL,
                created_at INTEGER NOT NULL
            );
            """
        )
        cnt = conn.execute("SELECT COUNT(*) FROM specimens").fetchone()[0]
        if cnt == 0:
            now = int(time.time())
            starters = [
                ("Subject Alpha", "gothic_cabinet", [0.85, -0.40, 0.25, 0.70, -0.60, 0.15, -0.80, 0.45]),
                ("Spinning Menace", "wheelchair", [-0.75, 0.90, -0.35, 0.65, 0.80, -0.50, 0.30, -0.90]),
                ("Apex Hopper", "step_ladder", [0.35, 0.80, 0.95, -0.70, 0.40, 0.85, -0.25, 0.60]),
                ("Iron Block", "electric_stove", [-0.90, -0.65, 0.50, 0.90, -0.85, -0.30, 0.75, -0.20]),
            ]
            for name, fid, dna in starters:
                c_dna = clamp_dna(dna)
                conn.execute(
                    """
                    INSERT INTO specimens (name, fighter_id, dna_json, dna_code, generation, created_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (name, fid, json.dumps(c_dna), encode_dna_code(fid, c_dna), now),
                )


def run_dna_fight(
    f0: str,
    dna0: list[float],
    f1: str,
    dna1: list[float],
    seed: int,
    variance: float = 0.05,
    reroll: bool = True,
) -> tuple[dict, bytes]:
    if not os.path.isfile(POLICY_PATH):
        raise RuntimeError(f"DNA policy not ready yet: {POLICY_PATH}")
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="tr_dna_", suffix=".bin")
    os.close(tmp_fd)
    try:
        cmd = [
            RUNNER_BIN,
            f0,
            f1,
            str(seed),
            tmp_path,
            "--policy",
            POLICY_PATH,
            "--dna0",
            ",".join(f"{v:.4f}" for v in dna0),
            "--dna1",
            ",".join(f"{v:.4f}" for v in dna1),
            "--variance",
            f"{variance:.3f}",
        ]
        if not reroll:
            cmd.append("--no-reroll")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        summary = json.loads(proc.stdout.strip().splitlines()[-1])
        with open(tmp_path, "rb") as rf:
            replay_gz = gzip.compress(rf.read(), compresslevel=5)
        return summary, replay_gz
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def store_fight(
    f0: str,
    dna0: list[float],
    label0: str,
    f1: str,
    dna1: list[float],
    label1: str,
    summary: dict,
    replay_gz: bytes,
    spec0_id: int | None = None,
    spec1_id: int | None = None,
) -> dict:
    used_seed = int(summary.get("seed") or 0) & ((1 << 63) - 1)
    winner = summary.get("winner")
    reason = str(summary.get("reason") or "FINISH")
    duration = round(float(summary.get("duration") or 0.0), 1)
    dmg0 = round(float(summary.get("dmg0") or 0.0), 1)
    dmg1 = round(float(summary.get("dmg1") or 0.0), 1)
    brk0 = int(summary.get("brk0") or 0)
    brk1 = int(summary.get("brk1") or 0)
    code0 = encode_dna_code(f0, dna0)
    code1 = encode_dna_code(f1, dna1)
    now = int(time.time())

    with DB_LOCK, connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                """
                INSERT INTO dna_fights (
                    fighter0, fighter1, dna0_json, dna1_json, dna0_code, dna1_code,
                    label0, label1, seed, winner, reason, duration, dmg0, dmg1, brk0, brk1,
                    replay_gz, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f0, f1, json.dumps(dna0), json.dumps(dna1), code0, code1,
                    label0, label1, used_seed, winner, reason, duration, dmg0, dmg1, brk0, brk1,
                    replay_gz, now,
                ),
            )
            fid = int(cur.lastrowid)

            if winner in (0, 1):
                for slot, sid in ((0, spec0_id), (1, spec1_id)):
                    if sid is None:
                        continue
                    won = int(winner) == slot
                    delta = 16.0 if won else -16.0
                    conn.execute(
                        "UPDATE specimens SET wins = wins + ?, losses = losses + ?, elo = MAX(100.0, elo + ?) WHERE id = ?",
                        (1 if won else 0, 0 if won else 1, delta, sid),
                    )

            # Keep last 80 replays locally so disk stays small
            conn.execute(
                "DELETE FROM dna_fights WHERE id NOT IN (SELECT id FROM dna_fights ORDER BY id DESC LIMIT 80)"
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return {
        "id": fid,
        "fighter0": FIGHTER_MAP[f0],
        "fighter1": FIGHTER_MAP[f1],
        "dna0": dna0,
        "dna1": dna1,
        "dna0_code": code0,
        "dna1_code": code1,
        "label0": label0,
        "label1": label1,
        "seed": used_seed,
        "winner": winner,
        "reason": reason,
        "duration": duration,
        "dmg0": dmg0,
        "dmg1": dmg1,
        "brk0": brk0,
        "brk1": brk1,
    }


class DnaLabHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def send_bytes(self, code: int, data: bytes, ctype: str, extra: list[tuple[str, str]] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if extra:
            for k, v in extra:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict | None:
        try:
            ln = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            ln = 0
        if ln <= 0 or ln > 65536:
            self.send_json(400, {"error": "Invalid JSON body"})
            return None
        try:
            data = json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception:
            self.send_json(400, {"error": "Malformed JSON"})
            return None
        return data if isinstance(data, dict) else None

    def serve_file(self, path: str, cache: str = "no-cache") -> None:
        if not os.path.isfile(path):
            self.send_json(404, {"error": "File not found"})
            return
        if path.endswith(".wasm"):
            ctype = "application/wasm"
        elif path.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif path.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif path.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif path.endswith(".glb"):
            ctype = "model/gltf-binary"
        elif path.endswith(".webp"):
            ctype = "image/webp"
        else:
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            data = f.read()
        self.send_bytes(200, data, ctype, extra=[("Cache-Control", cache)])

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/dna/state":
            with DB_LOCK, connect() as conn:
                specs = [
                    {
                        "id": int(r["id"]),
                        "name": r["name"],
                        "fighter_id": r["fighter_id"],
                        "fighter": FIGHTER_MAP.get(r["fighter_id"], {"id": r["fighter_id"], "name": r["fighter_id"]}),
                        "dna": json.loads(r["dna_json"]),
                        "dna_code": r["dna_code"],
                        "parent_a": r["parent_a"],
                        "parent_b": r["parent_b"],
                        "generation": int(r["generation"]),
                        "wins": int(r["wins"]),
                        "losses": int(r["losses"]),
                        "elo": round(float(r["elo"]), 1),
                    }
                    for r in conn.execute("SELECT * FROM specimens ORDER BY elo DESC, id DESC").fetchall()
                ]
                recent = [
                    {
                        "id": int(r["id"]),
                        "fighter0": FIGHTER_MAP.get(r["fighter0"], {"id": r["fighter0"], "name": r["fighter0"]}),
                        "fighter1": FIGHTER_MAP.get(r["fighter1"], {"id": r["fighter1"], "name": r["fighter1"]}),
                        "dna0_code": r["dna0_code"],
                        "dna1_code": r["dna1_code"],
                        "label0": r["label0"],
                        "label1": r["label1"],
                        "winner": r["winner"],
                        "reason": r["reason"],
                        "duration": round(float(r["duration"]), 1),
                        "dmg0": round(float(r["dmg0"]), 1),
                        "dmg1": round(float(r["dmg1"]), 1),
                        "brk0": int(r["brk0"]),
                        "brk1": int(r["brk1"]),
                    }
                    for r in conn.execute(
                        "SELECT id, fighter0, fighter1, dna0_code, dna1_code, label0, label1, winner, reason, duration, dmg0, dmg1, brk0, brk1 FROM dna_fights ORDER BY id DESC LIMIT 18"
                    ).fetchall()
                ]
            self.send_json(
                200,
                {
                    "fighters": DNA_FIGHTERS,
                    "specimens": specs,
                    "recent": recent,
                    "policy_ready": os.path.isfile(POLICY_PATH),
                },
            )
            return

        m_rep = re.fullmatch(r"/api/dna/fights/(\d+)/replay", path)
        if m_rep:
            fid = int(m_rep.group(1))
            with DB_LOCK, connect() as conn:
                row = conn.execute("SELECT replay_gz FROM dna_fights WHERE id = ?", (fid,)).fetchone()
            if not row:
                self.send_json(404, {"error": "Replay not found"})
                return
            self.send_bytes(
                200,
                bytes(row["replay_gz"]),
                "application/octet-stream",
                extra=[("Content-Encoding", "gzip"), ("Cache-Control", "private, max-age=3600")],
            )
            return

        m_asset = re.fullmatch(r"/api/assets/(portrait|fighter|banner)/([a-z0-9_]+)\.(webp|glb|jpg)", path)
        if m_asset:
            kind, fid, ext = m_asset.group(1), m_asset.group(2), m_asset.group(3)
            if fid not in FIGHTER_SET:
                self.send_json(404, {"error": "Unknown fighter"})
                return
            if kind == "portrait" and ext == "webp":
                self.serve_file(os.path.join(ROOT, "web", "portraits", f"{fid}.webp"), "public, max-age=3600")
            elif kind == "fighter" and ext == "glb":
                self.serve_file(os.path.join(ROOT, "assets", "fighters", fid, "model.glb"), "public, max-age=3600")
            elif kind == "banner" and ext == "jpg":
                self.serve_file(os.path.join(ROOT, "assets", "arena", "banners", f"{fid}.jpg"), "public, max-age=3600")
            else:
                self.send_json(404, {"error": "Not found"})
            return

        if path in ("/", "/index.html"):
            self.serve_file(os.path.join(WEB_DNA_DIR, "index.html"))
            return
        if path in ("/dna.css", "/dna.js"):
            self.serve_file(os.path.join(WEB_DNA_DIR, path.lstrip("/")))
            return
        if path in ("/icons.js", "/viewer.js", "/viewer_bg.wasm"):
            self.serve_file(os.path.join(DIST_DIR, path.lstrip("/")), "public, max-age=300")
            return
        if path.startswith("/sfx/"):
            fname = os.path.basename(path)
            self.serve_file(os.path.join(DIST_DIR, "sfx", fname), "public, max-age=3600")
            return

        self.send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        body = self.read_json()
        if body is None:
            return

        if path == "/api/dna/specimens":
            name = str(body.get("name", "")).strip()[:24] or f"Mutant-{secrets.token_hex(2).upper()}"
            fid = str(body.get("fighter_id", "")).strip()
            if fid not in FIGHTER_SET:
                self.send_json(400, {"error": "Choose one of the 4 lab fighters."})
                return
            dna = clamp_dna(body.get("dna"))
            code = encode_dna_code(fid, dna)
            pa = str(body.get("parent_a") or "").strip()[:32] or None
            pb = str(body.get("parent_b") or "").strip()[:32] or None
            gen = max(1, int(body.get("generation") or 1))
            now = int(time.time())
            with DB_LOCK, connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO specimens (name, fighter_id, dna_json, dna_code, parent_a, parent_b, generation, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (name, fid, json.dumps(dna), code, pa, pb, gen, now),
                )
                sid = int(cur.lastrowid)
            self.send_json(
                201,
                {
                    "specimen": {
                        "id": sid,
                        "name": name,
                        "fighter_id": fid,
                        "fighter": FIGHTER_MAP[fid],
                        "dna": dna,
                        "dna_code": code,
                        "parent_a": pa,
                        "parent_b": pb,
                        "generation": gen,
                        "wins": 0,
                        "losses": 0,
                        "elo": 1500.0,
                    }
                },
            )
            return

        if path == "/api/dna/fight":
            f0 = str(body.get("fighter0", "")).strip()
            f1 = str(body.get("fighter1", "")).strip()
            if f0 not in FIGHTER_SET or f1 not in FIGHTER_SET:
                self.send_json(400, {"error": "Invalid fighter selection."})
                return
            dna0 = clamp_dna(body.get("dna0"))
            dna1 = clamp_dna(body.get("dna1"))
            label0 = str(body.get("label0") or FIGHTER_MAP[f0]["name"])[:28]
            label1 = str(body.get("label1") or FIGHTER_MAP[f1]["name"])[:28]
            spec0_id = int(body["specimen0_id"]) if body.get("specimen0_id") else None
            spec1_id = int(body["specimen1_id"]) if body.get("specimen1_id") else None
            has_explicit_seed = bool(body.get("seed"))
            seed = int(body["seed"]) & ((1 << 63) - 1) if has_explicit_seed else secrets.randbits(62)
            try:
                summary, rep_gz = run_dna_fight(
                    f0,
                    dna0,
                    f1,
                    dna1,
                    seed,
                    variance=0.0 if has_explicit_seed else 0.04,
                    reroll=not has_explicit_seed,
                )
                fight = store_fight(f0, dna0, label0, f1, dna1, label1, summary, rep_gz, spec0_id, spec1_id)
                self.send_json(200, {"fight": fight})
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
            return

        if path == "/api/dna/benchmark":
            f0 = str(body.get("fighter0", "")).strip()
            f1 = str(body.get("fighter1", "")).strip()
            if f0 not in FIGHTER_SET or f1 not in FIGHTER_SET:
                self.send_json(400, {"error": "Invalid fighter selection."})
                return
            dna0 = clamp_dna(body.get("dna0"))
            opp_mode = str(body.get("opp_dna_mode", "fixed"))
            fixed_dna1 = clamp_dna(body.get("dna1"))
            label0 = str(body.get("label0") or FIGHTER_MAP[f0]["name"])[:28]
            label1 = str(body.get("label1") or FIGHTER_MAP[f1]["name"])[:28]
            count = max(2, min(12, int(body.get("count") or 8)))

            jobs = []
            for i in range(count):
                if opp_mode == "random":
                    d1 = [round((secrets.randbelow(2001) - 1000) / 1000.0, 3) for _ in range(DNA_DIM)]
                else:
                    d1 = fixed_dna1
                seed = secrets.randbits(62)
                jobs.append((d1, seed))

            try:
                futs = [POOL.submit(run_dna_fight, f0, dna0, f1, d1, sd, 0.05, False) for d1, sd in jobs]
                results = []
                wins = losses = draws = ko_w = ro_w = 0
                dur_sum = dmg_sum = brk_sum = 0.0
                for (d1, _), fut in zip(jobs, futs):
                    summary, rep_gz = fut.result(timeout=35)
                    fight = store_fight(f0, dna0, label0, f1, d1, label1, summary, rep_gz)
                    results.append(fight)
                    dur_sum += fight["duration"]
                    dmg_sum += fight["dmg0"]
                    brk_sum += fight["brk0"]
                    if fight["winner"] == 0:
                        wins += 1
                        if fight["reason"] == "RING-OUT":
                            ro_w += 1
                        else:
                            ko_w += 1
                    elif fight["winner"] == 1:
                        losses += 1
                    else:
                        draws += 1
                self.send_json(
                    200,
                    {
                        "summary": {
                            "count": count,
                            "wins": wins,
                            "losses": losses,
                            "draws": draws,
                            "win_rate": round(wins * 100.0 / count, 1),
                            "ko_wins": ko_w,
                            "ringout_wins": ro_w,
                            "avg_duration": round(dur_sum / count, 1),
                            "avg_dmg": round(dmg_sum / count, 1),
                            "avg_brk": round(brk_sum / count, 2),
                        },
                        "fights": results,
                    },
                )
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
            return

        self.send_json(404, {"error": "Not found"})

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        m = re.fullmatch(r"/api/dna/specimens/(\d+)", path)
        if m:
            sid = int(m.group(1))
            with DB_LOCK, connect() as conn:
                conn.execute("DELETE FROM specimens WHERE id = ?", (sid,))
            self.send_json(200, {"ok": True})
            return
        self.send_json(404, {"error": "Not found"})


def main() -> None:
    init_db()
    srv = ThreadingHTTPServer((HOST, PORT), DnaLabHandler)
    print(f"Table Royale DNA Lab running on http://{HOST}:{PORT} (policy={POLICY_PATH})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
