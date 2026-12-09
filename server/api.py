#!/usr/bin/env python3
import base64
import datetime
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict, deque
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

DB_PATH = os.environ.get("DB_PATH", "/data/table_royale.db")
PORT = int(os.environ.get("API_PORT", "8081"))
RUNNER_BIN = os.environ.get("RUNNER_BIN", "/app/arena_runner")
ASSETS_DIR = os.environ.get("ASSETS_DIR", "/app/assets")
DNA_POLICY_PATH = os.environ.get("DNA_POLICY_PATH", os.path.join(ASSETS_DIR, "policies", "dna_all25.json"))
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "").strip().lower()
COUNTDOWN_SECS = max(5, int(os.environ.get("BET_COUNTDOWN_SECS", "300")))
SINGLE_BET_COUNTDOWN_SECS = max(COUNTDOWN_SECS, int(os.environ.get("BET_COUNTDOWN_SINGLE_SECS", "900")))
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")

GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
GITHUB_CLIENT_ID = os.environ.get("GITHUB_CLIENT_ID", "").strip()
GITHUB_CLIENT_SECRET = os.environ.get("GITHUB_CLIENT_SECRET", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_BOT_ID = (
    TELEGRAM_BOT_TOKEN.split(":", 1)[0]
    if ":" in TELEGRAM_BOT_TOKEN and TELEGRAM_BOT_TOKEN.split(":", 1)[0].isdigit()
    else ""
)

SESSION_TTL_SECS = 30 * 24 * 3600
OAUTH_STATE_TTL_SECS = 600
OAUTH_PENDING_TTL_SECS = 600
NUM_SLOTS = 3
ELO_K = 36.0
SESSION_COOKIE = "tr_session"
OAUTH_PENDING_COOKIE = "tr_oauth_pending"
DUMMY_SALT = b"table_royale_dummy_salt_v1"

LOGIN_RE = re.compile(r"^[A-Za-z0-9]{4,12}$")
ETH_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
HOST_RE = re.compile(r"^[A-Za-z0-9.\-:]+$")
VALID_PROVIDERS = {"metamask", "google", "github", "telegram"}
TG_ALLOWED_FIELDS = ("id", "first_name", "last_name", "username", "photo_url", "auth_date")

ALL_FIGHTERS = [
    ("wooden_table", "Oak Table"),
    ("monobloc_chair", "Monobloc"),
    ("drawer_cabinet", "Drawer Cabinet"),
    ("barber_chair", "Barber Chair"),
    ("vintage_cabinet", "Hutch Cabinet"),
    ("gothic_cabinet", "Gothic Cabinet"),
    ("gothic_commode", "Gothic Commode"),
    ("office_desk", "Office Desk"),
    ("bar_stool", "Bar Stool"),
    ("rocking_chair", "Rocking Chair"),
    ("velvet_sofa", "Velvet Sofa"),
    ("tufted_ottoman", "Tufted Ottoman"),
    ("school_desk", "School Desk"),
    ("picnic_table", "Picnic Table"),
    ("tool_cart", "Tool Cart"),
    ("treasure_chest", "Treasure Chest"),
    ("electric_stove", "Electric Stove"),
    ("folding_screen", "Folding Screen"),
    ("tool_chest", "Tool Chest"),
    ("wheelchair", "Wheelchair"),
    ("folding_table", "Folding Table"),
    ("folding_chair", "Folding Chair"),
    ("folding_stool", "Folding Stool"),
    ("dynasty_cabinet", "Dynasty Cabinet"),
    ("step_ladder", "Step Ladder"),
]
FIGHTER_NAME = dict(ALL_FIGHTERS)
FIGHTER_IDS = [fid for fid, _ in ALL_FIGHTERS]
FIGHTER_SET = set(FIGHTER_IDS)

DNA_DIM = 6
DNA_BUDGET = 2.5
MAX_UNITS_PER_FIGHTER = 3
DNA_AXES = [
    {"key": "front_legs", "label": "Front Legs"},
    {"key": "rear_legs", "label": "Rear Legs"},
    {"key": "hinges", "label": "Hinges"},
    {"key": "spin", "label": "Spin"},
    {"key": "drive", "label": "Drive"},
    {"key": "air", "label": "Air"},
]
LAB_FIGHTERS = [
    {"id": "wooden_table", "name": "Oak Table", "mass": "24.0 kg", "hinges_label": "Body Tilt"},
    {"id": "monobloc_chair", "name": "Monobloc", "mass": "12.0 kg", "hinges_label": "Body Tilt"},
    {"id": "drawer_cabinet", "name": "Drawer Cabinet", "mass": "33.2 kg", "hinges_label": "Drawers"},
    {"id": "barber_chair", "name": "Barber Chair", "mass": "29.0 kg", "hinges_label": "Swivel"},
    {"id": "vintage_cabinet", "name": "Hutch Cabinet", "mass": "32.9 kg", "hinges_label": "Doors"},
    {"id": "gothic_cabinet", "name": "Gothic Cabinet", "mass": "32.0 kg", "hinges_label": "Doors"},
    {"id": "gothic_commode", "name": "Gothic Commode", "mass": "32.3 kg", "hinges_label": "Drawers"},
    {"id": "office_desk", "name": "Office Desk", "mass": "36.6 kg", "hinges_label": "Drawers"},
    {"id": "bar_stool", "name": "Bar Stool", "mass": "15.0 kg", "hinges_label": "Body Tilt"},
    {"id": "rocking_chair", "name": "Rocking Chair", "mass": "13.7 kg", "hinges_label": "Body Tilt"},
    {"id": "velvet_sofa", "name": "Velvet Sofa", "mass": "32.0 kg", "hinges_label": "Body Tilt"},
    {"id": "tufted_ottoman", "name": "Tufted Ottoman", "mass": "14.0 kg", "hinges_label": "Body Tilt"},
    {"id": "school_desk", "name": "School Desk", "mass": "16.2 kg", "hinges_label": "Body Tilt"},
    {"id": "picnic_table", "name": "Picnic Table", "mass": "29.5 kg", "hinges_label": "Body Tilt"},
    {"id": "tool_cart", "name": "Tool Cart", "mass": "22.3 kg", "hinges_label": "Body Tilt"},
    {"id": "treasure_chest", "name": "Treasure Chest", "mass": "29.8 kg", "hinges_label": "Lid"},
    {"id": "electric_stove", "name": "Electric Stove", "mass": "33.1 kg", "hinges_label": "Oven & Racks"},
    {"id": "folding_screen", "name": "Folding Screen", "mass": "20.7 kg", "hinges_label": "Wings"},
    {"id": "tool_chest", "name": "Tool Chest", "mass": "25.3 kg", "hinges_label": "Lid"},
    {"id": "wheelchair", "name": "Wheelchair", "mass": "19.8 kg", "hinges_label": "Wheels"},
    {"id": "folding_table", "name": "Folding Table", "mass": "19.8 kg", "hinges_label": "Leaves"},
    {"id": "folding_chair", "name": "Folding Chair", "mass": "14.0 kg", "hinges_label": "Backrest"},
    {"id": "folding_stool", "name": "Folding Stool", "mass": "14.6 kg", "hinges_label": "Wings"},
    {"id": "dynasty_cabinet", "name": "Dynasty Cabinet", "mass": "31.9 kg", "hinges_label": "Doors & Drawers"},
    {"id": "step_ladder", "name": "Step Ladder", "mass": "15.8 kg", "hinges_label": "Back Frame"},
]
LAB_FIGHTER_MAP = {f["id"]: f for f in LAB_FIGHTERS}
LAB_FIGHTER_IDS = [f["id"] for f in LAB_FIGHTERS]
LAB_FIGHTER_SET = set(LAB_FIGHTER_IDS)


def clamp_dna(vals) -> list[float]:
    out = [0.0] * DNA_DIM
    if isinstance(vals, (list, tuple)):
        for i in range(min(DNA_DIM, len(vals))):
            try:
                v = float(vals[i])
                if v == v:
                    out[i] = max(-1.0, min(1.0, v))
            except (TypeError, ValueError):
                pass
    l1 = sum(abs(v) for v in out)
    if l1 > DNA_BUDGET:
        scale = DNA_BUDGET / l1
        out = [v * scale for v in out]
    out = [round(v, 2) for v in out]
    overshoot = round(sum(abs(v) for v in out) - DNA_BUDGET, 4)
    if overshoot > 0:
        idx = max(range(DNA_DIM), key=lambda k: abs(out[k]))
        sign = 1.0 if out[idx] >= 0 else -1.0
        out[idx] = round(sign * max(0.0, abs(out[idx]) - overshoot), 2)
    return out


def sample_budgeted_dna() -> list[float]:
    out = [0.0] * DNA_DIM
    count = 2 if secrets.randbelow(100) < 55 else 3
    idxs = list(range(DNA_DIM))
    for i in range(DNA_DIM - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        idxs[i], idxs[j] = idxs[j], idxs[i]
    rem = DNA_BUDGET
    for k in idxs[:count]:
        if rem <= 0.05:
            break
        mag = min(1.0, rem, 0.4 + 0.6 * (secrets.randbelow(1001) / 1000.0))
        out[k] = mag if secrets.randbelow(2) == 0 else -mag
        rem -= mag
    return clamp_dna(out)


def encode_dna_code(fighter_id: str, dna: list[float]) -> str:
    idx = LAB_FIGHTER_IDS.index(fighter_id) if fighter_id in LAB_FIGHTER_IDS else 0
    raw = bytes([idx] + [int(round((max(-1.0, min(1.0, v)) + 1.0) * 127.5)) for v in dna[:DNA_DIM]])
    hx = raw.hex().upper()
    return f"DNA-{hx[0:2]}-{hx[2:6]}-{hx[6:10]}-{hx[10:14]}"

DB_LOCK = threading.Lock()
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
LAB_REPLAY_LOCK = threading.Lock()
LAB_REPLAYS: OrderedDict[str, tuple[int, bytes]] = OrderedDict()
MAX_LAB_REPLAYS = 64


def check_rate_limit(key: str, limit: int, window_secs: float) -> bool:
    now = time.monotonic()
    with RATE_LOCK:
        q = RATE_BUCKETS[key]
        cutoff = now - window_secs
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        hashlib.scrypt(password.encode("utf-8"), salt=DUMMY_SALT, n=16384, r=8, p=1, dklen=32)
        return False
    try:
        scheme, n_s, r_s, p_s, salt_hex, dk_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=32,
        )
        return hmac.compare_digest(dk, bytes.fromhex(dk_hex))
    except Exception:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def is_admin_login(login_lower: str) -> bool:
    if not ADMIN_USERNAME:
        return False
    return hmac.compare_digest(login_lower, ADMIN_USERNAME)


def connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def pick_random_pair(avoid_pairs: set[tuple[str, str]]) -> tuple[str, str]:
    for _ in range(40):
        a = secrets.choice(FIGHTER_IDS)
        b = secrets.choice(FIGHTER_IDS)
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key not in avoid_pairs:
            avoid_pairs.add(key)
            return a, b
    a = FIGHTER_IDS[0]
    b = FIGHTER_IDS[1]
    return a, b


def ensure_three_slots(conn: sqlite3.Connection) -> None:
    now = int(time.time())
    rows = conn.execute(
        "SELECT slot, fighter0, fighter1 FROM fights WHERE status IN ('waiting', 'countdown', 'running')"
    ).fetchall()
    occupied = {int(r["slot"]) for r in rows}
    avoid = {(min(r["fighter0"], r["fighter1"]), max(r["fighter0"], r["fighter1"])) for r in rows}
    for slot in range(NUM_SLOTS):
        if slot not in occupied:
            f0, f1 = pick_random_pair(avoid)
            conn.execute(
                """
                INSERT INTO fights (slot, fighter0, fighter1, status, created_at)
                VALUES (?, ?, ?, 'waiting', ?)
                """,
                (slot, f0, f1, now),
            )


def init_db() -> None:
    with DB_LOCK, connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                login TEXT NOT NULL,
                login_lower TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                elo REAL NOT NULL DEFAULT 1500.0,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slot INTEGER NOT NULL,
                fighter0 TEXT NOT NULL,
                fighter1 TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                executes_at INTEGER,
                started_at INTEGER,
                finished_at INTEGER,
                seed INTEGER,
                winner INTEGER,
                reason TEXT,
                duration REAL,
                dmg0 REAL,
                dmg1 REAL,
                brk0 INTEGER,
                brk1 INTEGER,
                replay_gz BLOB
            );
            CREATE TABLE IF NOT EXISTS bets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fight_id INTEGER NOT NULL REFERENCES fights(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                side INTEGER NOT NULL CHECK(side IN (0, 1)),
                created_at INTEGER NOT NULL,
                elo_delta REAL,
                UNIQUE(fight_id, user_id)
            );
            CREATE TABLE IF NOT EXISTS user_identities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                provider_uid TEXT NOT NULL,
                provider_label TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                UNIQUE(provider, provider_uid)
            );
            CREATE TABLE IF NOT EXISTS oauth_states (
                state TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                code_verifier TEXT,
                nonce TEXT,
                link_user_id INTEGER,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS oauth_pending (
                token_hash TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                provider_uid TEXT NOT NULL,
                provider_label TEXT NOT NULL,
                suggested_login TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lab_units (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                fighter_id TEXT NOT NULL,
                name TEXT NOT NULL,
                dna_json TEXT NOT NULL,
                dna_code TEXT NOT NULL,
                current_streak INTEGER NOT NULL DEFAULT 0,
                best_streak INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fights_status ON fights(status, slot);
            CREATE INDEX IF NOT EXISTS idx_bets_fight ON bets(fight_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_exp ON sessions(expires_at);
            CREATE INDEX IF NOT EXISTS idx_identities_user ON user_identities(user_id);
            CREATE INDEX IF NOT EXISTS idx_oauth_states_exp ON oauth_states(expires_at);
            CREATE INDEX IF NOT EXISTS idx_oauth_pending_exp ON oauth_pending(expires_at);
            CREATE INDEX IF NOT EXISTS idx_lab_units_user ON lab_units(user_id, fighter_id);
            """
        )
        lab_cols = {r["name"] for r in conn.execute("PRAGMA table_info(lab_units)").fetchall()}
        if "current_streak" not in lab_cols:
            conn.execute("ALTER TABLE lab_units ADD COLUMN current_streak INTEGER NOT NULL DEFAULT 0")
        if "best_streak" not in lab_cols:
            conn.execute("ALTER TABLE lab_units ADD COLUMN best_streak INTEGER NOT NULL DEFAULT 0")
        now = int(time.time())
        # Recover any fight interrupted mid-run by a container restart
        conn.execute(
            "UPDATE fights SET status = 'countdown', executes_at = ? WHERE status = 'running'",
            (now,),
        )
        # Promote any waiting fights that already have bets under the 1-bet (15m) / 2+ bets (5m) rule
        for r in conn.execute(
            """
            SELECT f.id, COUNT(b.id) AS cnt
            FROM fights f
            JOIN bets b ON b.fight_id = f.id
            WHERE f.status = 'waiting'
            GROUP BY f.id
            """
        ).fetchall():
            cnt = int(r["cnt"])
            delay = COUNTDOWN_SECS if cnt >= 2 else SINGLE_BET_COUNTDOWN_SECS
            conn.execute(
                "UPDATE fights SET status = 'countdown', executes_at = ? WHERE id = ? AND status = 'waiting'",
                (now + delay, int(r["id"])),
            )
        ensure_three_slots(conn)


def provider_config_dict() -> dict:
    return {
        "metamask": True,
        "google": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
        "github": bool(GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET),
        "telegram": bool(TELEGRAM_BOT_TOKEN and TELEGRAM_BOT_ID),
        "telegram_bot_id": TELEGRAM_BOT_ID or None,
    }


def pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def short_eth_address(addr: str) -> str:
    return f"{addr[:6]}...{addr[-4:]}"


def derive_suggested_login(conn: sqlite3.Connection, raw_hint: str, fallback_prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_hint or "")
    if not re.search(r"[A-Za-z]", cleaned):
        cleaned = f"{fallback_prefix}{cleaned}"
    if len(cleaned) < 4:
        cleaned = f"{cleaned}{secrets.token_hex(2)}"
    base = cleaned[:12]
    if not LOGIN_RE.fullmatch(base) or not re.search(r"[A-Za-z]", base):
        base = f"{fallback_prefix}{secrets.token_hex(3)}"[:12]

    cand = base
    for n in range(1, 50):
        exists = conn.execute(
            "SELECT 1 FROM users WHERE login_lower = ?",
            (cand.lower(),),
        ).fetchone()
        if not exists:
            return cand
        suffix = str(n)
        cand = f"{base[: 12 - len(suffix)]}{suffix}"
    return f"{fallback_prefix}{secrets.token_hex(3)}"[:12]


def verify_eth_signature(address_lower: str, message_text: str, signature_hex: str) -> bool:
    try:
        proc = subprocess.run(
            [RUNNER_BIN, "verify-eth", address_lower, message_text.encode("utf-8").hex(), signature_hex],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return False
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(res.get("ok")) and hmac.compare_digest(str(res.get("address", "")).lower(), address_lower)
    except Exception:
        return False


def verify_telegram_payload(data: dict) -> tuple[bool, str]:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_BOT_ID:
        return False, "Telegram login is not configured."
    recv_hash = str(data.get("hash", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", recv_hash):
        return False, "Invalid Telegram signature."
    try:
        auth_date = int(data.get("auth_date", 0))
        tg_id = int(data.get("id", 0))
    except (TypeError, ValueError):
        return False, "Invalid Telegram auth fields."
    if tg_id <= 0:
        return False, "Invalid Telegram user id."
    now = int(time.time())
    if abs(now - auth_date) > 300:
        return False, "Telegram login expired. Try again."

    pairs = []
    for k in sorted(TG_ALLOWED_FIELDS):
        if k in data and data[k] is not None and str(data[k]) != "":
            pairs.append(f"{k}={data[k]}")
    check_str = "\n".join(pairs)
    secret_key = hashlib.sha256(TELEGRAM_BOT_TOKEN.encode("utf-8")).digest()
    expected = hmac.new(secret_key, check_str.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, recv_hash):
        return False, "Invalid Telegram signature."
    return True, ""


def http_json_request(
    url: str,
    form_data: dict | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    req_headers = {"Accept": "application/json", "User-Agent": "TableRoyale/1.0"}
    if headers:
        req_headers.update(headers)
    body = None
    if form_data is not None:
        body = urlencode(form_data).encode("utf-8")
        req_headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_user_identities(conn: sqlite3.Connection, user_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT provider, provider_label FROM user_identities WHERE user_id = ? ORDER BY created_at ASC",
        (user_id,),
    ).fetchall()
    return [{"provider": str(r["provider"]), "label": str(r["provider_label"])} for r in rows]


def build_user_dict_from_row(row: sqlite3.Row) -> dict:
    return {
        "id": int(row["id"]),
        "login": str(row["login"]),
        "elo": round(float(row["elo"]), 1),
        "wins": int(row["wins"]),
        "losses": int(row["losses"]),
        "is_admin": is_admin_login(str(row["login_lower"])),
    }


def resolve_external_identity(
    conn: sqlite3.Connection,
    provider: str,
    provider_uid: str,
    provider_label: str,
    suggested_hint: str,
    fallback_prefix: str,
    link_user_id: int | None,
) -> tuple:
    now = int(time.time())
    conn.execute("DELETE FROM oauth_pending WHERE expires_at <= ?", (now,))

    existing = conn.execute(
        "SELECT user_id FROM user_identities WHERE provider = ? AND provider_uid = ?",
        (provider, provider_uid),
    ).fetchone()

    if link_user_id is not None:
        if existing and int(existing["user_id"]) != link_user_id:
            return ("error", 409, f"This {provider} account is already linked to another user.")
        if not existing:
            conn.execute(
                """
                INSERT INTO user_identities (user_id, provider, provider_uid, provider_label, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (link_user_id, provider, provider_uid, provider_label, now),
            )
        row = conn.execute(
            "SELECT id, login, login_lower, elo, wins, losses FROM users WHERE id = ?",
            (link_user_id,),
        ).fetchone()
        if not row:
            return ("error", 404, "User account not found.")
        return ("linked", build_user_dict_from_row(row), get_user_identities(conn, link_user_id))

    if existing:
        uid = int(existing["user_id"])
        row = conn.execute(
            "SELECT id, login, login_lower, elo, wins, losses FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
        if not row:
            return ("error", 404, "User account not found.")
        token = secrets.token_urlsafe(32)
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (hash_token(token), uid, now, now + SESSION_TTL_SECS),
        )
        return ("session", token, build_user_dict_from_row(row), get_user_identities(conn, uid))

    suggested = derive_suggested_login(conn, suggested_hint, fallback_prefix)
    pending_token = secrets.token_urlsafe(32)
    conn.execute(
        """
        INSERT INTO oauth_pending (token_hash, provider, provider_uid, provider_label, suggested_login, created_at, expires_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (hash_token(pending_token), provider, provider_uid, provider_label, suggested, now, now + OAUTH_PENDING_TTL_SECS),
    )
    return (
        "pending",
        pending_token,
        {
            "provider": provider,
            "provider_label": provider_label,
            "suggested_login": suggested,
        },
    )


def compute_odds(n0: int, n1: int) -> tuple[float, float, float, float]:
    total = n0 + n1
    if total <= 1:
        return 2.0, 2.0, 0.5, 0.5
    if n0 == 0 or n1 == 0:
        p_backed = min(0.85, total / (total + 1))
        p0 = p_backed if n0 > 0 else (1.0 - p_backed)
        p1 = 1.0 - p0
        return round(1.0 / p0, 2), round(1.0 / p1, 2), p0, p1
    p0 = max(0.08, min(0.92, n0 / total))
    p1 = 1.0 - p0
    return round(1.0 / p0, 2), round(1.0 / p1, 2), p0, p1


def execute_fight_job(fight_id: int, slot: int, f0: str, f1: str) -> None:
    seed = secrets.randbits(63)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="tr_rep_", suffix=".bin")
    os.close(tmp_fd)
    try:
        proc = subprocess.run(
            [RUNNER_BIN, f0, f1, str(seed), tmp_path],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        summary = json.loads(proc.stdout.strip().splitlines()[-1])
        with open(tmp_path, "rb") as rf:
            raw_replay = rf.read()
        replay_gz = gzip.compress(raw_replay, compresslevel=6)
    except Exception as exc:
        print(f"[executor] fight {fight_id} failed: {exc}", flush=True)
        with DB_LOCK, connect() as conn:
            conn.execute(
                "UPDATE fights SET status = 'countdown', executes_at = ? WHERE id = ? AND status = 'running'",
                (int(time.time()) + 5, fight_id),
            )
        return
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    winner = summary.get("winner")
    reason = str(summary.get("reason") or "KNOCKOUT")
    duration = float(summary.get("duration") or 0.0)
    dmg0 = float(summary.get("dmg0") or 0.0)
    dmg1 = float(summary.get("dmg1") or 0.0)
    brk0 = int(summary.get("brk0") or 0)
    brk1 = int(summary.get("brk1") or 0)
    used_seed = int(summary.get("seed") or seed) & ((1 << 63) - 1)
    now = int(time.time())

    with DB_LOCK, connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                UPDATE fights
                SET status = 'finished',
                    finished_at = ?,
                    seed = ?,
                    winner = ?,
                    reason = ?,
                    duration = ?,
                    dmg0 = ?,
                    dmg1 = ?,
                    brk0 = ?,
                    brk1 = ?,
                    replay_gz = ?
                WHERE id = ?
                """,
                (now, used_seed, winner, reason, duration, dmg0, dmg1, brk0, brk1, replay_gz, fight_id),
            )

            bets = conn.execute(
                "SELECT id, user_id, side FROM bets WHERE fight_id = ?",
                (fight_id,),
            ).fetchall()
            n0 = sum(1 for b in bets if int(b["side"]) == 0)
            n1 = sum(1 for b in bets if int(b["side"]) == 1)
            _, _, p0, p1 = compute_odds(n0, n1)

            for b in bets:
                side = int(b["side"])
                if winner in (0, 1) and (n0 + n1) >= 1:
                    p_side = p0 if side == 0 else p1
                    won = side == int(winner)
                    delta = round(ELO_K * (1.0 - p_side), 2) if won else round(-ELO_K * p_side, 2)
                    conn.execute("UPDATE bets SET elo_delta = ? WHERE id = ?", (delta, b["id"]))
                    conn.execute(
                        """
                        UPDATE users
                        SET elo = MAX(100.0, elo + ?),
                            wins = wins + ?,
                            losses = losses + ?
                        WHERE id = ?
                        """,
                        (delta, 1 if won else 0, 0 if won else 1, b["user_id"]),
                    )
                else:
                    conn.execute("UPDATE bets SET elo_delta = 0.0 WHERE id = ?", (b["id"],))

            ensure_three_slots(conn)
            conn.execute("COMMIT")
            print(
                f"[executor] fight #{fight_id} (slot {slot}) {f0} vs {f1} -> winner={winner} ({reason}, {duration:.1f}s), bets={n0}/{n1}, replay={len(replay_gz)//1024}KB gz",
                flush=True,
            )
        except Exception:
            conn.execute("ROLLBACK")
            raise


def executor_loop() -> None:
    while True:
        due_jobs = []
        now = int(time.time())
        try:
            with DB_LOCK, connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    UPDATE fights
                    SET status = 'countdown', executes_at = ?
                    WHERE status = 'running' AND started_at IS NOT NULL AND started_at <= ?
                    """,
                    (now, now - 60),
                )
                rows = conn.execute(
                    """
                    SELECT id, slot, fighter0, fighter1
                    FROM fights
                    WHERE status = 'countdown' AND executes_at IS NOT NULL AND executes_at <= ?
                    ORDER BY executes_at ASC
                    """,
                    (now,),
                ).fetchall()
                for r in rows:
                    conn.execute(
                        "UPDATE fights SET status = 'running', started_at = ? WHERE id = ?",
                        (now, r["id"]),
                    )
                    due_jobs.append((int(r["id"]), int(r["slot"]), str(r["fighter0"]), str(r["fighter1"])))
                conn.execute("COMMIT")
        except Exception as exc:
            print(f"[executor] poll error: {exc}", flush=True)

        for job in due_jobs:
            try:
                execute_fight_job(*job)
            except Exception as exc:
                print(f"[executor] unhandled job error for fight #{job[0]}: {exc}", flush=True)
                try:
                    with DB_LOCK, connect() as conn:
                        conn.execute(
                            "UPDATE fights SET status = 'countdown', executes_at = ? WHERE id = ? AND status = 'running'",
                            (int(time.time()) + 5, job[0]),
                        )
                except Exception:
                    pass

        time.sleep(1.0)


def get_allowed_assets(conn: sqlite3.Connection, is_admin: bool) -> tuple[set[str], set[str]]:
    if is_admin:
        return set(FIGHTER_SET), set(FIGHTER_SET)
    up_rows = conn.execute(
        "SELECT fighter0, fighter1 FROM fights WHERE status IN ('waiting', 'countdown', 'running')"
    ).fetchall()
    fin_rows = conn.execute(
        "SELECT fighter0, fighter1 FROM fights WHERE status = 'finished' ORDER BY finished_at DESC LIMIT 30"
    ).fetchall()
    portraits = set()
    models = set()
    for r in up_rows:
        portraits.add(r["fighter0"])
        portraits.add(r["fighter1"])
    for r in fin_rows:
        portraits.add(r["fighter0"])
        portraits.add(r["fighter1"])
        models.add(r["fighter0"])
        models.add(r["fighter1"])
    return portraits, models


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return fwd or (self.client_address[0] if self.client_address else "unknown")

    def is_https_request(self) -> bool:
        proto = self.headers.get("X-Forwarded-Proto", "").lower()
        host = (self.headers.get("Host") or "").lower()
        return proto == "https" or (not host.startswith("127.0.0.1") and not host.startswith("localhost"))

    def send_json(self, code: int, payload: dict, extra_headers: list[tuple[str, str]] | None = None) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def send_bytes(self, code: int, data: bytes, ctype: str, extra_headers: list[tuple[str, str]] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict | None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return None
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "application/json" not in ctype:
            self.send_json(415, {"error": "Expected application/json"})
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 32768:
            self.send_json(400, {"error": "Invalid request body"})
            return None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self.send_json(400, {"error": "Malformed JSON"})
            return None
        if not isinstance(data, dict):
            self.send_json(400, {"error": "Expected JSON object"})
            return None
        return data

    def public_origin(self) -> str:
        if PUBLIC_BASE_URL:
            return PUBLIC_BASE_URL
        host = (self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or "").split(",")[0].strip()
        if not host or not HOST_RE.fullmatch(host):
            host = f"127.0.0.1:{PORT}"
        scheme = "https" if self.is_https_request() else "http"
        return f"{scheme}://{host}"

    def send_redirect(self, location: str, extra_headers: list[tuple[str, str]] | None = None) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()

    def get_cookie_value(self, name: str) -> str | None:
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(raw_cookie)
        except Exception:
            return None
        morsel = cookie.get(name)
        return morsel.value if morsel and morsel.value else None

    def get_session_token(self) -> str | None:
        return self.get_cookie_value(SESSION_COOKIE)

    def make_cookie(self, name: str, value: str, max_age: int) -> tuple[str, str]:
        parts = [
            f"{name}={value}",
            "HttpOnly",
            "SameSite=Lax",
            "Path=/",
            f"Max-Age={max_age}",
        ]
        if self.is_https_request():
            parts.append("Secure")
        return ("Set-Cookie", "; ".join(parts))

    def make_session_cookie(self, token: str, max_age: int) -> tuple[str, str]:
        return self.make_cookie(SESSION_COOKIE, token, max_age)

    def make_pending_cookie(self, token: str, max_age: int) -> tuple[str, str]:
        return self.make_cookie(OAUTH_PENDING_COOKIE, token, max_age)

    def current_user(self) -> dict | None:
        token = self.get_session_token()
        if not token:
            return None
        th = hash_token(token)
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.login, u.login_lower, u.elo, u.wins, u.losses
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (th, now),
            ).fetchone()
            if not row:
                return None
            return {
                "id": int(row["id"]),
                "login": str(row["login"]),
                "login_lower": str(row["login_lower"]),
                "elo": round(float(row["elo"]), 1),
                "wins": int(row["wins"]),
                "losses": int(row["losses"]),
                "is_admin": is_admin_login(str(row["login_lower"])),
            }

    def current_pending_oauth(self) -> dict | None:
        token = self.get_cookie_value(OAUTH_PENDING_COOKIE)
        if not token:
            return None
        th = hash_token(token)
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            row = conn.execute(
                """
                SELECT provider, provider_label, suggested_login
                FROM oauth_pending
                WHERE token_hash = ? AND expires_at > ?
                """,
                (th, now),
            ).fetchone()
        if not row:
            return None
        return {
            "provider": str(row["provider"]),
            "provider_label": str(row["provider_label"]),
            "suggested_login": str(row["suggested_login"]),
        }

    def user_public_dict(self, u: dict) -> dict:
        return {
            "id": u["id"],
            "login": u["login"],
            "elo": u["elo"],
            "wins": u["wins"],
            "losses": u["losses"],
            "is_admin": u["is_admin"],
        }

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self.send_json(200, {"ok": True})
            return

        if path == "/api/auth/providers":
            self.send_json(200, provider_config_dict())
            return

        if path == "/api/auth/me":
            u = self.current_user()
            if not u:
                pending = self.current_pending_oauth()
                payload = {"authenticated": False, "providers": provider_config_dict()}
                if pending:
                    payload["pending_oauth"] = pending
                self.send_json(200, payload)
                return
            with DB_LOCK, connect() as conn:
                identities = get_user_identities(conn, u["id"])
            self.send_json(
                200,
                {
                    "authenticated": True,
                    "user": self.user_public_dict(u),
                    "identities": identities,
                    "providers": provider_config_dict(),
                },
            )
            return

        if path == "/api/auth/google/start":
            self.handle_google_start(parsed.query)
            return
        if path == "/api/auth/google/callback":
            self.handle_google_callback(parsed.query)
            return
        if path == "/api/auth/github/start":
            self.handle_github_start(parsed.query)
            return
        if path == "/api/auth/github/callback":
            self.handle_github_callback(parsed.query)
            return
        if path == "/api/auth/telegram/callback":
            self.handle_telegram_callback(parsed.query)
            return

        u = self.current_user()
        if not u:
            self.send_json(401, {"error": "Authentication required"})
            return

        if path == "/api/lab/state":
            self.handle_lab_state(u)
            return

        if path == "/api/state":
            self.handle_state(u)
            return

        if path == "/api/leaderboard":
            self.handle_leaderboard(u)
            return

        m_lab_rep = re.fullmatch(r"/api/lab/replays/([A-Za-z0-9_-]{16,64})", path)
        if m_lab_rep:
            self.handle_lab_replay(u, m_lab_rep.group(1))
            return

        m_rep = re.fullmatch(r"/api/fights/(\d+)/replay", path)
        if m_rep:
            self.handle_get_replay(int(m_rep.group(1)))
            return

        m_asset = re.fullmatch(r"/api/assets/(portrait|fighter|banner)/([a-z0-9_]+)\.(webp|glb|jpg)", path)
        if m_asset:
            self.handle_get_asset(u, m_asset.group(1), m_asset.group(2), m_asset.group(3))
            return

        self.send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/auth/register":
            self.handle_register()
            return
        if path == "/api/auth/login":
            self.handle_login()
            return
        if path == "/api/auth/logout":
            self.handle_logout()
            return
        if path == "/api/auth/metamask/nonce":
            self.handle_metamask_nonce()
            return
        if path == "/api/auth/metamask/verify":
            self.handle_metamask_verify()
            return
        if path == "/api/auth/telegram/verify":
            self.handle_telegram_verify()
            return
        if path == "/api/auth/oauth/complete":
            self.handle_oauth_complete()
            return
        if path == "/api/auth/oauth/cancel":
            self.handle_oauth_cancel()
            return

        u = self.current_user()
        if not u:
            self.send_json(401, {"error": "Authentication required"})
            return

        if path == "/api/auth/unlink":
            self.handle_unlink(u)
            return

        if path == "/api/lab/units":
            self.handle_lab_create_unit(u)
            return

        m_unit_fight = re.fullmatch(r"/api/lab/units/(\d+)/fight", path)
        if m_unit_fight:
            self.handle_lab_fight(u, int(m_unit_fight.group(1)))
            return

        m_unit = re.fullmatch(r"/api/lab/units/(\d+)", path)
        if m_unit:
            self.handle_lab_update_unit(u, int(m_unit.group(1)))
            return

        m_bet = re.fullmatch(r"/api/fights/(\d+)/bet", path)
        if m_bet:
            self.handle_place_bet(u, int(m_bet.group(1)))
            return

        m_admin = re.fullmatch(r"/api/admin/fights/(\d+)/pair", path)
        if m_admin:
            self.handle_admin_set_pair(u, int(m_admin.group(1)))
            return

        self.send_json(404, {"error": "Not found"})

    def do_PATCH(self) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        u = self.current_user()
        if not u:
            self.send_json(401, {"error": "Authentication required"})
            return
        path = urlparse(self.path).path
        m_unit_fight = re.fullmatch(r"/api/lab/units/(\d+)/fight", path)
        if m_unit_fight:
            self.handle_lab_fight(u, int(m_unit_fight.group(1)))
            return

        m_unit = re.fullmatch(r"/api/lab/units/(\d+)", path)
        if m_unit:
            self.handle_lab_update_unit(u, int(m_unit.group(1)))
            return
        self.send_json(404, {"error": "Not found"})

    def do_DELETE(self) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        u = self.current_user()
        if not u:
            self.send_json(401, {"error": "Authentication required"})
            return
        path = urlparse(self.path).path
        m_unit_fight = re.fullmatch(r"/api/lab/units/(\d+)/fight", path)
        if m_unit_fight:
            self.handle_lab_fight(u, int(m_unit_fight.group(1)))
            return

        m_unit = re.fullmatch(r"/api/lab/units/(\d+)", path)
        if m_unit:
            self.handle_lab_delete_unit(u, int(m_unit.group(1)))
            return
        self.send_json(404, {"error": "Not found"})

    def handle_register(self) -> None:
        if not check_rate_limit(f"reg_req:{self.client_ip()}", 30, 300.0):
            self.send_json(429, {"error": "Too many registration attempts. Try again later."})
            return
        body = self.read_json()
        if body is None:
            return
        login = str(body.get("login", "")).strip()
        password = str(body.get("password", ""))
        password_repeat = str(body.get("password_repeat", ""))

        if not LOGIN_RE.fullmatch(login) or not re.search(r"[A-Za-z]", login):
            self.send_json(400, {"error": "Login must be 4-12 English letters/digits (at least one letter)."})
            return
        if len(password) < 6 or len(password) > 128:
            self.send_json(400, {"error": "Password must be 6-128 characters."})
            return
        if not hmac.compare_digest(password, password_repeat):
            self.send_json(400, {"error": "Passwords do not match."})
            return

        if not check_rate_limit(f"reg:{self.client_ip()}", 10, 900.0):
            self.send_json(429, {"error": "Too many registration attempts. Try again later."})
            return

        login_lower = login.lower()
        pw_hash = hash_password(password)
        now = int(time.time())
        token = secrets.token_urlsafe(32)
        th = hash_token(token)

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT INTO users (login, login_lower, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (login, login_lower, pw_hash, now),
                )
                uid = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (th, uid, now, now + SESSION_TTL_SECS),
                )
                conn.execute("COMMIT")
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                self.send_json(409, {"error": "This login is already taken."})
                return
            except Exception:
                conn.execute("ROLLBACK")
                raise

        user = {
            "id": uid,
            "login": login,
            "elo": 1500.0,
            "wins": 0,
            "losses": 0,
            "is_admin": is_admin_login(login_lower),
        }
        self.send_json(
            201,
            {"authenticated": True, "user": user},
            extra_headers=[self.make_session_cookie(token, SESSION_TTL_SECS)],
        )

    def handle_login(self) -> None:
        if not check_rate_limit(f"login:{self.client_ip()}", 12, 300.0):
            self.send_json(429, {"error": "Too many login attempts. Wait a few minutes."})
            return
        body = self.read_json()
        if body is None:
            return
        login = str(body.get("login", "")).strip()
        password = str(body.get("password", ""))
        login_lower = login.lower()

        with DB_LOCK, connect() as conn:
            row = conn.execute(
                "SELECT id, login, login_lower, password_hash, elo, wins, losses FROM users WHERE login_lower = ?",
                (login_lower,),
            ).fetchone()

        ok = verify_password(password, str(row["password_hash"]) if row else None)
        if not row or not ok:
            self.send_json(401, {"error": "Invalid login or password."})
            return

        now = int(time.time())
        token = secrets.token_urlsafe(32)
        th = hash_token(token)
        with DB_LOCK, connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (th, int(row["id"]), now, now + SESSION_TTL_SECS),
            )

        user = {
            "id": int(row["id"]),
            "login": str(row["login"]),
            "elo": round(float(row["elo"]), 1),
            "wins": int(row["wins"]),
            "losses": int(row["losses"]),
            "is_admin": is_admin_login(str(row["login_lower"])),
        }
        self.send_json(
            200,
            {"authenticated": True, "user": user},
            extra_headers=[self.make_session_cookie(token, SESSION_TTL_SECS)],
        )

    def handle_logout(self) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        token = self.get_session_token()
        if token:
            th = hash_token(token)
            with DB_LOCK, connect() as conn:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
        self.send_json(
            200,
            {"ok": True},
            extra_headers=[
                self.make_session_cookie("", 0),
                self.make_pending_cookie("", 0),
            ],
        )

    def send_external_auth_json(self, outcome: tuple) -> None:
        kind = outcome[0]
        if kind == "error":
            self.send_json(outcome[1], {"error": outcome[2]})
            return
        if kind == "linked":
            self.send_json(200, {"authenticated": True, "linked": True, "user": outcome[1], "identities": outcome[2]})
            return
        if kind == "session":
            self.send_json(
                200,
                {"authenticated": True, "user": outcome[2], "identities": outcome[3]},
                extra_headers=[
                    self.make_session_cookie(outcome[1], SESSION_TTL_SECS),
                    self.make_pending_cookie("", 0),
                ],
            )
            return
        if kind == "pending":
            self.send_json(
                200,
                {"authenticated": False, "needs_login": True, "pending_oauth": outcome[2]},
                extra_headers=[self.make_pending_cookie(outcome[1], OAUTH_PENDING_TTL_SECS)],
            )

    def redirect_external_auth(self, outcome: tuple) -> None:
        kind = outcome[0]
        if kind == "error":
            self.send_redirect("/?" + urlencode({"auth_error": outcome[2]}))
            return
        if kind == "linked":
            self.send_redirect("/?" + urlencode({"auth_notice": "Account linked."}))
            return
        if kind == "session":
            self.send_redirect(
                "/",
                extra_headers=[
                    self.make_session_cookie(outcome[1], SESSION_TTL_SECS),
                    self.make_pending_cookie("", 0),
                ],
            )
            return
        if kind == "pending":
            self.send_redirect(
                "/",
                extra_headers=[self.make_pending_cookie(outcome[1], OAUTH_PENDING_TTL_SECS)],
            )

    def handle_metamask_nonce(self) -> None:
        if not check_rate_limit(f"mm_nonce:{self.client_ip()}", 20, 300.0):
            self.send_json(429, {"error": "Too many wallet requests. Try again shortly."})
            return
        body = self.read_json()
        if body is None:
            return
        addr = str(body.get("address", "")).strip()
        if not ETH_ADDR_RE.fullmatch(addr):
            self.send_json(400, {"error": "Invalid Ethereum address."})
            return
        addr_lower = addr.lower()
        mode = str(body.get("mode", "login"))
        cur = self.current_user()
        link_uid = cur["id"] if (mode == "link" and cur) else None
        if mode == "link" and not cur:
            self.send_json(401, {"error": "Sign in before linking a wallet."})
            return

        origin = self.public_origin()
        domain = urlparse(origin).netloc or f"127.0.0.1:{PORT}"
        nonce = secrets.token_hex(16)
        issued_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = (
            f"{domain} wants you to sign in with your Ethereum account:\n"
            f"{addr}\n\n"
            f"Sign in to Table Royale Arena\n\n"
            f"URI: {origin}\n"
            f"Version: 1\n"
            f"Chain ID: 1\n"
            f"Nonce: {nonce}\n"
            f"Issued At: {issued_at}"
        )
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO oauth_states (state, provider, code_verifier, nonce, link_user_id, created_at, expires_at)
                VALUES (?, 'metamask', ?, ?, ?, ?, ?)
                """,
                (nonce, addr_lower, message, link_uid, now, now + 300),
            )
        self.send_json(200, {"nonce": nonce, "message": message})

    def handle_metamask_verify(self) -> None:
        if not check_rate_limit(f"mm_verify:{self.client_ip()}", 20, 300.0):
            self.send_json(429, {"error": "Too many wallet attempts. Try again shortly."})
            return
        body = self.read_json()
        if body is None:
            return
        nonce = str(body.get("nonce", "")).strip()
        signature = str(body.get("signature", "")).strip()
        if not re.fullmatch(r"[0-9a-f]{32}", nonce):
            self.send_json(400, {"error": "Invalid or expired challenge."})
            return
        if not re.fullmatch(r"0x[0-9a-fA-F]{130}", signature):
            self.send_json(400, {"error": "Invalid Ethereum signature format."})
            return

        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT code_verifier, nonce, link_user_id, expires_at
                FROM oauth_states
                WHERE state = ? AND provider = 'metamask'
                """,
                (nonce,),
            ).fetchone()
            conn.execute("DELETE FROM oauth_states WHERE state = ? AND provider = 'metamask'", (nonce,))
            conn.execute("COMMIT")

        if not row or int(row["expires_at"]) <= now:
            self.send_json(401, {"error": "Wallet challenge expired. Please sign again."})
            return

        addr_lower = str(row["code_verifier"])
        message = str(row["nonce"])
        link_uid = int(row["link_user_id"]) if row["link_user_id"] is not None else None

        if not verify_eth_signature(addr_lower, message, signature):
            self.send_json(401, {"error": "Ethereum signature verification failed."})
            return

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                outcome = resolve_external_identity(
                    conn,
                    provider="metamask",
                    provider_uid=addr_lower,
                    provider_label=short_eth_address(addr_lower),
                    suggested_hint=f"eth{addr_lower[2:8]}",
                    fallback_prefix="eth",
                    link_user_id=link_uid,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.send_external_auth_json(outcome)

    def handle_google_start(self, query: str) -> None:
        if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
            self.send_redirect("/?" + urlencode({"auth_error": "Google OAuth is not configured on this server."}))
            return
        qs = parse_qs(query)
        mode = (qs.get("mode") or ["login"])[0]
        cur = self.current_user()
        link_uid = cur["id"] if (mode == "link" and cur) else None
        if mode == "link" and not cur:
            self.send_redirect("/?" + urlencode({"auth_error": "Sign in before linking Google."}))
            return

        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(48)
        challenge = pkce_s256(verifier)
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO oauth_states (state, provider, code_verifier, nonce, link_user_id, created_at, expires_at)
                VALUES (?, 'google', ?, NULL, ?, ?, ?)
                """,
                (state, verifier, link_uid, now, now + OAUTH_STATE_TTL_SECS),
            )
        redirect_uri = f"{self.public_origin()}/api/auth/google/callback"
        params = urlencode({
            "client_id": GOOGLE_CLIENT_ID,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "prompt": "select_account",
        })
        self.send_redirect(f"https://accounts.google.com/o/oauth2/v2/auth?{params}")

    def handle_google_callback(self, query: str) -> None:
        if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
            self.send_redirect("/?" + urlencode({"auth_error": "Google OAuth is not configured."}))
            return
        qs = parse_qs(query)
        if qs.get("error"):
            self.send_redirect("/?" + urlencode({"auth_error": "Google sign-in was cancelled."}))
            return
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        if not code or not state:
            self.send_redirect("/?" + urlencode({"auth_error": "Missing Google authorization parameters."}))
            return

        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT code_verifier, link_user_id, expires_at FROM oauth_states WHERE state = ? AND provider = 'google'",
                (state,),
            ).fetchone()
            conn.execute("DELETE FROM oauth_states WHERE state = ? AND provider = 'google'", (state,))
            conn.execute("COMMIT")

        if not row or int(row["expires_at"]) <= now:
            self.send_redirect("/?" + urlencode({"auth_error": "Google sign-in state expired. Try again."}))
            return

        verifier = str(row["code_verifier"] or "")
        link_uid = int(row["link_user_id"]) if row["link_user_id"] is not None else None
        redirect_uri = f"{self.public_origin()}/api/auth/google/callback"

        try:
            tok = http_json_request(
                "https://oauth2.googleapis.com/token",
                form_data={
                    "client_id": GOOGLE_CLIENT_ID,
                    "client_secret": GOOGLE_CLIENT_SECRET,
                    "code": code,
                    "code_verifier": verifier,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                },
            )
            access_token = str(tok.get("access_token") or "")
            if not access_token:
                raise ValueError("Missing access token")
            profile = http_json_request(
                "https://openidconnect.googleapis.com/v1/userinfo",
                headers={"Authorization": f"Bearer {access_token}"},
            )
        except Exception:
            self.send_redirect("/?" + urlencode({"auth_error": "Failed to verify Google account."}))
            return

        sub = str(profile.get("sub") or "").strip()
        if not sub:
            self.send_redirect("/?" + urlencode({"auth_error": "Google profile missing user identifier."}))
            return
        email = str(profile.get("email") or "").strip()
        name = str(profile.get("name") or "").strip()
        label = email or name or f"google:{sub[:8]}"
        hint = (email.split("@", 1)[0] if email else name) or f"g{sub[:7]}"

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                outcome = resolve_external_identity(
                    conn,
                    provider="google",
                    provider_uid=sub,
                    provider_label=label[:64],
                    suggested_hint=hint,
                    fallback_prefix="g",
                    link_user_id=link_uid,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.redirect_external_auth(outcome)

    def handle_github_start(self, query: str) -> None:
        if not GITHUB_CLIENT_ID or not GITHUB_CLIENT_SECRET:
            self.send_redirect("/?" + urlencode({"auth_error": "GitHub OAuth is not configured on this server."}))
            return
        qs = parse_qs(query)
        mode = (qs.get("mode") or ["login"])[0]
        cur = self.current_user()
        link_uid = cur["id"] if (mode == "link" and cur) else None
        if mode == "link" and not cur:
            self.send_redirect("/?" + urlencode({"auth_error": "Sign in before linking GitHub."}))
            return

        state = secrets.token_urlsafe(32)
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO oauth_states (state, provider, code_verifier, nonce, link_user_id, created_at, expires_at)
                VALUES (?, 'github', NULL, NULL, ?, ?, ?)
                """,
                (state, link_uid, now, now + OAUTH_STATE_TTL_SECS),
            )
        redirect_uri = f"{self.public_origin()}/api/auth/github/callback"
        params = urlencode({
            "client_id": GITHUB_CLIENT_ID,
            "redirect_uri": redirect_uri,
            "scope": "read:user",
            "state": state,
        })
        self.send_redirect(f"https://github.com/login/oauth/authorize?{params}")

    def handle_github_callback(self, query: str) -> None:
        if not GITHUB_CLIENT_ID or not GITHUB_CLIENT_SECRET:
            self.send_redirect("/?" + urlencode({"auth_error": "GitHub OAuth is not configured."}))
            return
        qs = parse_qs(query)
        if qs.get("error"):
            self.send_redirect("/?" + urlencode({"auth_error": "GitHub sign-in was cancelled."}))
            return
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        if not code or not state:
            self.send_redirect("/?" + urlencode({"auth_error": "Missing GitHub authorization parameters."}))
            return

        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT link_user_id, expires_at FROM oauth_states WHERE state = ? AND provider = 'github'",
                (state,),
            ).fetchone()
            conn.execute("DELETE FROM oauth_states WHERE state = ? AND provider = 'github'", (state,))
            conn.execute("COMMIT")

        if not row or int(row["expires_at"]) <= now:
            self.send_redirect("/?" + urlencode({"auth_error": "GitHub sign-in state expired. Try again."}))
            return

        link_uid = int(row["link_user_id"]) if row["link_user_id"] is not None else None
        redirect_uri = f"{self.public_origin()}/api/auth/github/callback"

        try:
            tok = http_json_request(
                "https://github.com/login/oauth/access_token",
                form_data={
                    "client_id": GITHUB_CLIENT_ID,
                    "client_secret": GITHUB_CLIENT_SECRET,
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
            )
            access_token = str(tok.get("access_token") or "")
            if not access_token:
                raise ValueError("Missing access token")
            profile = http_json_request(
                "https://api.github.com/user",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/vnd.github+json",
                },
            )
        except Exception:
            self.send_redirect("/?" + urlencode({"auth_error": "Failed to verify GitHub account."}))
            return

        gh_id = str(profile.get("id") or "").strip()
        if not gh_id.isdigit():
            self.send_redirect("/?" + urlencode({"auth_error": "GitHub profile missing user id."}))
            return
        gh_login = str(profile.get("login") or "").strip()
        label = f"@{gh_login}" if gh_login else f"gh:{gh_id}"

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                outcome = resolve_external_identity(
                    conn,
                    provider="github",
                    provider_uid=gh_id,
                    provider_label=label[:64],
                    suggested_hint=gh_login or f"gh{gh_id}",
                    fallback_prefix="gh",
                    link_user_id=link_uid,
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.redirect_external_auth(outcome)

    def _finish_telegram_auth(self, data: dict, mode: str) -> tuple:
        ok, err = verify_telegram_payload(data)
        if not ok:
            return ("error", 401, err)

        cur = self.current_user()
        link_uid = cur["id"] if (mode == "link" and cur) else None
        if mode == "link" and not cur:
            return ("error", 401, "Sign in before linking Telegram.")

        recv_hash = str(data["hash"]).strip().lower()
        tg_id = str(int(data["id"]))
        tg_user = str(data.get("username") or "").strip()
        tg_first = str(data.get("first_name") or "").strip()
        label = f"@{tg_user}" if tg_user else (tg_first or f"tg:{tg_id}")
        hint = tg_user or tg_first or f"tg{tg_id}"
        replay_key = f"tg_used:{recv_hash}"
        now = int(time.time())

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
                try:
                    conn.execute(
                        """
                        INSERT INTO oauth_states (state, provider, code_verifier, nonce, link_user_id, created_at, expires_at)
                        VALUES (?, 'telegram', NULL, NULL, NULL, ?, ?)
                        """,
                        (replay_key, now, now + 360),
                    )
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    return ("error", 401, "This Telegram login token was already used.")
                outcome = resolve_external_identity(
                    conn,
                    provider="telegram",
                    provider_uid=tg_id,
                    provider_label=label[:64],
                    suggested_hint=hint,
                    fallback_prefix="tg",
                    link_user_id=link_uid,
                )
                conn.execute("COMMIT")
                return outcome
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def handle_telegram_verify(self) -> None:
        if not check_rate_limit(f"tg:{self.client_ip()}", 20, 300.0):
            self.send_json(429, {"error": "Too many Telegram login attempts."})
            return
        body = self.read_json()
        if body is None:
            return
        data = body.get("data")
        if not isinstance(data, dict):
            self.send_json(400, {"error": "Missing Telegram auth data."})
            return
        mode = str(body.get("mode", "login"))
        outcome = self._finish_telegram_auth(data, mode)
        self.send_external_auth_json(outcome)

    def handle_telegram_callback(self, query: str) -> None:
        qs = parse_qs(query)
        data = {k: vals[0] for k, vals in qs.items() if vals and k in (*TG_ALLOWED_FIELDS, "hash")}
        mode = (qs.get("mode") or ["login"])[0]
        outcome = self._finish_telegram_auth(data, mode)
        self.redirect_external_auth(outcome)

    def handle_oauth_complete(self) -> None:
        if not check_rate_limit(f"oauth_fin:{self.client_ip()}", 20, 300.0):
            self.send_json(429, {"error": "Too many attempts. Wait a minute."})
            return
        body = self.read_json()
        if body is None:
            return
        login = str(body.get("login", "")).strip()
        if not LOGIN_RE.fullmatch(login) or not re.search(r"[A-Za-z]", login):
            self.send_json(400, {"error": "Login must be 4-12 English letters/digits (at least one letter)."})
            return

        pending_tok = self.get_cookie_value(OAUTH_PENDING_COOKIE)
        if not pending_tok:
            self.send_json(401, {"error": "OAuth session expired. Please sign in again."})
            return

        pth = hash_token(pending_tok)
        login_lower = login.lower()
        now = int(time.time())
        session_tok = secrets.token_urlsafe(32)
        sth = hash_token(session_tok)

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute(
                    """
                    SELECT provider, provider_uid, provider_label, expires_at
                    FROM oauth_pending
                    WHERE token_hash = ?
                    """,
                    (pth,),
                ).fetchone()
                if not prow or int(prow["expires_at"]) <= now:
                    conn.execute("DELETE FROM oauth_pending WHERE token_hash = ?", (pth,))
                    conn.execute("COMMIT")
                    self.send_json(401, {"error": "OAuth session expired. Please sign in again."})
                    return

                try:
                    cur = conn.execute(
                        """
                        INSERT INTO users (login, login_lower, password_hash, created_at)
                        VALUES (?, ?, '', ?)
                        """,
                        (login, login_lower, now),
                    )
                    uid = int(cur.lastrowid)
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "This login is already taken."})
                    return

                try:
                    conn.execute(
                        """
                        INSERT INTO user_identities (user_id, provider, provider_uid, provider_label, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (uid, prow["provider"], prow["provider_uid"], prow["provider_label"], now),
                    )
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "This external account is already registered."})
                    return

                conn.execute("DELETE FROM oauth_pending WHERE token_hash = ?", (pth,))
                conn.execute(
                    "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (sth, uid, now, now + SESSION_TTL_SECS),
                )
                identities = get_user_identities(conn, uid)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        user = {
            "id": uid,
            "login": login,
            "elo": 1500.0,
            "wins": 0,
            "losses": 0,
            "is_admin": is_admin_login(login_lower),
        }
        self.send_json(
            201,
            {"authenticated": True, "user": user, "identities": identities},
            extra_headers=[
                self.make_session_cookie(session_tok, SESSION_TTL_SECS),
                self.make_pending_cookie("", 0),
            ],
        )

    def handle_oauth_cancel(self) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        tok = self.get_cookie_value(OAUTH_PENDING_COOKIE)
        if tok:
            with DB_LOCK, connect() as conn:
                conn.execute("DELETE FROM oauth_pending WHERE token_hash = ?", (hash_token(tok),))
        self.send_json(200, {"ok": True}, extra_headers=[self.make_pending_cookie("", 0)])

    def handle_unlink(self, u: dict) -> None:
        body = self.read_json()
        if body is None:
            return
        provider = str(body.get("provider", "")).strip().lower()
        if provider not in VALID_PROVIDERS:
            self.send_json(400, {"error": "Unknown provider."})
            return

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                urow = conn.execute("SELECT password_hash FROM users WHERE id = ?", (u["id"],)).fetchone()
                has_pw = bool(urow and urow["password_hash"])
                ids = conn.execute(
                    "SELECT id, provider FROM user_identities WHERE user_id = ?",
                    (u["id"],),
                ).fetchall()
                remaining = [r for r in ids if str(r["provider"]) != provider]
                if not has_pw and len(remaining) == 0:
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "Cannot unlink your only sign-in method."})
                    return
                conn.execute(
                    "DELETE FROM user_identities WHERE user_id = ? AND provider = ?",
                    (u["id"], provider),
                )
                identities = get_user_identities(conn, u["id"])
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.send_json(200, {"ok": True, "identities": identities})

    def handle_state(self, u: dict) -> None:
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            ensure_three_slots(conn)
            identities = get_user_identities(conn, u["id"])
            up_rows = conn.execute(
                """
                SELECT id, slot, fighter0, fighter1, status, created_at, executes_at
                FROM fights
                WHERE status IN ('waiting', 'countdown', 'running')
                ORDER BY slot ASC
                """
            ).fetchall()
            fin_rows = conn.execute(
                """
                SELECT id, slot, fighter0, fighter1, winner, reason, duration, finished_at
                FROM fights
                WHERE status = 'finished'
                ORDER BY finished_at DESC, id DESC
                LIMIT 16
                """
            ).fetchall()

            all_ids = [int(r["id"]) for r in up_rows] + [int(r["id"]) for r in fin_rows]
            bet_counts: dict[int, list[int]] = {fid: [0, 0] for fid in all_ids}
            my_bets: dict[int, tuple[int, float | None]] = {}
            if all_ids:
                ph = ",".join("?" for _ in all_ids)
                for br in conn.execute(
                    f"SELECT fight_id, side, COUNT(*) AS cnt FROM bets WHERE fight_id IN ({ph}) GROUP BY fight_id, side",
                    all_ids,
                ).fetchall():
                    bet_counts[int(br["fight_id"])][int(br["side"])] = int(br["cnt"])
                for mr in conn.execute(
                    f"SELECT fight_id, side, elo_delta FROM bets WHERE user_id = ? AND fight_id IN ({ph})",
                    [u["id"], *all_ids],
                ).fetchall():
                    my_bets[int(mr["fight_id"])] = (
                        int(mr["side"]),
                        round(float(mr["elo_delta"]), 1) if mr["elo_delta"] is not None else None,
                    )

        upcoming = []
        for r in up_rows:
            fid = int(r["id"])
            n0, n1 = bet_counts[fid]
            o0, o1, _, _ = compute_odds(n0, n1)
            mb = my_bets.get(fid)
            upcoming.append({
                "id": fid,
                "slot": int(r["slot"]),
                "fighter0": {"id": r["fighter0"], "name": FIGHTER_NAME.get(r["fighter0"], r["fighter0"])},
                "fighter1": {"id": r["fighter1"], "name": FIGHTER_NAME.get(r["fighter1"], r["fighter1"])},
                "status": r["status"],
                "executes_at": r["executes_at"],
                "bets0": n0,
                "bets1": n1,
                "odds0": o0,
                "odds1": o1,
                "my_bet": mb[0] if mb else None,
            })

        recent = []
        for r in fin_rows:
            fid = int(r["id"])
            n0, n1 = bet_counts[fid]
            o0, o1, _, _ = compute_odds(n0, n1)
            mb = my_bets.get(fid)
            recent.append({
                "id": fid,
                "slot": int(r["slot"]),
                "fighter0": {"id": r["fighter0"], "name": FIGHTER_NAME.get(r["fighter0"], r["fighter0"])},
                "fighter1": {"id": r["fighter1"], "name": FIGHTER_NAME.get(r["fighter1"], r["fighter1"])},
                "winner": r["winner"],
                "reason": r["reason"],
                "duration": round(float(r["duration"] or 0.0), 1),
                "finished_at": r["finished_at"],
                "bets0": n0,
                "bets1": n1,
                "odds0": o0,
                "odds1": o1,
                "my_bet": mb[0] if mb else None,
                "my_elo_delta": mb[1] if mb else None,
            })

        payload = {
            "server_now": now,
            "countdown_secs": COUNTDOWN_SECS,
            "user": self.user_public_dict(u),
            "identities": identities,
            "providers": provider_config_dict(),
            "upcoming": upcoming,
            "recent": recent,
        }
        if u["is_admin"]:
            payload["catalog"] = [{"id": fid, "name": name} for fid, name in ALL_FIGHTERS]
        self.send_json(200, payload)

    def handle_place_bet(self, u: dict, fight_id: int) -> None:
        if not check_rate_limit(f"bet:{u['id']}", 30, 60.0):
            self.send_json(429, {"error": "Slow down."})
            return
        body = self.read_json()
        if body is None:
            return
        side = body.get("side")
        if side not in (0, 1):
            self.send_json(400, {"error": "Invalid bet side."})
            return

        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                fight = conn.execute(
                    "SELECT id, status, executes_at FROM fights WHERE id = ?",
                    (fight_id,),
                ).fetchone()
                if not fight:
                    conn.execute("ROLLBACK")
                    self.send_json(404, {"error": "Fight not found."})
                    return
                if fight["status"] not in ("waiting", "countdown"):
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "Betting is closed for this fight."})
                    return
                if fight["executes_at"] is not None and now >= int(fight["executes_at"]):
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "Betting countdown has ended."})
                    return

                try:
                    conn.execute(
                        "INSERT INTO bets (fight_id, user_id, side, created_at) VALUES (?, ?, ?, ?)",
                        (fight_id, u["id"], int(side), now),
                    )
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "You already placed a bet on this fight."})
                    return

                counts = conn.execute(
                    "SELECT side, COUNT(*) AS cnt FROM bets WHERE fight_id = ? GROUP BY side",
                    (fight_id,),
                ).fetchall()
                n0 = next((int(c["cnt"]) for c in counts if int(c["side"]) == 0), 0)
                n1 = next((int(c["cnt"]) for c in counts if int(c["side"]) == 1), 0)

                total = n0 + n1
                if total == 1 and fight["status"] == "waiting":
                    conn.execute(
                        "UPDATE fights SET status = 'countdown', executes_at = ? WHERE id = ?",
                        (now + SINGLE_BET_COUNTDOWN_SECS, fight_id),
                    )
                elif total >= 2:
                    cap_at = now + COUNTDOWN_SECS
                    prev_at = int(fight["executes_at"]) if fight["executes_at"] is not None else None
                    target_at = min(prev_at, cap_at) if prev_at is not None else cap_at
                    conn.execute(
                        "UPDATE fights SET status = 'countdown', executes_at = ? WHERE id = ?",
                        (target_at, fight_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self.handle_state(u)

    def handle_admin_set_pair(self, u: dict, fight_id: int) -> None:
        if not u["is_admin"]:
            self.send_json(403, {"error": "Forbidden"})
            return
        body = self.read_json()
        if body is None:
            return
        if body.get("randomize"):
            with DB_LOCK, connect() as conn:
                rows = conn.execute(
                    "SELECT id, fighter0, fighter1 FROM fights WHERE status IN ('waiting', 'countdown', 'running')"
                ).fetchall()
                avoid = {
                    (min(r["fighter0"], r["fighter1"]), max(r["fighter0"], r["fighter1"]))
                    for r in rows
                    if int(r["id"]) != fight_id
                }
            f0, f1 = pick_random_pair(avoid)
        else:
            f0 = str(body.get("fighter0", "")).strip()
            f1 = str(body.get("fighter1", "")).strip()
            if f0 not in FIGHTER_SET or f1 not in FIGHTER_SET or f0 == f1:
                self.send_json(400, {"error": "Choose two distinct valid fighters."})
                return

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                fight = conn.execute(
                    "SELECT id, status FROM fights WHERE id = ?",
                    (fight_id,),
                ).fetchone()
                if not fight:
                    conn.execute("ROLLBACK")
                    self.send_json(404, {"error": "Fight not found."})
                    return
                if fight["status"] not in ("waiting", "countdown"):
                    conn.execute("ROLLBACK")
                    self.send_json(409, {"error": "Cannot modify an active or finished fight."})
                    return
                conn.execute("DELETE FROM bets WHERE fight_id = ?", (fight_id,))
                conn.execute(
                    "UPDATE fights SET fighter0 = ?, fighter1 = ?, status = 'waiting', executes_at = NULL WHERE id = ?",
                    (f0, f1, fight_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self.handle_state(u)

    def handle_leaderboard(self, u: dict) -> None:
        with DB_LOCK, connect() as conn:
            rows = conn.execute(
                """
                SELECT id, login, elo, wins, losses
                FROM users
                ORDER BY elo DESC, wins DESC, id ASC
                LIMIT 100
                """
            ).fetchall()
        players = []
        for idx, r in enumerate(rows, start=1):
            w = int(r["wins"])
            l = int(r["losses"])
            tot = w + l
            players.append({
                "rank": idx,
                "login": str(r["login"]),
                "elo": round(float(r["elo"]), 1),
                "wins": w,
                "losses": l,
                "win_rate": round((w / tot) * 100.0, 1) if tot > 0 else 0.0,
                "is_me": int(r["id"]) == u["id"],
            })
        self.send_json(200, {"players": players})

    def handle_get_replay(self, fight_id: int) -> None:
        with DB_LOCK, connect() as conn:
            row = conn.execute(
                "SELECT status, replay_gz FROM fights WHERE id = ?",
                (fight_id,),
            ).fetchone()
        if not row or row["status"] != "finished" or not row["replay_gz"]:
            self.send_json(404, {"error": "Replay unavailable"})
            return
        self.send_bytes(
            200,
            bytes(row["replay_gz"]),
            "application/octet-stream",
            extra_headers=[
                ("Content-Encoding", "gzip"),
                ("Cache-Control", "private, max-age=3600"),
            ],
        )

    def lab_unit_dict(self, r: sqlite3.Row) -> dict:
        fid = str(r["fighter_id"])
        meta = LAB_FIGHTER_MAP.get(fid, {"id": fid, "name": FIGHTER_NAME.get(fid, fid), "mass": "", "hinges_label": "Hinges"})
        dna = clamp_dna(json.loads(r["dna_json"]))
        return {
            "id": int(r["id"]),
            "fighter_id": fid,
            "fighter": meta,
            "name": str(r["name"]),
            "dna": dna,
            "dna_code": encode_dna_code(fid, dna),
            "current_streak": int(r["current_streak"]),
            "best_streak": int(r["best_streak"]),
            "created_at": int(r["created_at"]),
            "updated_at": int(r["updated_at"]),
        }

    def lab_counts(self, conn: sqlite3.Connection, user_id: int) -> dict[str, int]:
        counts = {fid: 0 for fid in LAB_FIGHTER_IDS}
        for r in conn.execute(
            "SELECT fighter_id, COUNT(*) AS cnt FROM lab_units WHERE user_id = ? GROUP BY fighter_id",
            (user_id,),
        ).fetchall():
            fid = str(r["fighter_id"])
            if fid in counts:
                counts[fid] = int(r["cnt"])
        return counts

    def handle_lab_state(self, u: dict) -> None:
        with DB_LOCK, connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lab_units WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                (u["id"],),
            ).fetchall()
            counts = self.lab_counts(conn, u["id"])
        self.send_json(
            200,
            {
                "user": self.user_public_dict(u),
                "catalog": LAB_FIGHTERS,
                "dna_dim": DNA_DIM,
                "dna_budget": DNA_BUDGET,
                "dna_axes": DNA_AXES,
                "max_per_fighter": MAX_UNITS_PER_FIGHTER,
                "counts": counts,
                "units": [self.lab_unit_dict(r) for r in rows],
            },
        )

    def handle_lab_create_unit(self, u: dict) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        body = self.read_json()
        if body is None:
            return
        fid = str(body.get("fighter_id", "")).strip()
        if fid not in LAB_FIGHTER_SET:
            self.send_json(400, {"error": "Unknown lab furniture type."})
            return
        raw_name = str(body.get("name", "")).strip()[:28]
        zero_dna = [0.0] * DNA_DIM
        code = encode_dna_code(fid, zero_dna)
        now = int(time.time())

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM lab_units WHERE user_id = ? AND fighter_id = ?",
                        (u["id"], fid),
                    ).fetchone()[0]
                )
                if cnt >= MAX_UNITS_PER_FIGHTER:
                    conn.execute("ROLLBACK")
                    self.send_json(
                        409,
                        {"error": f"Maximum {MAX_UNITS_PER_FIGHTER} units allowed for {LAB_FIGHTER_MAP[fid]['name']}."},
                    )
                    return
                name = raw_name or f"{LAB_FIGHTER_MAP[fid]['name']} {cnt + 1:02d}"
                cur = conn.execute(
                    """
                    INSERT INTO lab_units (user_id, fighter_id, name, dna_json, dna_code, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (u["id"], fid, name, json.dumps(zero_dna), code, now, now),
                )
                uid_row = int(cur.lastrowid)
                row = conn.execute("SELECT * FROM lab_units WHERE id = ?", (uid_row,)).fetchone()
                counts = self.lab_counts(conn, u["id"])
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self.send_json(201, {"unit": self.lab_unit_dict(row), "counts": counts})

    def handle_lab_update_unit(self, u: dict, unit_id: int) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        body = self.read_json()
        if body is None:
            return
        now = int(time.time())
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM lab_units WHERE id = ? AND user_id = ?",
                    (unit_id, u["id"]),
                ).fetchone()
                if not row:
                    conn.execute("ROLLBACK")
                    self.send_json(404, {"error": "Specimen not found."})
                    return
                fid = str(row["fighter_id"])
                dna = clamp_dna(body["dna"]) if "dna" in body else json.loads(row["dna_json"])
                name = str(body.get("name", row["name"])).strip()[:28] or str(row["name"])
                code = encode_dna_code(fid, dna)
                conn.execute(
                    "UPDATE lab_units SET name = ?, dna_json = ?, dna_code = ?, updated_at = ? WHERE id = ?",
                    (name, json.dumps(dna), code, now, unit_id),
                )
                updated = conn.execute("SELECT * FROM lab_units WHERE id = ?", (unit_id,)).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        self.send_json(200, {"unit": self.lab_unit_dict(updated)})

    def handle_lab_delete_unit(self, u: dict, unit_id: int) -> None:
        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "DELETE FROM lab_units WHERE id = ? AND user_id = ?",
                    (unit_id, u["id"]),
                )
                if cur.rowcount == 0:
                    conn.execute("ROLLBACK")
                    self.send_json(404, {"error": "Specimen not found."})
                    return
                counts = self.lab_counts(conn, u["id"])
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self.send_json(200, {"ok": True, "counts": counts})

    def handle_lab_fight(self, u: dict, unit_id: int) -> None:
        if self.headers.get("X-Requested-With") != "TableRoyale":
            self.send_json(403, {"error": "Missing CSRF header"})
            return
        if not check_rate_limit(f"lab_fight:{u['id']}", 40, 60.0):
            self.send_json(429, {"error": "Slow down."})
            return

        with DB_LOCK, connect() as conn:
            row = conn.execute(
                "SELECT * FROM lab_units WHERE id = ? AND user_id = ?",
                (unit_id, u["id"]),
            ).fetchone()
        if not row:
            self.send_json(404, {"error": "Specimen not found."})
            return

        unit_fid = str(row["fighter_id"])
        unit_dna = clamp_dna(json.loads(row["dna_json"]))
        opp_fid = secrets.choice(LAB_FIGHTER_IDS)
        opp_dna = sample_budgeted_dna()
        opp_dna_code = encode_dna_code(opp_fid, opp_dna)
        seed = secrets.randbits(63)

        dna0_csv = ",".join(f"{v:.3f}" for v in unit_dna)
        dna1_csv = ",".join(f"{v:.3f}" for v in opp_dna)

        with tempfile.NamedTemporaryFile(suffix=".trrep", delete=False) as tf:
            tmp_path = tf.name
        try:
            cmd = [
                RUNNER_BIN,
                unit_fid,
                opp_fid,
                str(seed),
                tmp_path,
                "--dna0",
                dna0_csv,
                "--dna1",
                dna1_csv,
            ]
            if os.path.isfile(DNA_POLICY_PATH):
                cmd.extend(["--policy", DNA_POLICY_PATH])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode != 0:
                self.send_json(500, {"error": f"Fight simulation failed ({proc.returncode})"})
                return
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            with open(tmp_path, "rb") as f:
                replay_gz = gzip.compress(f.read(), compresslevel=6)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        winner = summary.get("winner")
        won = winner == 0
        lost = winner == 1
        now = int(time.time())

        with DB_LOCK, connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_row = conn.execute(
                    "SELECT * FROM lab_units WHERE id = ? AND user_id = ?",
                    (unit_id, u["id"]),
                ).fetchone()
                if not cur_row:
                    conn.execute("ROLLBACK")
                    self.send_json(404, {"error": "Specimen not found."})
                    return
                prev_cur = int(cur_row["current_streak"])
                prev_best = int(cur_row["best_streak"])
                if won:
                    new_cur = prev_cur + 1
                    new_best = max(prev_best, new_cur)
                elif lost:
                    new_cur = 0
                    new_best = prev_best
                else:
                    new_cur = prev_cur
                    new_best = prev_best
                conn.execute(
                    "UPDATE lab_units SET current_streak = ?, best_streak = ?, updated_at = ? WHERE id = ?",
                    (new_cur, new_best, now, unit_id),
                )
                updated = conn.execute("SELECT * FROM lab_units WHERE id = ?", (unit_id,)).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        token = secrets.token_urlsafe(18)
        with LAB_REPLAY_LOCK:
            LAB_REPLAYS[token] = (u["id"], replay_gz)
            while len(LAB_REPLAYS) > MAX_LAB_REPLAYS:
                LAB_REPLAYS.popitem(last=False)

        self.send_json(
            200,
            {
                "unit": self.lab_unit_dict(updated),
                "opponent": {
                    "fighter_id": opp_fid,
                    "fighter": LAB_FIGHTER_MAP[opp_fid],
                    "dna": opp_dna,
                    "dna_code": opp_dna_code,
                },
                "result": {
                    "winner": winner,
                    "won": won,
                    "reason": str(summary.get("reason") or "FINISH"),
                    "duration": round(float(summary.get("duration") or 0.0), 1),
                    "seed": int(summary.get("seed") or seed),
                },
                "streak": {
                    "current": new_cur,
                    "best": new_best,
                    "is_new_best": bool(won and new_cur > prev_best),
                },
                "replay_url": f"/api/lab/replays/{token}",
            },
        )

    def handle_lab_replay(self, u: dict, token: str) -> None:
        with LAB_REPLAY_LOCK:
            item = LAB_REPLAYS.get(token)
        if not item or item[0] != u["id"]:
            self.send_json(404, {"error": "Replay unavailable"})
            return
        self.send_bytes(
            200,
            item[1],
            "application/octet-stream",
            extra_headers=[
                ("Content-Encoding", "gzip"),
                ("Cache-Control", "private, max-age=300"),
            ],
        )

    def handle_get_asset(self, u: dict, kind: str, fid: str, ext: str) -> None:
        if fid not in FIGHTER_SET:
            self.send_json(404, {"error": "Not found"})
            return
        with DB_LOCK, connect() as conn:
            portraits_allowed, models_allowed = get_allowed_assets(conn, u["is_admin"])

        if kind == "portrait" and ext == "webp":
            if fid not in portraits_allowed and fid not in LAB_FIGHTER_SET:
                self.send_json(403, {"error": "Asset not active"})
                return
            path = os.path.join(ASSETS_DIR, "portraits", f"{fid}.webp")
            ctype = "image/webp"
        elif kind == "fighter" and ext == "glb":
            if fid not in models_allowed and fid not in LAB_FIGHTER_SET:
                self.send_json(403, {"error": "Model not unlocked"})
                return
            path = os.path.join(ASSETS_DIR, "fighters", fid, "model.glb")
            ctype = "model/gltf-binary"
        elif kind == "banner" and ext == "jpg":
            if fid not in models_allowed and fid not in LAB_FIGHTER_SET:
                self.send_json(403, {"error": "Banner not unlocked"})
                return
            path = os.path.join(ASSETS_DIR, "banners", f"{fid}.jpg")
            ctype = "image/jpeg"
        else:
            self.send_json(404, {"error": "Not found"})
            return

        if not os.path.isfile(path):
            self.send_json(404, {"error": "Asset missing"})
            return
        with open(path, "rb") as f:
            data = f.read()
        self.send_bytes(200, data, ctype, extra_headers=[("Cache-Control", "private, max-age=3600")])


def main() -> None:
    init_db()
    t = threading.Thread(target=executor_loop, daemon=True)
    t.start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    p = provider_config_dict()
    enabled_p = ",".join(k for k in ("metamask", "google", "github", "telegram") if p[k])
    print(
        f"Table Royale secure betting API listening on 127.0.0.1:{PORT} "
        f"(db={DB_PATH}, admin_configured={bool(ADMIN_USERNAME)}, countdown={COUNTDOWN_SECS}s, providers={enabled_p})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
