"""SQLite 持久化层：设置、K 线缓存、交易日历缓存与每日 16:00 盘后报告存档"""
import json
import sqlite3
import threading
import datetime as dt
from typing import Any, Dict, List, Optional

from .config import DB_PATH, DEFAULT_SETTINGS

_DB_LOCK = threading.Lock()


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=15.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    return con


def init_db() -> None:
    with _DB_LOCK:
        con = _conn()
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kline_cache (
                    symbol TEXT NOT NULL,
                    tf TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, tf)
                );
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    report_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    report_md TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reports_sym_date
                    ON reports(symbol, trade_date, report_type);
                CREATE TABLE IF NOT EXISTS trade_calendar (
                    trade_date TEXT PRIMARY KEY
                );
                """
            )
            con.commit()
        finally:
            con.close()


init_db()


def _now_str() -> str:
    return (dt.datetime.utcnow() + dt.timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S")


def get_settings() -> Dict[str, Any]:
    out = dict(DEFAULT_SETTINGS)
    with _DB_LOCK:
        con = _conn()
        try:
            rows = con.execute("SELECT key, value FROM settings").fetchall()
            for r in rows:
                k = r["key"]
                if k in out:
                    try:
                        out[k] = json.loads(r["value"])
                    except Exception:
                        out[k] = r["value"]
        finally:
            con.close()
    return out


def save_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    cur = get_settings()
    now = _now_str()
    for k, default_v in DEFAULT_SETTINGS.items():
        if k not in patch:
            continue
        v = patch[k]
        if isinstance(default_v, bool):
            cur[k] = bool(v)
        elif isinstance(default_v, int):
            try:
                cur[k] = max(1, int(v))
            except Exception:
                pass
        elif isinstance(default_v, float):
            try:
                cur[k] = float(v)
            except Exception:
                pass
        else:
            cur[k] = "" if v is None else str(v).strip()

    with _DB_LOCK:
        con = _conn()
        try:
            for k, v in cur.items():
                con.execute(
                    "INSERT INTO settings(key, value, updated_at) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (k, json.dumps(v, ensure_ascii=False), now),
                )
            con.commit()
        finally:
            con.close()
    return cur


def save_kline_cache(symbol: str, tf: str, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    now = _now_str()
    payload = json.dumps(records, ensure_ascii=False)
    with _DB_LOCK:
        con = _conn()
        try:
            con.execute(
                "INSERT INTO kline_cache(symbol, tf, payload, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(symbol, tf) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (symbol, tf, payload, now),
            )
            con.commit()
        finally:
            con.close()


def load_kline_cache(symbol: str, tf: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        con = _conn()
        try:
            row = con.execute(
                "SELECT payload, updated_at FROM kline_cache WHERE symbol=? AND tf=?",
                (symbol, tf),
            ).fetchone()
            if not row:
                return None
            return {"records": json.loads(row["payload"]), "updated_at": row["updated_at"]}
        except Exception:
            return None
        finally:
            con.close()


def save_trade_calendar(dates: List[str]) -> None:
    if not dates:
        return
    with _DB_LOCK:
        con = _conn()
        try:
            con.executemany(
                "INSERT OR IGNORE INTO trade_calendar(trade_date) VALUES(?)",
                [(str(d)[:10],) for d in dates if d],
            )
            con.commit()
        finally:
            con.close()


def has_trade_date(date_str: str) -> Optional[bool]:
    ds = str(date_str)[:10]
    with _DB_LOCK:
        con = _conn()
        try:
            cnt = con.execute("SELECT COUNT(*) AS c FROM trade_calendar").fetchone()["c"]
            if cnt == 0:
                return None
            # 检查本地日历是否覆盖该年份（避免年末过旧导致误判）
            yr = ds[:4]
            yr_cnt = con.execute(
                "SELECT COUNT(*) AS c FROM trade_calendar WHERE trade_date LIKE ?",
                (f"{yr}-%",),
            ).fetchone()["c"]
            if yr_cnt == 0:
                return None
            hit = con.execute(
                "SELECT 1 FROM trade_calendar WHERE trade_date=?", (ds,)
            ).fetchone()
            return bool(hit)
        finally:
            con.close()


def save_report(
    trade_date: str,
    symbol: str,
    report_type: str,
    source: str,
    summary: Dict[str, Any],
    report_md: str,
) -> int:
    now = _now_str()
    ds = str(trade_date)[:10]
    with _DB_LOCK:
        con = _conn()
        try:
            cur = con.execute(
                "INSERT INTO reports(trade_date, symbol, report_type, source, summary_json, report_md, created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (ds, symbol, report_type, source, json.dumps(summary, ensure_ascii=False), report_md, now),
            )
            con.commit()
            return int(cur.lastrowid)
        finally:
            con.close()


def has_daily_report(trade_date: str, symbol: str = "000001.SH") -> bool:
    ds = str(trade_date)[:10]
    with _DB_LOCK:
        con = _conn()
        try:
            row = con.execute(
                "SELECT 1 FROM reports WHERE symbol=? AND trade_date=? AND report_type='daily_1600' LIMIT 1",
                (symbol, ds),
            ).fetchone()
            return bool(row)
        finally:
            con.close()


def list_reports(symbol: str = "000001.SH", limit: int = 60) -> List[Dict[str, Any]]:
    with _DB_LOCK:
        con = _conn()
        try:
            rows = con.execute(
                "SELECT id, trade_date, symbol, report_type, source, created_at "
                "FROM reports WHERE symbol=? ORDER BY trade_date DESC, id DESC LIMIT ?",
                (symbol, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()


def get_report_by_id(report_id: int) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        con = _conn()
        try:
            row = con.execute("SELECT * FROM reports WHERE id=?", (int(report_id),)).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["summary"] = json.loads(d.pop("summary_json", "{}"))
            except Exception:
                d["summary"] = {}
            return d
        finally:
            con.close()


def get_latest_report(symbol: str = "000001.SH", trade_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        con = _conn()
        try:
            if trade_date:
                row = con.execute(
                    "SELECT * FROM reports WHERE symbol=? AND trade_date=? "
                    "ORDER BY CASE WHEN report_type='daily_1600' THEN 0 ELSE 1 END, id DESC LIMIT 1",
                    (symbol, str(trade_date)[:10]),
                ).fetchone()
            else:
                row = con.execute(
                    "SELECT * FROM reports WHERE symbol=? ORDER BY trade_date DESC, id DESC LIMIT 1",
                    (symbol,),
                ).fetchone()
            if not row:
                return None
            d = dict(row)
            try:
                d["summary"] = json.loads(d.pop("summary_json", "{}"))
            except Exception:
                d["summary"] = {}
            return d
        finally:
            con.close()
