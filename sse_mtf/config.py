"""全局配置、默认指标参数、多周期定义与标的代码映射"""
import os
from typing import Dict, Any

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "sse_mtf.db")
CSV_CACHE_DIR = os.path.join(DATA_DIR, "sse_mtf_csv")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CSV_CACHE_DIR, exist_ok=True)

TIMEFRAMES = ["1M", "1W", "1D", "120m", "60m", "30m", "15m", "5m"]
TF_LABELS = {
    "1M": "月线 (1M)",
    "1W": "周线 (1W)",
    "1D": "日线 (1D)",
    "120m": "120分钟",
    "60m": "60分钟",
    "30m": "30分钟",
    "15m": "15分钟",
    "5m": "5分钟",
}

SUPPORTED_SYMBOLS: Dict[str, Dict[str, str]] = {
    "000001.SH": {"name": "上证指数", "sina": "sh000001", "qt": "sh000001", "kind": "index"},
    "399001.SZ": {"name": "深证成指", "sina": "sz399001", "qt": "sz399001", "kind": "index"},
    "399006.SZ": {"name": "创业板指", "sina": "sz399006", "qt": "sz399006", "kind": "index"},
    "000300.SH": {"name": "沪深300", "sina": "sh000300", "qt": "sh000300", "kind": "index"},
    "000852.SH": {"name": "中证1000", "sina": "sh000852", "qt": "sh000852", "kind": "index"},
    "510300.SH": {"name": "沪深300ETF", "sina": "sh510300", "qt": "sh510300", "kind": "etf"},
    "510050.SH": {"name": "上证50ETF", "sina": "sh510050", "qt": "sh510050", "kind": "etf"},
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "macd_stable_fast": 12,
    "macd_stable_slow": 26,
    "macd_stable_signal": 9,
    "macd_fast_fast": 6,
    "macd_fast_slow": 13,
    "macd_fast_signal": 5,
    "boll_period": 20,
    "boll_std": 2.0,
    "atr_period": 14,
    "zero_high_atr": 0.60,
    "zero_near_atr": 0.18,
    "bbw_lookback": 120,
    "bbw_squeeze_pct": 25.0,
    "box_lookback": 50,
    "resonance_tol_pct": 0.30,
    "gap_shock_pct": 1.50,
    "vol_surge_ratio": 1.50,
    "api_base": "",
    "api_key": "",
    "model_name": "deepseek-chat",
    "webhook_type": "feishu",
    "webhook_url": "",
    "webhook_enabled": False,
}


def resolve_symbol_info(symbol: str) -> Dict[str, str]:
    s = str(symbol or "000001.SH").strip().upper()
    if s in SUPPORTED_SYMBOLS:
        info = dict(SUPPORTED_SYMBOLS[s])
        info["symbol"] = s
        return info
    # 允许扩展任意 A 股指数/ETF 代码（如 sh000688 / 588000.SH / 000001）
    raw = s.replace(".SH", "").replace(".SZ", "")
    if raw.startswith(("SH", "SZ")):
        sina = raw.lower()
        code6 = raw[2:]
        canon = f"{code6}.{raw[:2]}"
    else:
        code6 = raw[:6]
        is_sz = code6.startswith(("399", "159", "00", "30"))
        suf = "SZ" if is_sz else "SH"
        sina = f"{suf.lower()}{code6}"
        canon = f"{code6}.{suf}"
    kind = "etf" if code6.startswith(("51", "56", "58", "15")) else "index"
    return {"symbol": canon, "name": canon, "sina": sina, "qt": sina, "kind": kind}
