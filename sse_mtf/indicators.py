"""技术指标计算模块：双参数 MACD、BOLL(含带宽分位与斜率)、ATR、MA5、缠论包含与分型、量能结构"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    c = pd.to_numeric(close, errors="coerce").astype(float)
    ema_f = c.ewm(span=max(1, int(fast)), adjust=False).mean()
    ema_s = c.ewm(span=max(2, int(slow)), adjust=False).mean()
    dif = ema_f - ema_s
    dea = dif.ewm(span=max(1, int(signal)), adjust=False).mean()
    hist = 2.0 * (dif - dea)
    return pd.DataFrame({"dif": dif, "dea": dea, "hist": hist}, index=c.index)


def calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    h = pd.to_numeric(high, errors="coerce").astype(float)
    l = pd.to_numeric(low, errors="coerce").astype(float)
    c = pd.to_numeric(close, errors="coerce").astype(float)
    prev_c = c.shift(1)
    tr = pd.concat([
        (h - l).abs(),
        (h - prev_c).abs(),
        (l - prev_c).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / max(1, int(period)), adjust=False).mean()


def calc_boll(
    close: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
    bbw_lookback: int = 120,
) -> Dict[str, Any]:
    c = pd.to_numeric(close, errors="coerce").astype(float)
    n = max(5, int(period))
    mid = c.rolling(n, min_periods=min(n, 5)).mean()
    std = c.rolling(n, min_periods=min(n, 5)).std(ddof=0)
    upper = mid + float(std_mult) * std
    lower = mid - float(std_mult) * std
    bbw = (upper - lower) / mid.replace(0, np.nan)

    # 近 120 根 K 线 BBW 历史分位数 (0-100)
    bbw_valid = bbw.dropna()
    bbw_pct_rank = 50.0
    if len(bbw_valid) >= 5:
        tail = bbw_valid.tail(max(20, int(bbw_lookback)))
        cur_bbw = float(tail.iloc[-1])
        bbw_pct_rank = round(float((tail <= cur_bbw).mean() * 100.0), 1)

    mid_v = mid.dropna()
    up_v = upper.dropna()
    lo_v = lower.dropna()
    mid_slope = float(mid_v.iloc[-1] - mid_v.iloc[-2]) if len(mid_v) >= 2 else 0.0
    mid_slope_pct = round(mid_slope / float(mid_v.iloc[-2]) * 100.0, 3) if len(mid_v) >= 2 and mid_v.iloc[-2] > 0 else 0.0
    upper_slope = float(up_v.iloc[-1] - up_v.iloc[-2]) if len(up_v) >= 2 else 0.0
    lower_slope = float(lo_v.iloc[-1] - lo_v.iloc[-2]) if len(lo_v) >= 2 else 0.0
    bbw_slope = float(bbw_valid.iloc[-1] - bbw_valid.iloc[-2]) if len(bbw_valid) >= 2 else 0.0

    # 3根线性斜率推演未来 1-3 根动态轨位
    slope_mid_3 = float((mid_v.iloc[-1] - mid_v.iloc[-4]) / 3.0) if len(mid_v) >= 4 else mid_slope
    slope_up_3 = float((up_v.iloc[-1] - up_v.iloc[-4]) / 3.0) if len(up_v) >= 4 else upper_slope
    slope_lo_3 = float((lo_v.iloc[-1] - lo_v.iloc[-4]) / 3.0) if len(lo_v) >= 4 else lower_slope

    cur_mid = float(mid_v.iloc[-1]) if len(mid_v) else float(c.iloc[-1])
    cur_up = float(up_v.iloc[-1]) if len(up_v) else float(c.iloc[-1])
    cur_lo = float(lo_v.iloc[-1]) if len(lo_v) else float(c.iloc[-1])

    proj = []
    for k in (1, 2, 3):
        proj.append({
            "step": k,
            "mid": round(cur_mid + slope_mid_3 * k, 2),
            "upper": round(cur_up + slope_up_3 * k, 2),
            "lower": round(cur_lo + slope_lo_3 * k, 2),
        })

    return {
        "upper": upper,
        "mid": mid,
        "lower": lower,
        "bbw": bbw,
        "bbw_pct_rank": bbw_pct_rank,
        "cur_mid": round(cur_mid, 2),
        "cur_upper": round(cur_up, 2),
        "cur_lower": round(cur_lo, 2),
        "cur_bbw_pct": round(float(bbw_valid.iloc[-1] * 100.0), 2) if len(bbw_valid) else 0.0,
        "mid_slope": round(mid_slope, 2),
        "mid_slope_pct": mid_slope_pct,
        "upper_slope": round(upper_slope, 2),
        "lower_slope": round(lower_slope, 2),
        "bbw_slope": round(bbw_slope, 5),
        "projections": proj,
    }


def detect_chanlun_fractals(df: pd.DataFrame) -> Dict[str, Any]:
    """缠论标准 K 线包含处理 + 顶分型/底分型识别"""
    if df is None or len(df) < 5:
        return {"merged_len": 0, "latest_fractal": "无", "fractals": []}

    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    dts = df["dt_str"].astype(str).tolist() if "dt_str" in df.columns else [str(i) for i in range(len(df))]

    merged: List[Dict[str, Any]] = []
    direction = 1  # 1 向上包含取高高, -1 向下包含取低低
    for i in range(len(highs)):
        h, l, t = float(highs[i]), float(lows[i]), dts[i]
        if not merged:
            merged.append({"idx": i, "dt": t, "high": h, "low": l})
            continue
        prev = merged[-1]
        is_incl = (h <= prev["high"] and l >= prev["low"]) or (h >= prev["high"] and l <= prev["low"])
        if is_incl:
            if len(merged) >= 2:
                prev2 = merged[-2]
                direction = 1 if prev["high"] >= prev2["high"] else -1
            if direction >= 0:
                new_h = max(prev["high"], h)
                new_l = max(prev["low"], l)
                pick_idx = i if h >= prev["high"] else prev["idx"]
            else:
                new_h = min(prev["high"], h)
                new_l = min(prev["low"], l)
                pick_idx = i if l <= prev["low"] else prev["idx"]
            merged[-1] = {"idx": pick_idx, "dt": dts[pick_idx], "high": new_h, "low": new_l}
        else:
            direction = 1 if h > prev["high"] else -1
            merged.append({"idx": i, "dt": t, "high": h, "low": l})

    fractals: List[Dict[str, Any]] = []
    for k in range(1, len(merged) - 1):
        a, b, c = merged[k - 1], merged[k], merged[k + 1]
        if b["high"] > a["high"] and b["high"] > c["high"] and b["low"] > a["low"] and b["low"] > c["low"]:
            fractals.append({"type": "顶分型", "idx": b["idx"], "dt": b["dt"], "price": round(b["high"], 2)})
        elif b["low"] < a["low"] and b["low"] < c["low"] and b["high"] < a["high"] and b["high"] < c["high"]:
            fractals.append({"type": "底分型", "idx": b["idx"], "dt": b["dt"], "price": round(b["low"], 2)})

    latest = fractals[-1] if fractals else None
    latest_str = f"{latest['type']}({latest['dt'][-5:] if len(latest['dt']) > 10 else latest['dt']} @ {latest['price']})" if latest else "无"
    return {
        "merged_len": len(merged),
        "latest": latest,
        "latest_fractal": latest_str,
        "fractals": fractals[-10:],
    }


def calc_volume_metrics(df: pd.DataFrame, df_120m: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """计算 20 周期相对量比、以及最近日内上下午成交对比（上午放量+下午缩量回踩检测）"""
    vols = pd.to_numeric(df["volume"], errors="coerce").astype(float)
    ma20 = vols.rolling(20, min_periods=5).mean()
    vol_ratio = 1.0
    if len(vols) >= 2 and pd.notna(ma20.iloc[-1]) and float(ma20.iloc[-1]) > 0:
        # 使用前20均值避免当日未放完全污染分母
        base = float(ma20.iloc[-2]) if len(ma20) >= 2 and pd.notna(ma20.iloc[-2]) and ma20.iloc[-2] > 0 else float(ma20.iloc[-1])
        if base > 0:
            vol_ratio = round(float(vols.iloc[-1]) / base, 2)

    ampm = {"available": False, "label": "无日内上下午拆分"}
    if df_120m is not None and len(df_120m) >= 2:
        d120 = df_120m.copy()
        d120["d_day"] = d120["dt_str"].astype(str).str.slice(0, 10)
        last_day = d120["d_day"].iloc[-1]
        sub = d120[d120["d_day"] == last_day]
        if len(sub) == 2:
            am = sub.iloc[0]
            pm = sub.iloc[1]
            am_val = float(am["amount"] or am["volume"] or 0.0)
            pm_val = float(pm["amount"] or pm["volume"] or 0.0)
            if am_val > 0 and pm_val > 0:
                pm_am_ratio = round(pm_val / am_val, 2)
                am_ret = round((float(am["close"]) / float(am["open"]) - 1.0) * 100.0, 2) if am["open"] > 0 else 0.0
                pm_ret = round((float(pm["close"]) / float(pm["open"]) - 1.0) * 100.0, 2) if pm["open"] > 0 else 0.0
                benign_wash = bool(am_ret > 0.05 and pm_ret <= 0.0 and pm_ret >= -0.45 and pm_am_ratio <= 0.85)
                ampm = {
                    "available": True,
                    "date": last_day,
                    "pm_am_ratio": pm_am_ratio,
                    "am_ret_pct": am_ret,
                    "pm_ret_pct": pm_ret,
                    "benign_wash": benign_wash,
                    "label": (
                        f"上午放量拉升+下午缩量回踩(午比{pm_am_ratio}x·良性洗盘)"
                        if benign_wash
                        else f"下午/上午量能比 {pm_am_ratio}x (早{am_ret:+.2f}% / 午{pm_ret:+.2f}%)"
                    ),
                }
    return {"vol_ratio": vol_ratio, "ampm": ampm}
