"""核心状态机与联动规则引擎：零轴分级、BOLL开口资格、双参数MACD背离与反常试金石、多维共振与支撑衰减"""
import datetime as dt
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .config import DEFAULT_SETTINGS, TF_LABELS, TIMEFRAMES
from . import data_feed, indicators, storage


def classify_zero_axis_state(
    dif_s: float,
    dea_s: float,
    atr: float,
    close: float,
    high_thr: float = 0.60,
    near_thr: float = 0.18,
) -> Dict[str, Any]:
    """用 DIF/ATR(14) 归一化判定零轴状态（消除指数点位量纲影响）"""
    scale = max(float(atr or 0.0), float(close or 1.0) * 0.005, 1e-6)
    ndif = float(dif_s) / scale
    ndea = float(dea_s) / scale
    pct_dif = round(float(dif_s) / max(float(close or 1.0), 1e-6) * 100.0, 3)

    if ndif > high_thr and ndea > high_thr * 0.70:
        state, color = "水上高位", "green"
    elif ndif > near_thr and ndea >= -0.05:
        state, color = "水上贴近零轴", "yellow"
    elif abs(ndif) <= near_thr and abs(ndea) <= near_thr * 1.25:
        state, color = "零轴缠绕", "gray"
    elif ndif < -high_thr * 0.55 and ndea < -high_thr * 0.40:
        state, color = "水下深度空头", "red"
    elif ndif < 0 or ndea < 0:
        state, color = "水下弱势/修复", "orange"
    else:
        state, color = "水上贴近零轴", "yellow"

    return {
        "zero_state": state,
        "zero_color": color,
        "norm_dif_atr": round(ndif, 2),
        "norm_dea_atr": round(ndea, 2),
        "norm_dif_pct": pct_dif,
    }


def detect_single_bottom_divergence(
    close: pd.Series,
    low: pd.Series,
    hist: pd.Series,
    mid: pd.Series,
) -> Dict[str, Any]:
    """绿柱分堆法单底背离（过滤<2根杂波），精确计算强弱度、连续背离次数与是否该强不强"""
    n = len(close)
    if n < 15:
        return {"status": "无", "ratio": None, "consec_count": 0, "weak_fail": False, "marker": None}

    h_arr = pd.to_numeric(hist, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    c_arr = pd.to_numeric(close, errors="coerce").to_numpy(dtype=float)
    l_arr = pd.to_numeric(low, errors="coerce").to_numpy(dtype=float)
    m_arr = pd.to_numeric(mid, errors="coerce").to_numpy(dtype=float)

    heaps: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        if h_arr[i] < 0:
            start = i
            while i < n and h_arr[i] < 0:
                i += 1
            end = i - 1
            if (end - start + 1) >= 2:
                seg_h = h_arr[start : end + 1]
                min_h_idx = start + int(np.argmin(seg_h))
                seg_l = l_arr[start : end + 1]
                min_l_idx = start + int(np.argmin(seg_l))
                heaps.append({
                    "start": start,
                    "end": end,
                    "min_hist": float(np.min(seg_h)),
                    "min_hist_abs": float(abs(np.min(seg_h))),
                    "min_low": float(np.min(seg_l)),
                    "min_close": float(np.min(c_arr[start : end + 1])),
                    "idx": min_l_idx,
                    "hist_idx": min_h_idx,
                })
        else:
            i += 1

    if len(heaps) < 2:
        return {"status": "无", "ratio": None, "consec_count": 0, "weak_fail": False, "marker": None}

    # 仅在最新一根处于绿柱堆内，或刚结束绿柱堆 8 根 K 线以内评估当前结构
    latest_heap = heaps[-1]
    if (n - 1 - latest_heap["end"]) > 10:
        return {"status": "无", "ratio": None, "consec_count": 0, "weak_fail": False, "marker": None}

    prev_heap = heaps[-2]
    ratio = round(latest_heap["min_hist_abs"] / max(prev_heap["min_hist_abs"], 1e-8), 3)
    price_lower_or_eq = latest_heap["min_low"] <= prev_heap["min_low"] * 1.003

    # 统计连续递减单底背离次数
    consec = 0
    for k in range(len(heaps) - 1, 0, -1):
        cur_h, prv_h = heaps[k], heaps[k - 1]
        if cur_h["min_low"] <= prv_h["min_low"] * 1.003 and (cur_h["min_hist_abs"] / max(prv_h["min_hist_abs"], 1e-8)) < 0.98:
            consec += 1
        else:
            break

    if price_lower_or_eq:
        if ratio < 0.85:
            status = "强单底背离"
        elif ratio < 0.98:
            status = "弱单底背离"
        else:
            status = "背离失效"
    else:
        status = "无"

    # 该强不强（极弱）：出现单底背离后 5 根 K 线内未摸到本级别中轨就掉头向下创新低/走弱
    weak_fail = False
    if status in ("强单底背离", "弱单底背离"):
        check_start = latest_heap["idx"]
        check_end = min(n, check_start + 6)
        touched_mid = any(
            pd.notna(m_arr[j]) and c_arr[j] >= m_arr[j] * 0.9985
            for j in range(check_start, check_end)
        )
        bars_since = (n - 1) - check_start
        if (not touched_mid) and bars_since >= 3 and c_arr[-1] < c_arr[-2] and c_arr[-1] <= latest_heap["min_close"] * 1.004:
            weak_fail = True

    marker = None
    if status in ("强单底背离", "弱单底背离"):
        marker = {"idx": latest_heap["idx"], "price": round(latest_heap["min_low"], 2), "label": status}

    return {
        "status": status,
        "ratio": ratio,
        "consec_count": consec,
        "weak_fail": weak_fail,
        "target_mid": round(float(m_arr[-1]), 2) if pd.notna(m_arr[-1]) else None,
        "marker": marker,
    }


def detect_double_bottom_divergence(
    low: pd.Series,
    dif: pd.Series,
    dea: pd.Series,
) -> Dict[str, Any]:
    """快慢线峰谷法双底背离：识别水下两次价格回踩/新低，而 DIF/DEA 谷底明显抬高"""
    n = len(low)
    if n < 20:
        return {"成立": False, "label": "无", "marker": None}
    l_arr = pd.to_numeric(low, errors="coerce").to_numpy(dtype=float)
    d_arr = pd.to_numeric(dif, errors="coerce").to_numpy(dtype=float)
    e_arr = pd.to_numeric(dea, errors="coerce").to_numpy(dtype=float)

    troughs: List[Dict[str, Any]] = []
    win = 3
    for i in range(win, n - 1):
        seg_l = l_arr[max(0, i - win) : min(n, i + win + 1)]
        if l_arr[i] <= np.min(seg_l) and (l_arr[i] < l_arr[i - 1] or l_arr[i] < l_arr[i + 1]) and d_arr[i] < 0:
            if troughs and (i - troughs[-1]["idx"]) <= 4:
                if l_arr[i] < troughs[-1]["low"]:
                    troughs[-1] = {"idx": i, "low": float(l_arr[i]), "dif": float(d_arr[i]), "dea": float(e_arr[i])}
            else:
                troughs.append({"idx": i, "low": float(l_arr[i]), "dif": float(d_arr[i]), "dea": float(e_arr[i])})

    if len(troughs) < 2:
        return {"成立": False, "label": "无", "marker": None}

    t1, t2 = troughs[-2], troughs[-1]
    if (n - 1 - t2["idx"]) > 15 or (t2["idx"] - t1["idx"]) < 5:
        return {"成立": False, "label": "无", "marker": None}

    price_ok = t2["low"] <= t1["low"] * 1.005
    dif_shallower = t2["dif"] > t1["dif"] * 0.85
    dea_shallower = t2["dea"] >= t1["dea"] * 0.90
    if price_ok and dif_shallower and dea_shallower:
        return {
            "成立": True,
            "label": "双底背离成立(具备有效站上中轨并向高一级传导资格)",
            "marker": {"idx": t2["idx"], "price": round(t2["low"], 2), "label": "双底背离"},
        }
    return {"成立": False, "label": "无", "marker": None}


def detect_top_divergence(
    close: pd.Series,
    high: pd.Series,
    hist: pd.Series,
    dif: pd.Series,
) -> Dict[str, Any]:
    """红柱分堆法顶背离：识别价格新高/持平但红柱最大高度或 DIF 峰值明显萎缩"""
    h_arr = pd.to_numeric(hist, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hi_arr = pd.to_numeric(high, errors="coerce").to_numpy(dtype=float)
    d_arr = pd.to_numeric(dif, errors="coerce").to_numpy(dtype=float)

    heaps: List[Dict[str, Any]] = []
    n = len(h_arr)
    i = 0
    while i < n:
        if h_arr[i] > 0:
            j = i
            while j < n and h_arr[j] > 0:
                j += 1
            if (j - i) >= 2:
                seg_h = h_arr[i:j]
                seg_hi = hi_arr[i:j]
                seg_d = d_arr[i:j]
                pk_idx = i + int(np.argmax(seg_hi))
                heaps.append({
                    "start": i,
                    "end": j - 1,
                    "idx": pk_idx,
                    "max_red": float(np.max(seg_h)),
                    "max_high": float(np.max(seg_hi)),
                    "max_dif": float(np.max(seg_d)),
                })
            i = j
        else:
            i += 1

    if len(heaps) < 2:
        return {"active": False, "ratio": None, "label": "无", "marker": None}

    prev_h, cur_h = heaps[-2], heaps[-1]
    if (n - 1 - cur_h["end"]) > 10 or (cur_h["start"] - prev_h["end"]) > 45:
        return {"active": False, "ratio": None, "label": "无", "marker": None}

    ratio = round(cur_h["max_red"] / max(prev_h["max_red"], 1e-8), 3)
    price_high_ok = cur_h["max_high"] >= prev_h["max_high"] * 0.998
    dif_shrink = (prev_h["max_dif"] > 0) and (cur_h["max_dif"] < prev_h["max_dif"] * 0.92)
    active = bool(price_high_ok and (ratio < 0.85 or dif_shrink))
    if not active:
        return {"active": False, "ratio": ratio, "label": "无", "marker": None}

    return {
        "active": True,
        "ratio": ratio,
        "label": "顶背离",
        "marker": {"idx": cur_h["idx"], "price": round(cur_h["max_high"], 2), "label": "⚠顶背离"},
    }


def detect_box_and_resonance(
    df: pd.DataFrame,
    boll_res: Dict[str, Any],
    lookback: int = 50,
    tol_pct: float = 0.30,
) -> Dict[str, Any]:
    """震荡箱体上下沿识别 + 动态 BOLL 轨多维共振位 + 同支撑测试衰减计数"""
    sub = df.tail(max(25, int(lookback))).reset_index(drop=True)
    if len(sub) < 15:
        return {
            "box_low": None, "box_high": None, "in_safety_cushion": False,
            "resonances": [], "support_tests": 0, "support_decay": "无",
        }
    highs = pd.to_numeric(sub["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(sub["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(sub["close"], errors="coerce").to_numpy(dtype=float)
    cur_c = float(closes[-1])

    # 用近 40-50 根 K 线分位数与局部极值拟合震荡箱体上下沿（过滤单针毛刺）
    p_hi = float(np.percentile(highs, 92))
    p_lo = float(np.percentile(lows, 8))
    box_high = round(float(np.max(highs[highs <= p_hi * 1.005])) if np.any(highs <= p_hi * 1.005) else p_hi, 2)
    box_low = round(float(np.min(lows[lows >= p_lo * 0.995])) if np.any(lows >= p_lo * 0.995) else p_lo, 2)
    if box_high <= box_low:
        box_high = round(float(np.max(highs)), 2)
        box_low = round(float(np.min(lows)), 2)

    span = max(box_high - box_low, 1e-6)
    pos_ratio = (cur_c - box_low) / span
    in_safety_cushion = bool(pos_ratio <= 0.30)

    # 提取局部显著高低点，检测与动态 BOLL 轨位的共振 (< 0.3%)
    pivots: List[Tuple[str, float]] = [("箱体上沿", box_high), ("箱体下沿", box_low)]
    for i in range(2, len(sub) - 2):
        if highs[i] == np.max(highs[i - 2 : i + 3]):
            pivots.append(("前高", round(float(highs[i]), 2)))
        if lows[i] == np.min(lows[i - 2 : i + 3]):
            pivots.append(("前低", round(float(lows[i]), 2)))

    resonances: List[Dict[str, Any]] = []
    bands = [
        ("布林上轨", boll_res["cur_upper"], "pressure"),
        ("布林中轨", boll_res["cur_mid"], "pressure" if cur_c < boll_res["cur_mid"] else "support"),
        ("布林下轨", boll_res["cur_lower"], "support"),
    ]
    seen_b = set()
    for bname, bpx, bkind in bands:
        if not bpx or bpx <= 0:
            continue
        for pname, ppx in pivots:
            diff_pct = abs(bpx - ppx) / bpx * 100.0
            if diff_pct <= tol_pct and bname not in seen_b:
                seen_b.add(bname)
                resonances.append({
                    "band": bname,
                    "band_price": bpx,
                    "ref": pname,
                    "ref_price": ppx,
                    "kind": bkind,
                    "label": f"{bname}({bpx}) 与 {pname}({ppx}) 共振{'压力' if bkind=='pressure' else '支撑'}",
                })

    # 支撑测试衰减统计：只有价格有效脱离主支撑 (>=0.8% 或连续3根未触及) 后再次回踩才计为新增 1 次试探
    main_sup = max(box_low, boll_res["cur_lower"]) if cur_c < boll_res["cur_mid"] else boll_res["cur_mid"]
    test_count = 0
    in_touch = False
    bars_away = 3
    max_away_since_touch = main_sup * 1.01
    last_tested = -10
    for i in range(max(0, len(sub) - 35), len(sub)):
        near_sup = abs(lows[i] - main_sup) / max(main_sup, 1e-6) * 100.0 <= 0.45
        broke_bounce = (lows[i] <= main_sup * 1.003) and (closes[i] >= main_sup * 0.996)
        touched = bool(near_sup or broke_bounce)
        if touched:
            departed = (bars_away >= 3) or (max_away_since_touch >= main_sup * 1.008)
            if (not in_touch) and departed:
                test_count += 1
                last_tested = i
            in_touch = True
            bars_away = 0
            max_away_since_touch = main_sup
        else:
            in_touch = False
            if closes[i] >= main_sup * 1.005 or lows[i] >= main_sup * 1.005:
                bars_away += 1
            max_away_since_touch = max(max_away_since_touch, highs[i], closes[i])
    # 若曾显著拉离主支撑 > 2.2%，重置为新轮测试
    if last_tested >= 0 and last_tested < len(sub) - 1:
        max_away = float(np.max(closes[last_tested:]))
        if (max_away - main_sup) / max(main_sup, 1e-6) * 100.0 >= 2.2 and test_count > 1:
            test_count = 1

    if test_count >= 3:
        decay_str = "多次试探(易击穿·下移看大周期)"
        decay_color = "orange"
    elif test_count == 2:
        decay_str = "第2次试探(警惕衰减)"
        decay_color = "orange"
    elif test_count == 1:
        decay_str = "首次回踩(支撑有效)"
        decay_color = "green"
    else:
        decay_str = "未直接触碰支撑"
        decay_color = "gray"

    return {
        "box_low": box_low,
        "box_high": box_high,
        "box_pos_pct": round(pos_ratio * 100.0, 1),
        "in_safety_cushion": in_safety_cushion,
        "near_box_top": bool(pos_ratio >= 0.80),
        "resonances": resonances,
        "support_tests": test_count,
        "support_decay": decay_str,
        "support_decay_color": decay_color,
    }


def _zero_axis_countdown(dif: pd.Series, dea: pd.Series) -> str:
    d_v = pd.to_numeric(dif, errors="coerce").dropna()
    e_v = pd.to_numeric(dea, errors="coerce").dropna()
    if len(d_v) < 4:
        return "-"
    cur_d = float(d_v.iloc[-1])
    cur_e = float(e_v.iloc[-1])
    slope_d = float((d_v.iloc[-1] - d_v.iloc[-4]) / 3.0)
    slope_e = float((e_v.iloc[-1] - e_v.iloc[-4]) / 3.0)
    if abs(cur_d) <= 1e-6:
        return "已贴零轴(防变盘)"
    # 水上回落看下水，水下上行看上水；过滤 >10 根的远期噪音
    if cur_d > 0 and slope_d < -1e-5:
        bars = max(1, int(round(abs(cur_d / slope_d))))
        if bars > 10:
            return "远离零轴(暂安全)"
        if bars <= 5:
            return f"约{bars}根触零(防变盘)"
        return f"约{bars}根回落触零"
    if cur_d < 0 and slope_d > 1e-5:
        bars = max(1, int(round(abs(cur_d / slope_d))))
        if bars > 10:
            return "距零轴尚远"
        if bars <= 5:
            return f"约{bars}根上穿触零(临近)"
        return f"约{bars}根上穿触零"
    if cur_d > 0 and slope_d >= 0:
        return "远离零轴(水上走高)"
    if cur_d < 0 and slope_d <= 0:
        if cur_e < 0 and slope_e <= 0:
            return "水下发散"
        return "水下走弱"
    return "横盘贴轴"


def _tag_priority(tag: Dict[str, Any]) -> Tuple[int, int]:
    txt = str(tag.get("text") or "")
    col = str(tag.get("color") or "gray")
    # 风险优先排序：1=高危风险/见顶/破位 > 2=防假突破/遇压临界 > 3=积极共振/背离/放量 > 4=其余
    high_risk = ("极弱", "高低肩M顶", "水下超涨", "下跌中继高危", "破位")
    mid_warn = ("强拉", "难有效站上", "逼近上沿缩量", "临界抵抗窗口", "变盘警戒", "弱单底背离")
    bull_sig = ("双底背离", "强单底背离", "空头衰竭", "空中加油", "放巨量", "次级中轨支撑激活")
    if any(k in txt for k in high_risk):
        p = 1
    elif any(k in txt for k in mid_warn):
        p = 2
    elif any(k in txt for k in bull_sig):
        p = 3
    else:
        p = 4
    c_rank = {"red": 0, "orange": 1, "yellow": 2, "green": 3, "cyan": 4}.get(col, 5)
    return (p, c_rank)


def _split_row_tags(row: Dict[str, Any]) -> None:
    tags = list(row.get("tags") or [])
    seen = set()
    uniq = []
    for t in tags:
        tx = str(t.get("text") or "").strip()
        if tx and tx not in seen:
            seen.add(tx)
            uniq.append(t)
    uniq.sort(key=_tag_priority)
    row["tags"] = uniq
    row["primary_tag"] = uniq[0] if uniq else None
    row["secondary_tags"] = uniq[1:] if len(uniq) > 1 else []


def _detect_m_top_and_refuel(df: pd.DataFrame, dif: pd.Series, boll_mid: pd.Series, zero_state: str) -> Dict[str, Any]:
    """检测水上高位回踩后的 空中加油 vs 高低肩M顶 分叉"""
    n = len(df)
    if n < 20 or zero_state not in ("水上高位", "水上贴近零轴"):
        return {"air_refuel": False, "m_top": False, "m_marker": None}

    h_arr = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    c_arr = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    d_arr = pd.to_numeric(dif, errors="coerce").to_numpy(dtype=float)
    m_arr = pd.to_numeric(boll_mid, errors="coerce").to_numpy(dtype=float)

    peaks: List[Dict[str, Any]] = []
    for i in range(3, n - 1):
        if h_arr[i] >= np.max(h_arr[max(0, i - 3) : min(n, i + 4)]) and (h_arr[i] > h_arr[i - 1] or h_arr[i] > h_arr[i + 1]):
            if peaks and (i - peaks[-1]["idx"]) <= 4:
                if h_arr[i] > peaks[-1]["high"]:
                    peaks[-1] = {"idx": i, "high": float(h_arr[i]), "dif": float(d_arr[i])}
            else:
                peaks.append({"idx": i, "high": float(h_arr[i]), "dif": float(d_arr[i])})

    air_refuel = False
    m_top = False
    m_marker = None
    if len(peaks) >= 2 and (n - 1 - peaks[-1]["idx"]) <= 10:
        p1, p2 = peaks[-2], peaks[-1]
        if (p2["idx"] - p1["idx"]) >= 5:
            # 空中加油：中途不破零轴且二次创高 + DIF 同步创高
            mid_min_dif = float(np.min(d_arr[p1["idx"] : p2["idx"] + 1]))
            if mid_min_dif >= -0.05 and p2["high"] > p1["high"] and p2["dif"] > p1["dif"]:
                air_refuel = True
            # 高低肩M顶：左高右低，且右肩无力略过或受压中轨附近
            elif p2["high"] < p1["high"] * 0.996 and p2["dif"] < p1["dif"] * 0.90:
                mid_val = float(m_arr[p2["idx"]]) if pd.notna(m_arr[p2["idx"]]) else c_arr[p2["idx"]]
                if p2["high"] <= mid_val * 1.015:
                    m_top = True
                    m_marker = {"idx": p2["idx"], "price": round(p2["high"], 2), "label": "高低肩M顶"}
    elif len(d_arr) >= 6:
        # 若近期刚刚创新高且处于水上高位
        if c_arr[-1] >= np.max(c_arr[-20:]) * 0.998 and d_arr[-1] >= np.max(d_arr[-20:]) * 0.98 and np.min(d_arr[-12:]) > 0:
            air_refuel = True

    return {"air_refuel": air_refuel, "m_top": m_top, "m_marker": m_marker}


def analyze_single_timeframe(
    tf: str,
    df: pd.DataFrame,
    params: Dict[str, Any],
    df_120m: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """对单个周期独立计算全部指标与状态机规则"""
    d = df.copy().reset_index(drop=True)
    if len(d) < 10:
        return {"tf": tf, "label": TF_LABELS.get(tf, tf), "empty": True}

    c = pd.to_numeric(d["close"], errors="coerce").astype(float)
    h = pd.to_numeric(d["high"], errors="coerce").astype(float)
    l = pd.to_numeric(d["low"], errors="coerce").astype(float)

    ms = indicators.calc_macd(c, params["macd_stable_fast"], params["macd_stable_slow"], params["macd_stable_signal"])
    mf = indicators.calc_macd(c, params["macd_fast_fast"], params["macd_fast_slow"], params["macd_fast_signal"])
    boll = indicators.calc_boll(c, params["boll_period"], params["boll_std"], params["bbw_lookback"])
    atr_s = indicators.calc_atr(h, l, c, params["atr_period"])
    ma5_s = c.rolling(5, min_periods=2).mean()
    vol_info = indicators.calc_volume_metrics(d, df_120m=df_120m if tf == "1D" else None)
    chanlun = indicators.detect_chanlun_fractals(d) if tf == "1D" else {"latest_fractal": "-", "fractals": []}

    cur_c = float(c.iloc[-1])
    prev_c = float(c.iloc[-2]) if len(c) >= 2 else cur_c
    pct = round((cur_c / prev_c - 1.0) * 100.0, 2) if prev_c > 0 else 0.0
    cur_atr = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else cur_c * 0.01
    cur_ma5 = round(float(ma5_s.iloc[-1]), 2) if pd.notna(ma5_s.iloc[-1]) else cur_c

    dif_s, dea_s, hist_s = float(ms["dif"].iloc[-1]), float(ms["dea"].iloc[-1]), float(ms["hist"].iloc[-1])
    dif_f, dea_f, hist_f = float(mf["dif"].iloc[-1]), float(mf["dea"].iloc[-1]), float(mf["hist"].iloc[-1])

    z_s = classify_zero_axis_state(dif_s, dea_s, cur_atr, cur_c, params["zero_high_atr"], params["zero_near_atr"])
    z_f = classify_zero_axis_state(dif_f, dea_f, cur_atr, cur_c, params["zero_high_atr"] * 0.85, params["zero_near_atr"] * 0.85)

    zero_state = z_s["zero_state"]
    bbw_pct_rank = boll["bbw_pct_rank"]
    mid_px = boll["cur_mid"]
    up_px = boll["cur_upper"]
    lo_px = boll["cur_lower"]
    above_mid = cur_c >= mid_px

    # 2. MACD 零轴高度 × 布林带开口资格耦合引擎
    if zero_state == "水上高位":
        boll_open_qual = "下轨强支撑 / 难向下开口"
        boll_open_color = "green"
    elif zero_state == "水上贴近零轴":
        boll_open_qual = "具备临时/微开口资格(变盘警戒)"
        boll_open_color = "yellow"
    elif zero_state == "水下深度空头" and bbw_pct_rank < float(params["bbw_squeeze_pct"]):
        boll_open_qual = "向下变盘/下跌中继高危预警(中轨强压制)"
        boll_open_color = "red"
    elif boll["bbw_slope"] > 0 and boll["lower_slope"] < 0 and not above_mid:
        boll_open_qual = "向下开口扩张中(偏空)"
        boll_open_color = "red"
    elif bbw_pct_rank < float(params["bbw_squeeze_pct"]):
        boll_open_qual = "布林缩口蓄势(待方向)"
        boll_open_color = "yellow"
    elif boll["bbw_slope"] > 0 and boll["upper_slope"] > 0 and above_mid:
        boll_open_qual = "向上开口扩张"
        boll_open_color = "green"
    else:
        boll_open_qual = "通道震荡走平"
        boll_open_color = "gray"

    # 3. 单底背离 & 双底背离 & 顶背离
    single_div = detect_single_bottom_divergence(c, l, ms["hist"], boll["mid"])
    double_div = detect_double_bottom_divergence(l, ms["dif"], ms["dea"])
    top_div = detect_top_divergence(c, h, ms["hist"], ms["dif"])

    # 4. 灵敏版 MACD 三大专项信号
    fast_signals: List[str] = []
    scale = max(cur_atr, cur_c * 0.005, 1e-6)
    fast_far_below = (dif_f / scale) < -0.35 and (dea_f / scale) < -0.25
    near_mid = abs(cur_c - mid_px) / max(mid_px, 1e-6) * 100.0 <= 0.45

    if (not double_div["成立"]) and fast_far_below and near_mid:
        fast_signals.append("突破阻拦(无双底+灵敏远离零轴·防假突破)")
    if (dif_s < 0 and dea_s < 0) and (dif_f > 0 and dea_f > 0):
        fast_signals.append("支撑先导(灵敏上水·次级中轨支撑激活)")
    if above_mid and dif_f < 0 and dea_f < 0:
        fast_signals.append("水下超涨·谨防回落")

    # 5. 反常强弱试金石
    abnormal_tags: List[Dict[str, str]] = []
    if single_div["weak_fail"]:
        abnormal_tags.append({"text": "极弱·防下跌中继", "color": "red"})

    # 无背离强拉（虚胖）：水下未做底背离，连续阳线拉过中轨但稳定版仍在水下
    no_div = (single_div["status"] in ("无", "背离失效")) and (not double_div["成立"])
    recent_up_bars = int((c.tail(4).diff() > 0).sum()) if len(c) >= 4 else 0
    prev_below_mid = bool(len(boll["mid"]) >= 4 and pd.notna(boll["mid"].iloc[-4]) and c.iloc[-4] < boll["mid"].iloc[-4])
    if (dif_s < 0 and dea_s < 0) and no_div and above_mid and prev_below_mid and recent_up_bars >= 2:
        abnormal_tags.append({"text": "强拉·快慢线未上水谨防重回中轨下", "color": "orange"})

    if single_div["status"] in ("强单底背离", "弱单底背离"):
        abnormal_tags.append({"text": f"{single_div['status']}(目标中轨{mid_px})", "color": "cyan" if "强" in single_div["status"] else "yellow"})
    if single_div["consec_count"] >= 2:
        abnormal_tags.append({"text": f"连续{single_div['consec_count']}次背离·空头衰竭", "color": "green"})
    if double_div["成立"]:
        abnormal_tags.append({"text": "双底背离成立", "color": "green"})

    # 6. 空中加油 vs 高低肩M顶
    pat = _detect_m_top_and_refuel(d, ms["dif"], boll["mid"], zero_state)
    if pat["air_refuel"]:
        abnormal_tags.append({"text": "空中加油(水上创新高)", "color": "green"})
    if pat["m_top"]:
        abnormal_tags.append({"text": "高低肩M顶·中轨支撑转压力", "color": "red"})
    if top_div["active"]:
        abnormal_tags.append({"text": "顶背离·防见顶回落", "color": "red"})

    # 7. 空间结构、共振、衰减与量能过滤
    box = detect_box_and_resonance(d, boll, params["box_lookback"], params["resonance_tol_pct"])
    countdown = _zero_axis_countdown(ms["dif"], ms["dea"])
    vr = vol_info["vol_ratio"]
    if vr >= float(params["vol_surge_ratio"]):
        abnormal_tags.append({"text": f"放巨量({vr}x)破技术压力", "color": "cyan"})
    elif box["near_box_top"] and vr < 0.90:
        abnormal_tags.append({"text": f"逼近上沿缩量({vr}x)·分歧待补量", "color": "yellow"})

    for fs in fast_signals:
        col = "red" if "超涨" in fs else "orange" if "阻拦" in fs else "cyan"
        abnormal_tags.append({"text": fs, "color": col})

    # 日线紧逼 MA5 状态
    ma5_bias = round((cur_c / max(cur_ma5, 1e-6) - 1.0) * 100.0, 2)
    ma5_state = "紧逼MA5上方" if 0 <= ma5_bias <= 0.6 else ("紧逼MA5下方" if -0.6 <= ma5_bias < 0 else ("正乖离偏大" if ma5_bias > 1.8 else ("负乖离偏大" if ma5_bias < -1.8 else "围绕MA5")))

    row_obj = {
        "tf": tf,
        "label": TF_LABELS.get(tf, tf),
        "empty": False,
        "bar_dt": str(d["dt_str"].iloc[-1]),
        "bar_count": len(d),
        "close": round(cur_c, 2),
        "pct": pct,
        "ma5": cur_ma5,
        "ma5_bias_pct": ma5_bias,
        "ma5_state": ma5_state,
        "atr": round(cur_atr, 2),
        "above_mid": above_mid,
        "macd_stable": {
            "dif": round(dif_s, 3), "dea": round(dea_s, 3), "hist": round(hist_s, 3),
            **z_s,
        },
        "macd_fast": {
            "dif": round(dif_f, 3), "dea": round(dea_f, 3), "hist": round(hist_f, 3),
            "zero_state": z_f["zero_state"], "zero_color": z_f["zero_color"],
            "signals": fast_signals,
        },
        "boll": {
            "upper": up_px, "mid": mid_px, "lower": lo_px,
            "bbw_pct": boll["cur_bbw_pct"],
            "bbw_pct_rank": bbw_pct_rank,
            "mid_slope": boll["mid_slope"],
            "mid_slope_pct": boll["mid_slope_pct"],
            "upper_slope": boll["upper_slope"],
            "lower_slope": boll["lower_slope"],
            "bbw_slope": boll["bbw_slope"],
            "open_qual": boll_open_qual,
            "open_color": boll_open_color,
            "projections": boll["projections"],
        },
        "zero_countdown": countdown,
        "single_div": single_div,
        "double_div": double_div,
        "top_div": top_div,
        "pattern": pat,
        "box": box,
        "volume": vol_info,
        "chanlun": chanlun,
        "tags": abnormal_tags,
    }
    _split_row_tags(row_obj)
    return row_obj


def build_thermometer(by_tf: Dict[str, Dict[str, Any]], strategic: Dict[str, Any]) -> List[Dict[str, str]]:
    """生成极简 3 级核心体温条：大方向(周线)、生命线(最高有效级别)、短线节奏(30m/60m)，全大白话无公式术语"""
    w = by_tf.get("1W") or {}
    w_zs = (w.get("macd_stable") or {}).get("zero_state", "")
    w_down_open = bool((strategic.get("weekly_switch") or {}).get("is_down_open"))
    if w_down_open:
        w_state, w_col = "周线仍处调整通道", "red"
        w_det = "中期尚未反转，当下统一按反弹节奏对待"
    elif w_zs == "水上高位":
        w_state, w_col = "中期趋势稳健偏强", "green"
        w_det = "周线站稳强势区，中期支撑扎实"
    elif w_zs in ("水上贴近零轴", "零轴缠绕"):
        w_state, w_col = "周线走平震荡整固", "yellow"
        w_det = "大方向偏震荡拉锯，重结构轻指数"
    else:
        w_state, w_col = "周线弱势修复中", "orange"
        w_det = "大级别仍在低位磨底，反弹空间受限"

    h_tf = str(strategic.get("highest_bull_tf") or "")
    if h_tf.startswith("无"):
        l_state, l_col = "中短线暂无明显支撑", "red"
        l_det = "中短周期全线偏弱，耐心等企稳信号再动手"
    else:
        hr = by_tf.get(h_tf) or {}
        h_zs = (hr.get("macd_stable") or {}).get("zero_state", "")
        h_mid = (hr.get("boll") or {}).get("mid") or "--"
        if h_zs == "水上高位" and hr.get("above_mid"):
            l_state, l_col = f"{h_tf} 强势护盘中", "green"
            l_det = f"不有效跌破关键位 {h_mid}，反弹行情未结束"
        elif h_zs == "水上贴近零轴":
            l_state, l_col = f"{h_tf} 处于临界保卫战", "yellow"
            l_det = f"正在考验中线支撑 {h_mid}，守住则强、破位转防守"
        else:
            l_state, l_col = f"{h_tf} 震荡整固", "yellow"
            l_det = f"关注关键支撑 {h_mid} 一带的承接力度"

    m60 = by_tf.get("60m") or {}
    m30 = by_tf.get("30m") or {}
    short_tags = []
    for sr in (m60, m30):
        pt = sr.get("primary_tag") or {}
        if pt.get("text"):
            short_tags.append((sr.get("tf"), pt))
    m60_zs = (m60.get("macd_stable") or {}).get("zero_state", "")
    m30_zs = (m30.get("macd_stable") or {}).get("zero_state", "")
    has_overbought = any("超涨" in t["text"] or "M顶" in t["text"] or "强拉" in t["text"] for _, t in short_tags)
    has_weak = any("极弱" in t["text"] or "下跌中继" in t["text"] for _, t in short_tags)
    has_div_ok = any("背离" in t["text"] or "加油" in t["text"] for _, t in short_tags)
    if has_weak or (m60_zs == "水下深度空头" and m30_zs == "水下深度空头"):
        s_state, s_col = "短线抛压仍重", "red"
        s_det = "30/60分钟动能偏弱，贸然抄底容易挨打"
    elif has_overbought:
        s_state, s_col = "短线急拉过快·防回踩", "orange"
        s_det = "短线已有透支或遇压苗头，只高抛不追涨"
    elif has_div_ok:
        s_state, s_col = "短线企稳现低吸窗口", "green"
        s_det = "空头力度衰竭或良性蓄势，等分时回踩承接可介入"
    elif m60.get("above_mid") and m30.get("above_mid"):
        s_state, s_col = "短线节奏温和偏强", "green"
        s_det = "短周期站稳均线支撑，关注量能能否持续配合"
    else:
        s_state, s_col = "短线拉锯震荡", "yellow"
        s_det = "上下空间都受限，多看少动等方向选出"

    return [
        {"role": "大方向（周线）", "state": w_state, "color": w_col, "detail": w_det},
        {"role": f"反弹生命线（{h_tf if not h_tf.startswith('无') else '日线/120m'}）", "state": l_state, "color": l_col, "detail": l_det},
        {"role": "短线节奏（30m / 60m）", "state": s_state, "color": s_col, "detail": s_det},
    ]


def build_referee_decision(
    by_tf: Dict[str, Dict[str, Any]],
    strategic: Dict[str, Any],
) -> Dict[str, Any]:
    """将 8 周期指标浓缩为通俗 5 档红绿灯裁判卡（无公式术语）"""
    cur_price = float(strategic.get("price") or 0.0)
    w_down_open = bool((strategic.get("weekly_switch") or {}).get("is_down_open"))
    h_tf = str(strategic.get("highest_bull_tf") or "")
    d1 = by_tf.get("1D") or {}
    m120 = by_tf.get("120m") or {}
    m60 = by_tf.get("60m") or {}
    m30 = by_tf.get("30m") or {}

    d1_zs = (d1.get("macd_stable") or {}).get("zero_state", "")
    m120_zs = (m120.get("macd_stable") or {}).get("zero_state", "")
    d1_box = d1.get("box") or {}
    m120_box = m120.get("box") or {}
    vr = float((d1.get("volume") or {}).get("vol_ratio") or 1.0)
    shrink_vol = vr < 0.90

    key_tfs = [d1, m120, m60, m30]
    all_tag_texts = []
    for kr in key_tfs:
        for tg in (kr.get("tags") or []):
            all_tag_texts.append(str(tg.get("text") or ""))
    joined_tags = " ".join(all_tag_texts)

    is_bear_break = (
        ("极弱" in joined_tags)
        or ("下跌中继高危" in joined_tags)
        or (d1_zs == "水下深度空头" and not d1.get("above_mid") and m120_zs == "水下深度空头")
        or (w_down_open and h_tf.startswith("无"))
    )
    has_overbought_or_warn = (
        ("水下超涨" in joined_tags)
        or ("高低肩M顶" in joined_tags)
        or ("强拉" in joined_tags)
        or any("防变盘" in str((kr.get("zero_countdown") or "")) for kr in (d1, m120, m60))
    )
    is_bull_main = (
        (not w_down_open)
        and d1_zs in ("水上高位", "水上贴近零轴")
        and bool(d1.get("above_mid"))
        and m120_zs in ("水上高位", "水上贴近零轴")
        and (not has_overbought_or_warn)
    )
    is_low_cushion = (
        (not is_bear_break)
        and (not has_overbought_or_warn)
        and (
            bool(d1_box.get("in_safety_cushion"))
            or bool(m120_box.get("in_safety_cushion"))
            or bool((d1.get("single_div") or {}).get("active"))
            or bool((d1.get("double_div") or {}).get("active"))
            or bool((m120.get("double_div") or {}).get("active"))
            or bool((m60.get("double_div") or {}).get("active"))
            or any("强单底背离" in s or "双底背离" in s or "空中加油" in s for s in all_tag_texts)
        )
    )

    # 提炼严格 2 组核心行动价位：1个有效支撑+止损底线，1个最近强压力
    sup_candidates = [
        s for s in (strategic.get("supports") or [])
        if s.get("price") and 0.94 * cur_price <= float(s["price"]) <= 1.002 * cur_price
    ] or (strategic.get("supports") or [])
    if sup_candidates:
        sup_best = sorted(
            sup_candidates,
            key=lambda x: (0 if x.get("resonant") else 1, 0 if x.get("tf") in ("1D", "120m") else 1, -float(x["price"])),
        )[0]
        sup_px = round(float(sup_best["price"]), 1)
    else:
        sup_px = round(cur_price * 0.985, 1)
    stop_line = round(sup_px * 0.994, 1)

    prs_candidates = [
        p for p in (strategic.get("pressures") or [])
        if p.get("price") and float(p["price"]) >= cur_price * 0.998
    ] or (strategic.get("pressures") or [])
    if prs_candidates:
        prs_best = sorted(
            prs_candidates,
            key=lambda x: (0 if x.get("resonant") else 1, 0 if x.get("tf") in ("1D", "120m", "60m") else 1, float(x["price"])),
        )[0]
        prs_px = round(float(prs_best["price"]), 1)
    else:
        prs_px = round(cur_price * 1.015, 1)

    nature_head = "当前周线大方向仍定性为反弹而非大反转，" if w_down_open else "当前中期趋势稳住未坏，"
    life_txt = f"以 {h_tf} 作为反弹生命线；" if not h_tf.startswith("无") else "中短周期暂失守防线；"

    if is_bear_break:
        tier, light, emoji = "red_bear", "red", "🔴"
        title = "空头破位 / 下跌中继"
        pos_cap_label, pos_cap_pct = "空仓或 ≤1 成", 10
        badge = f"{title}（{pos_cap_label} · 严禁接飞刀）"
        conclusion = f"{nature_head}{life_txt}短中线动能转弱且下方支撑乏力，现阶段保本第一，不要急着抄底接飞刀。"
        dos = [
            f"保持轻仓或空仓观望，耐心等待 {sup_px} 一带放量止跌信号",
            "手中弱势反弹仓位趁反抽果断减仓控风险",
        ]
        donts = [
            f"严禁在未止跌前提前抢反弹，跌破 {stop_line} 必须无条件撤退",
        ]
    elif has_overbought_or_warn:
        tier, light, emoji = "orange_warn", "orange", "🟠"
        title = "变盘警戒 / 水下超涨"
        pos_cap_label, pos_cap_pct = "≤2 成", 20
        badge = f"{title}（逢高减仓防守 · 仓位 {pos_cap_label}）"
        conclusion = f"{nature_head}短线偏离过快且出现高点承压或超涨信号，追高极易被埋，先防回落再看机会。"
        dos = [
            f"持仓靠近 {prs_px} 压力区逢高分批兑现，落袋为安",
            f"空仓者耐心等回踩 {sup_px} 缩量企稳后再考虑低吸",
        ]
        donts = [
            "严禁在情绪一致拉高时追涨接盘",
        ]
    elif is_bull_main:
        tier, light, emoji = "green_bull", "green", "🟢"
        title = "多头主升"
        pos_cap_label, pos_cap_pct = "6–8 成", 75
        badge = f"{title}（可积极做多 · 仓位 {pos_cap_label}）"
        conclusion = f"{nature_head}日线与120分钟节奏同步走强，只要回踩不破关键支撑，属于良性上攻窗口。"
        dos = [
            f"顺势持股待涨，盘中回踩 {sup_px} 不破可择机补仓主线核心",
            f"关注突破 {prs_px} 时量能是否持续放大",
        ]
        donts = [
            "避免频繁盘中乱换股，守好止损底线即可",
        ]
    elif is_low_cushion:
        tier, light, emoji = "green_low", "green", "🟢"
        title = "低位安全垫"
        pos_cap_label, pos_cap_pct = "4–6 成", 55
        badge = f"{title}（高性价比低吸区 · 仓位 {pos_cap_label}）"
        conclusion = f"{nature_head}{life_txt}目前位置接近箱体下沿且空头力度开始减弱，回踩具备较高盈亏比和安全垫。"
        dos = [
            f"聚焦 {sup_px} 支撑区附近分批低吸核心领涨方向",
            f"以 {stop_line} 作为防守底线，破位再止损纠错",
        ]
        donts = [
            f"拉高接近 {prs_px} 遇阻缩量时不追高，等回踩买点",
        ]
    else:
        tier, light, emoji = "yellow_range", "yellow", "🟡"
        title = "震荡观望 / 缩量遇压" if (shrink_vol or d1_box.get("near_box_top")) else "震荡整理 / 等方向"
        pos_cap_label, pos_cap_pct = "≤3 成", 30
        badge = f"{title}（只低吸不追高 · 仓位 {pos_cap_label}）"
        vol_hint = "成交偏缩且逼近压力区，" if shrink_vol else "多空仍在箱体内拉锯，"
        conclusion = f"{nature_head}{vol_hint}追高性价比极低，耐心等回踩支撑或放量突破后再加仓。"
        dos = [
            f"持仓冲高至 {prs_px} 附近可分批减仓做高抛",
            f"空仓耐心等待回踩 {sup_px} 企稳信号",
        ]
        donts = [
            "严禁在缩量遇压区盲目追买跟风股",
        ]

    return {
        "tier": tier,
        "light": light,
        "emoji": emoji,
        "title": title,
        "badge": badge,
        "pos_cap_label": pos_cap_label,
        "pos_cap_pct": pos_cap_pct,
        "conclusion": conclusion,
        "support_level": {
            "price": sup_px,
            "stop_line": stop_line,
            "label": "下方低吸观察 / 止损底线",
            "note": f"回踩 {sup_px} 企稳可观察 · 跌破 {stop_line} 放弃反弹预期",
        },
        "pressure_level": {
            "price": prs_px,
            "label": "上方强压力 / 减仓区",
            "note": f"不放量冲过 {prs_px} 则逢高减仓",
        },
        "dos": dos,
        "donts": donts,
    }


def build_sentiment_meter(
    market_macro: Optional[Dict[str, Any]],
    d1_box_pos_pct: float = 50.0,
) -> Dict[str, Any]:
    """全市场情绪温度计：综合成交额增减、涨跌停、炸板率、昨涨停溢价、最高连板输出 5 档情绪"""
    m = market_macro or {}
    sent = m.get("sentiment") or {}
    relay = m.get("relay_feedback") or {}
    total_amt = m.get("total_amt_yi")
    prev_amt = m.get("prev_total_amt_yi")
    vr_5d = m.get("vol_ratio_5d")

    amt_delta = None
    if total_amt is not None and prev_amt is not None:
        amt_delta = round(float(total_amt) - float(prev_amt), 1)

    has_data = bool((total_amt is not None) and ("zt" in sent or "zb_rate" in sent))
    zt = int(sent.get("zt") or 0)
    dt_cnt = int(sent.get("dt") or 0)
    zb_rate = float(sent.get("zb_rate") or 0.0)
    prev_avg_pct = sent.get("prev_avg_pct")
    max_lb = int(sent.get("max_lb") or 0)
    akill_rate = float(relay.get("akill_rate") or 0.0)

    if not has_data:
        return {
            "available": False,
            "stage": "neutral",
            "emoji": "🌤",
            "label": "情绪数据待同步",
            "light": "gray",
            "red_alert": False,
            "pos_cap_pct": 100,
            "pos_cap_label": "未限制",
            "summary": "当前为离线/缓存计算，未获取到全市场实时涨跌停池",
            "metrics": {
                "total_amt_yi": total_amt,
                "amt_delta_yi": amt_delta,
                "vol_ratio_5d": vr_5d,
                "zt": None, "dt": None, "zb_rate": None, "prev_avg_pct": None, "max_lb": None,
            },
        }

    p_prem = float(prev_avg_pct) if prev_avg_pct is not None else 0.0
    v5 = float(vr_5d) if vr_5d is not None else 1.0

    # 1. 退潮核按钮
    if (
        dt_cnt >= 18
        or zb_rate >= 42.0
        or (prev_avg_pct is not None and p_prem <= -1.0 and akill_rate >= 35.0)
        or (dt_cnt >= 10 and prev_avg_pct is not None and p_prem <= -0.5)
    ):
        stage, emoji, label, light = "nuclear_ebb", "💀", "退潮核按钮", "red"
        red_alert, pos_cap_pct, pos_cap_label = True, 10, "≤1 成 / 空仓"
        summary = f"跌停 {dt_cnt} 家 / 炸板率 {zb_rate}% / 昨涨停溢价 {p_prem:+.2f}%，亏钱效应扩散，强制防守"
    # 2. 过热警戒
    elif (
        (zt >= 105 and prev_avg_pct is not None and p_prem >= 3.8)
        or (max_lb >= 7 and zb_rate >= 28.0)
        or (v5 >= 1.35 and zt >= 90 and d1_box_pos_pct >= 80.0)
    ):
        stage, emoji, label, light = "overheat", "🔥", "过热警戒", "red"
        red_alert, pos_cap_pct, pos_cap_label = True, 25, "≤2–3 成"
        summary = f"涨停 {zt} 家 / 最高 {max_lb} 板 / 昨涨停溢价 {p_prem:+.2f}%，情绪一致过热谨防次日大分化"
    # 3. 情绪冰点
    elif zt <= 30 and max_lb <= 3 and (prev_avg_pct is None or p_prem <= 0.2):
        stage, emoji, label, light = "ice_point", "❄️", "情绪冰点", "cyan"
        red_alert, pos_cap_pct, pos_cap_label = False, 35, "3–4 成"
        summary = f"涨停仅 {zt} 家、最高 {max_lb} 板，交投接近冰点，左侧静待首日放量修复信号"
    # 4. 情绪活跃
    elif zt >= 55 and dt_cnt <= 8 and zb_rate <= 28.0 and (prev_avg_pct is not None and p_prem >= 1.2) and max_lb >= 4:
        stage, emoji, label, light = "active", "📈", "情绪活跃", "green"
        red_alert, pos_cap_pct, pos_cap_label = False, 80, "不压仓(按技术上限)"
        summary = f"涨停 {zt} 家 / 炸板 {zb_rate}% / 昨涨停溢价 {p_prem:+.2f}%，短线接力生态健康"
    # 5. 温和修复 / 轮动
    else:
        stage, emoji, label, light = "repair", "🌤", "温和修复/轮动", "yellow"
        red_alert, pos_cap_pct, pos_cap_label = False, 40, "≤4 成"
        summary = f"涨停 {zt} 家 / 跌停 {dt_cnt} 家 / 炸板 {zb_rate}%，结构性轮动为主，重低吸不追高"

    return {
        "available": True,
        "stage": stage,
        "emoji": emoji,
        "label": label,
        "light": light,
        "red_alert": red_alert,
        "pos_cap_pct": pos_cap_pct,
        "pos_cap_label": pos_cap_label,
        "summary": summary,
        "metrics": {
            "total_amt_yi": total_amt,
            "amt_delta_yi": amt_delta,
            "vol_ratio_5d": vr_5d,
            "zt": zt,
            "dt": dt_cnt,
            "zb_rate": zb_rate,
            "prev_avg_pct": prev_avg_pct,
            "max_lb": max_lb,
        },
    }


def build_reversal_alerts(
    by_tf: Dict[str, Dict[str, Any]],
    strategic: Dict[str, Any],
    sentiment_meter: Dict[str, Any],
) -> Dict[str, Any]:
    """区分【小反弹 vs 大反转】的 3 步底部反转进度 + 顶部反转/反弹结束预警"""
    w = by_tf.get("1W") or {}
    d1 = by_tf.get("1D") or {}
    m120 = by_tf.get("120m") or {}
    m60 = by_tf.get("60m") or {}

    # 底部反转 3 步进度
    d1_has_div = bool(
        (d1.get("single_div") or {}).get("status") in ("强单底背离", "弱单底背离")
        or (d1.get("double_div") or {}).get("成立")
        or (d1.get("chanlun") or {}).get("latest_fractal") == "底分型"
    )
    fast_up_60_1d = (
        (m60.get("macd_fast") or {}).get("zero_state") in ("水上高位", "水上贴近零轴")
        or (d1.get("macd_fast") or {}).get("zero_state") in ("水上高位", "水上贴近零轴")
    )
    step1_met = bool(d1_has_div and fast_up_60_1d)

    amt_delta = (sentiment_meter.get("metrics") or {}).get("amt_delta_yi")
    vol_ok = bool(((d1.get("volume") or {}).get("vol_ratio") or 0) >= 1.15 or (amt_delta is not None and amt_delta >= 800))
    step2_met = bool(
        m120.get("above_mid")
        and d1.get("above_mid")
        and vol_ok
        and (m120.get("macd_stable") or {}).get("zero_state") in ("水上高位", "水上贴近零轴")
    )

    w_boll = w.get("boll") or {}
    w_down_open = bool((strategic.get("weekly_switch") or {}).get("is_down_open"))
    w_stop_open = (not w_down_open) and (w_boll.get("lower_slope", -9.0) >= -0.5 or w_boll.get("bbw_slope", 1.0) < 0)
    w_above = bool(w.get("above_mid") or (w.get("macd_stable") or {}).get("zero_state") in ("水上高位", "水上贴近零轴"))
    step3_met = bool(w_stop_open and w_above)

    steps = [
        {"name": "1. 左侧止跌试探", "met": step1_met, "detail": "日线底背离/底分型 + 短线先导翻多"},
        {"name": "2. 波段站稳放量", "met": step2_met, "detail": "120m/日线站稳中轨且放量 + 120m生命线水上"},
        {"name": "3. 周线大反转确认", "met": step3_met, "detail": "周线停止向下开口且站上中线趋势区"},
    ]
    score = int(step1_met) + int(step2_met) + int(step3_met)
    if score == 3:
        b_status, b_color, b_label = "major_reversal", "green", "🚀 3/3 · 底部大反转确认（中期转强）"
    elif score == 2:
        b_status, b_color, b_label = "swing_rebound", "cyan", "⚡ 2/3 · 波段反弹走强（仍非大反转·守120m生命线）"
    elif score == 1:
        b_status, b_color, b_label = "small_rebound", "yellow", "🌱 1/3 · 左侧试探（仅定性为超跌小反弹）"
    else:
        b_status, b_color, b_label = "none", "gray", "⏸ 0/3 · 暂无底部反转确认（震荡或弱势中）"

    # 顶部反转 / 反弹结束预警
    reasons: List[str] = []
    cond1 = bool(
        (m60.get("pattern") or {}).get("m_top")
        or (m120.get("pattern") or {}).get("m_top")
        or (m60.get("top_div") or {}).get("active")
        or (m120.get("top_div") or {}).get("active")
    )
    if cond1:
        reasons.append("60m/120m 出现高低肩M顶或顶背离结构")

    m120_cd = str(m120.get("zero_countdown") or "")
    m120_zs = (m120.get("macd_stable") or {}).get("zero_state", "")
    cond2 = bool(
        (not m120.get("empty") and not m120.get("above_mid") and m120_zs == "水下深度空头")
        or ("防变盘" in m120_cd and any(k in m120_cd for k in ("约1根", "约2根", "约3根")))
    )
    if cond2:
        reasons.append("120m 生命线失守或 3 根内即将下水变盘")

    has_overbought = any("水下超涨" in str(t.get("text") or "") for kr in (d1, m120) for t in (kr.get("tags") or []))
    d1_pos = float((d1.get("box") or {}).get("box_pos_pct") or 50.0)
    d1_vr = float((d1.get("volume") or {}).get("vol_ratio") or 1.0)
    cond3 = bool(has_overbought or (d1_pos >= 82.0 and d1_vr < 0.88))
    if cond3:
        reasons.append("短中线超涨偏离或箱体上沿缩量滞涨")

    top_hits = len(reasons)
    if top_hits >= 2:
        t_level, t_label = "red", "🔴 顶部反转 / 反弹结束强预警"
    elif top_hits == 1:
        t_level, t_label = "orange", "🟠 顶部滞涨 / 防回踩预警"
    else:
        t_level, t_label = "none", "🟢 暂无明显见顶结构预警"

    return {
        "bottom": {
            "score": score,
            "max_score": 3,
            "status": b_status,
            "color": b_color,
            "label": b_label,
            "steps": steps,
        },
        "top": {
            "hits": top_hits,
            "level": t_level,
            "label": t_label,
            "reasons": reasons,
        },
    }


def _pct_to_cap_label(pct: int) -> str:
    if pct <= 10:
        return "空仓或 ≤1 成"
    if pct <= 20:
        return "≤2 成"
    if pct <= 25:
        return "≤2–3 成"
    if pct <= 35:
        return "≤3–4 成"
    if pct <= 45:
        return "4–5 成"
    if pct <= 60:
        return "4–6 成"
    return "6–8 成"


def build_daily_action_card(
    by_tf: Dict[str, Dict[str, Any]],
    strategic: Dict[str, Any],
    referee: Dict[str, Any],
    reversal: Dict[str, Any],
    sentiment_meter: Dict[str, Any],
) -> Dict[str, Any]:
    """震荡市每日买卖建议卡（箱体位置 × 120m生命线 × 情绪温度 → 能否买/是否卖/最终仓位上限）"""
    d1 = by_tf.get("1D") or {}
    m120 = by_tf.get("120m") or {}
    d1_box = d1.get("box") or {}
    box_pos = float(d1_box.get("box_pos_pct") or 50.0)
    sup = referee.get("support_level") or {}
    prs = referee.get("pressure_level") or {}
    sup_px = sup.get("price") or d1_box.get("box_low") or "-"
    stop_px = sup.get("stop_line") or "-"
    prs_px = prs.get("price") or d1_box.get("box_high") or "-"

    major_rev = (reversal.get("bottom") or {}).get("score") == 3
    is_osc = (not major_rev) and (referee.get("tier") != "red_bear") and (5.0 <= box_pos <= 95.0)
    mode_label = "⚖ 箱体震荡市模式" if is_osc else ("🚀 趋势主升模式" if major_rev else "🌧 弱势防守模式")

    if box_pos <= 28.0:
        box_zone = f"下沿支撑区 ({box_pos:.0f}%)"
    elif box_pos >= 72.0:
        box_zone = f"上沿压力区 ({box_pos:.0f}%)"
    else:
        box_zone = f"中轴拉锯区 ({box_pos:.0f}%)"

    m120_zs = (m120.get("macd_stable") or {}).get("zero_state", "")
    m120_broken = bool((not m120.get("empty")) and (not m120.get("above_mid")) and m120_zs == "水下深度空头")
    sent_stage = sentiment_meter.get("stage", "repair")
    top_warn = (reversal.get("top") or {}).get("level") in ("red", "orange")

    # 按三维决策矩阵计算 ① 能否买入 ② 是否该卖 ③ 技术建议仓位
    if m120_broken or referee.get("tier") == "red_bear" or sent_stage == "nuclear_ebb":
        buy_action, buy_color = "禁止买入", "red"
        buy_trigger = f"120m 生命线破位或情绪退潮，须等重回 {sup_px} 上方且跌停收敛再看"
        sell_action, sell_color = "破位止损", "red"
        sell_level = f"跌破 {stop_px} 无条件撤退，持有弱势股趁反抽减仓"
        tech_cap = 10
    elif sent_stage == "overheat" or (is_osc and box_pos >= 72.0) or top_warn:
        buy_action, buy_color = "禁止买入", "red"
        buy_trigger = f"接近箱体上沿/压力 {prs_px} 或短线过热警戒，等回踩 {sup_px} 企稳再考虑"
        sell_action, sell_color = "逢高兑现", "red"
        sell_level = f"靠近 {prs_px} 压力区不放量则分批止盈兑现，不恋战"
        tech_cap = 20
    elif is_osc and box_pos <= 28.0:
        buy_action, buy_color = "可低吸", "green"
        buy_trigger = f"处 {box_zone} 且 120m 生命线未破，回踩 {sup_px} 缩量企稳可分批低吸"
        sell_action, sell_color = "持有观察", "green"
        sell_level = f"以 {stop_px} 作止损底线，反弹先看中轴/压力 {prs_px}"
        tech_cap = 35 if sent_stage == "ice_point" else 45
    elif not is_osc and major_rev:
        buy_action, buy_color = "可顺势配置", "green"
        buy_trigger = f"周线反转确认，回踩 {sup_px} 支撑不破可积极参与主线核心"
        sell_action, sell_color = "持有观察", "green"
        sell_level = f"守住 {stop_px} 止损底线持股待涨，冲高遇阻 {prs_px} 再微调"
        tech_cap = int(referee.get("pos_cap_pct") or 75)
    else:
        buy_action, buy_color = "观望不开新仓", "yellow"
        buy_trigger = f"当前位于 {box_zone}，等回踩下沿 {sup_px} 附近或放量突破 {prs_px} 再动手"
        sell_action, sell_color = "持有观察", "green"
        sell_level = f"120m 生命线守住可暂持有，冲高靠近 {prs_px} 建议减半降成本"
        tech_cap = 30

    sent_cap = int(sentiment_meter.get("pos_cap_pct") or 100) if sentiment_meter.get("available") else 100
    final_cap = min(tech_cap, sent_cap)
    final_label = _pct_to_cap_label(final_cap)
    if sent_cap < tech_cap:
        limiter = f"情绪温度（{sentiment_meter.get('label')}）触发降仓约束"
    elif tech_cap < sent_cap:
        limiter = "指数位置/结构约束"
    else:
        limiter = "技术面与情绪面一致"

    return {
        "is_oscillation": is_osc,
        "mode_label": mode_label,
        "box_zone": box_zone,
        "box_pos_pct": round(box_pos, 1),
        "m120_status": "破位失守" if m120_broken else "仍守防线",
        "buy_signal": {"action": buy_action, "color": buy_color, "trigger": buy_trigger},
        "sell_signal": {"action": sell_action, "color": sell_color, "key_level": sell_level},
        "final_pos_cap_pct": final_cap,
        "final_pos_cap_label": final_label,
        "tech_cap_pct": tech_cap,
        "sent_cap_pct": sent_cap if sentiment_meter.get("available") else None,
        "cap_limiter": limiter,
    }


def run_full_analysis(
    symbol: str = "000001.SH",
    params: Optional[Dict[str, Any]] = None,
    refresh: bool = False,
    market_macro: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """执行 8 周期完整状态机联动诊断"""
    cfg = dict(storage.get_settings())
    if params:
        for k, v in params.items():
            if k in cfg and v is not None:
                cfg[k] = type(DEFAULT_SETTINGS[k])(v) if not isinstance(DEFAULT_SETTINGS[k], bool) else bool(v)

    feed = data_feed.fetch_all_timeframes(symbol=symbol, refresh=refresh)
    frames = feed["frames"]
    df_120m = frames.get("120m")

    matrix: List[Dict[str, Any]] = []
    by_tf: Dict[str, Dict[str, Any]] = {}
    for tf in TIMEFRAMES:
        res_tf = analyze_single_timeframe(tf, frames[tf], cfg, df_120m=df_120m)
        matrix.append(res_tf)
        by_tf[tf] = res_tf

    # 1. 战略总开关（周线）：检测周线布林下轨斜率与带宽扩展
    w = by_tf.get("1W") or {}
    w_boll = w.get("boll") or {}
    w_down_open = bool(
        (not w.get("empty"))
        and (w_boll.get("lower_slope", 0.0) < -1.0)
        and (w_boll.get("bbw_slope", 0.0) >= 0.0)
        and (not w.get("above_mid"))
    )
    weekly_switch = {
        "is_down_open": w_down_open,
        "status": "red" if w_down_open else "green",
        "label": "周线向下开口未止，当前定性为反弹而非大反转" if w_down_open else "周线开口已收口或走平，具备波段转强观察窗",
    }

    # 2. 定位当前多头掌控的最高有效级别（如 120m / 60m；周线/日线水下时月线仅作背景，反弹生命线从1D起向下连续定位）
    w_is_bull = (not w.get("empty")) and (w.get("macd_stable") or {}).get("zero_state") in ("水上高位", "水上贴近零轴")
    cand_tfs = TIMEFRAMES if w_is_bull else [tf for tf in TIMEFRAMES if tf not in ("1M", "1W")]
    bull_tfs = [
        tf for tf in cand_tfs
        if (not by_tf[tf].get("empty"))
        and by_tf[tf]["macd_stable"]["zero_state"] in ("水上高位", "水上贴近零轴")
    ]
    highest_bull_tf = bull_tfs[0] if bull_tfs else "无(中短周期全水下)"
    for r in matrix:
        if r.get("empty"):
            continue
        if r["tf"] == highest_bull_tf and r["macd_stable"]["zero_state"] == "水上贴近零轴" and abs(r["close"] - r["boll"]["mid"]) / max(r["boll"]["mid"], 1e-6) <= 0.01:
            r["tags"].append({"text": "大级别多头临界抵抗窗口", "color": "yellow"})
        _split_row_tags(r)

    # 3. 外部冲击 / 大幅跳空保护模式（日线开盘跳空 > 1.5%）
    df_1d = frames.get("1D")
    gap_pct = 0.0
    gap_shock = False
    if df_1d is not None and len(df_1d) >= 2:
        prev_cl = float(df_1d["close"].iloc[-2])
        cur_op = float(df_1d["open"].iloc[-1])
        if prev_cl > 0:
            gap_pct = round((cur_op / prev_cl - 1.0) * 100.0, 2)
            gap_shock = abs(gap_pct) >= float(cfg["gap_shock_pct"])

    d1 = by_tf.get("1D") or {}
    spot = feed.get("spot") or {}
    cur_price = float(spot.get("price") or d1.get("close") or 0.0)
    cur_pct = float(spot.get("pct") if spot.get("pct") is not None else (d1.get("pct") or 0.0))

    # 汇总动态支撑与压力位（融合多周期与共振）
    supports, pressures = [], []
    for tf in ("1W", "1D", "120m", "60m", "30m"):
        rt = by_tf.get(tf) or {}
        if rt.get("empty"):
            continue
        b = rt["boll"]
        bx = rt["box"]
        for nm, px in (("布林中轨", b["mid"]), ("布林下轨", b["lower"]), ("布林上轨", b["upper"]), ("箱体下沿", bx["box_low"]), ("箱体上沿", bx["box_high"])):
            if px is None:
                continue
            item = {
                "tf": tf, "name": f"{tf} {nm}", "price": px,
                "slope": b["mid_slope"] if "中轨" in nm else (b["lower_slope"] if "下轨" in nm else (b["upper_slope"] if "上轨" in nm else 0.0)),
                "resonant": any(r["band"] == nm for r in bx.get("resonances", [])),
                "decay": bx["support_decay"] if px <= cur_price else "",
            }
            if px <= cur_price * 1.001:
                supports.append(item)
            else:
                pressures.append(item)
    supports.sort(key=lambda x: x["price"], reverse=True)
    pressures.sort(key=lambda x: x["price"])

    strategic = {
        "symbol": feed["symbol"],
        "name": feed["name"],
        "price": round(cur_price, 2),
        "pct": round(cur_pct, 2),
        "trade_date": str(d1.get("bar_dt") or dt.date.today().strftime("%Y-%m-%d"))[:10],
        "fetched_at": feed["fetched_at"],
        "data_source": feed["data_source"],
        "weekly_switch": weekly_switch,
        "highest_bull_tf": highest_bull_tf,
        "gap_pct": gap_pct,
        "gap_shock": gap_shock,
        "gap_label": f"大幅跳空({gap_pct:+.2f}%)触发外部冲击保护：忽略15m以下噪音，改盯日线快慢线底线" if gap_shock else "正常开盘无外部大幅跳空",
        "volume_1d": d1.get("volume", {}),
        "chanlun_1d": d1.get("chanlun", {}),
        "supports": supports[:4],
        "pressures": pressures[:4],
    }

    thermometer = build_thermometer(by_tf, strategic)
    referee = build_referee_decision(by_tf, strategic)
    d1_box_pos = float(((d1.get("box") or {}).get("box_pos_pct")) or 50.0)
    sentiment_meter = build_sentiment_meter(market_macro, d1_box_pos_pct=d1_box_pos)
    reversal = build_reversal_alerts(by_tf, strategic, sentiment_meter)
    daily_action = build_daily_action_card(by_tf, strategic, referee, reversal, sentiment_meter)

    # 双门禁最终仓位与红灯同步到裁判卡与跨页接口
    referee["tech_pos_cap_pct"] = referee.get("pos_cap_pct")
    referee["tech_pos_cap_label"] = referee.get("pos_cap_label")
    referee["pos_cap_pct"] = daily_action["final_pos_cap_pct"]
    referee["pos_cap_label"] = daily_action["final_pos_cap_label"]
    referee["sentiment_override"] = bool(sentiment_meter.get("red_alert") and referee.get("light") != "red")
    strategic["referee"] = referee
    strategic["reversal"] = reversal
    strategic["sentiment_meter"] = sentiment_meter
    strategic["daily_action"] = daily_action

    snapshot = {
        "strategic": strategic,
        "referee": referee,
        "thermometer": thermometer,
        "reversal": reversal,
        "sentiment_meter": sentiment_meter,
        "daily_action": daily_action,
        "params": {k: cfg[k] for k in DEFAULT_SETTINGS if k not in ("api_key", "webhook_url")},
        "timeframes": [
            {
                "tf": r["tf"],
                "close": r.get("close"),
                "pct": r.get("pct"),
                "above_mid": r.get("above_mid"),
                "macd_stable": r.get("macd_stable"),
                "macd_fast": r.get("macd_fast"),
                "boll": {k: v for k, v in (r.get("boll") or {}).items() if k != "projections"},
                "projections": (r.get("boll") or {}).get("projections"),
                "zero_countdown": r.get("zero_countdown"),
                "single_div": r.get("single_div"),
                "double_div": r.get("double_div"),
                "top_div": r.get("top_div"),
                "box": r.get("box"),
                "volume": r.get("volume"),
                "primary_tag": (r.get("primary_tag") or {}).get("text"),
                "tags": [t["text"] for t in r.get("tags", [])],
            }
            for r in matrix if not r.get("empty")
        ],
    }

    return {
        "strategic": strategic,
        "referee": referee,
        "thermometer": thermometer,
        "reversal": reversal,
        "sentiment_meter": sentiment_meter,
        "daily_action": daily_action,
        "matrix": matrix,
        "params": cfg,
        "snapshot": snapshot,
    }


def get_kline_payload(
    symbol: str = "000001.SH",
    tf: str = "1D",
    params: Optional[Dict[str, Any]] = None,
    bars: int = 160,
) -> Dict[str, Any]:
    """输出指定周期的 K 线、BOLL 三轨、MA5、双 MACD 序列及图表标记点"""
    cfg = dict(storage.get_settings())
    if params:
        for k, v in params.items():
            if k in cfg and v is not None:
                cfg[k] = type(DEFAULT_SETTINGS[k])(v) if not isinstance(DEFAULT_SETTINGS[k], bool) else bool(v)

    feed = data_feed.fetch_all_timeframes(symbol=symbol, refresh=False)
    df = feed["frames"].get(tf)
    if df is None or len(df) == 0:
        return {"tf": tf, "empty": True}

    d = df.copy().reset_index(drop=True)
    c = pd.to_numeric(d["close"], errors="coerce").astype(float)
    h = pd.to_numeric(d["high"], errors="coerce").astype(float)
    l = pd.to_numeric(d["low"], errors="coerce").astype(float)

    ms = indicators.calc_macd(c, cfg["macd_stable_fast"], cfg["macd_stable_slow"], cfg["macd_stable_signal"])
    mf = indicators.calc_macd(c, cfg["macd_fast_fast"], cfg["macd_fast_slow"], cfg["macd_fast_signal"])
    boll = indicators.calc_boll(c, cfg["boll_period"], cfg["boll_std"], cfg["bbw_lookback"])
    ma5 = c.rolling(5, min_periods=2).mean()
    single_div = detect_single_bottom_divergence(c, l, ms["hist"], boll["mid"])
    double_div = detect_double_bottom_divergence(l, ms["dif"], ms["dea"])
    top_div = detect_top_divergence(c, h, ms["hist"], ms["dif"])
    z_s = classify_zero_axis_state(float(ms["dif"].iloc[-1]), float(ms["dea"].iloc[-1]),
                                   float(indicators.calc_atr(h, l, c, cfg["atr_period"]).iloc[-1] or c.iloc[-1] * 0.01),
                                   float(c.iloc[-1]), cfg["zero_high_atr"], cfg["zero_near_atr"])
    pat = _detect_m_top_and_refuel(d, ms["dif"], boll["mid"], z_s["zero_state"])
    box = detect_box_and_resonance(d, boll, cfg["box_lookback"], cfg["resonance_tol_pct"])
    chanlun = indicators.detect_chanlun_fractals(d) if tf == "1D" else {"fractals": []}

    # 截取最近 N 根用于前端图表流畅展示，同时转换标记索引到切片偏移
    total_len = len(d)
    start_idx = max(0, total_len - max(40, int(bars)))
    sl = slice(start_idx, total_len)

    dts = d["dt_str"].iloc[sl].tolist()
    ohlc = [
        [round(float(d["open"].iloc[i]), 2), round(float(d["close"].iloc[i]), 2),
         round(float(d["low"].iloc[i]), 2), round(float(d["high"].iloc[i]), 2)]
        for i in range(start_idx, total_len)
    ]
    vols = [round(float(d["volume"].iloc[i] or 0.0), 0) for i in range(start_idx, total_len)]

    def _slist(ser):
        return [None if pd.isna(v) else round(float(v), 3) for v in ser.iloc[sl]]

    markers: List[Dict[str, Any]] = []
    for mk, color in (
        (single_div.get("marker"), "#22d3ee"),
        (double_div.get("marker"), "#22c55e"),
        (top_div.get("marker"), "#f43f5e"),
        (pat.get("m_marker"), "#ef4444"),
    ):
        if mk and mk["idx"] >= start_idx:
            pos = mk["idx"] - start_idx
            lbl = "🌱小反弹/底背离" if (tf == "1D" and mk is single_div.get("marker")) else mk["label"]
            markers.append({"x": dts[pos], "y": mk["price"], "label": lbl, "color": color})
    for fr in (chanlun.get("fractals") or [])[-4:]:
        if fr["idx"] >= start_idx:
            pos = fr["idx"] - start_idx
            markers.append({"x": dts[pos], "y": fr["price"], "label": fr["type"], "color": "#eab308" if fr["type"] == "底分型" else "#f97316"})

    # 反转预警图表标注：放量站稳中轨 / 周线反转确认 / 跌破120m生命线
    v_ser = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
    v_ma20 = v_ser.rolling(20, min_periods=5).mean()
    mid_ser = boll["mid"]
    for i in range(total_len - 1, max(start_idx, 20), -1):
        if pd.notna(mid_ser.iloc[i]) and pd.notna(mid_ser.iloc[i - 1]):
            crossed_up = float(c.iloc[i - 1]) <= float(mid_ser.iloc[i - 1]) and float(c.iloc[i]) > float(mid_ser.iloc[i])
            if crossed_up and float(v_ser.iloc[i]) >= float(v_ma20.iloc[i] or 0) * 1.15:
                pos = i - start_idx
                markers.append({"x": dts[pos], "y": round(float(l.iloc[i]), 2), "label": "⚡放量站稳中轨", "color": "#38bdf8"})
                break
    if tf == "1W" and total_len > 0:
        w_down_now = (boll["lower_slope"] < -1.0) and (boll["bbw_slope"] >= 0.0) and (float(c.iloc[-1]) < float(mid_ser.iloc[-1]))
        if (not w_down_now) and (float(c.iloc[-1]) >= float(mid_ser.iloc[-1])):
            markers.append({"x": dts[-1], "y": round(float(h.iloc[-1]), 2), "label": "🚀周线反转确认", "color": "#22c55e"})
    if tf == "120m" and total_len > 0:
        if float(c.iloc[-1]) < float(mid_ser.iloc[-1]) and float(ms["dif"].iloc[-1]) < 0 and float(ms["dea"].iloc[-1]) < 0:
            markers.append({"x": dts[-1], "y": round(float(h.iloc[-1]), 2), "label": "🔴破120m生命线", "color": "#ef4444"})

    return {
        "tf": tf,
        "label": TF_LABELS.get(tf, tf),
        "empty": False,
        "dates": dts,
        "ohlc": ohlc,
        "volumes": vols,
        "boll": {
            "upper": _slist(boll["upper"]),
            "mid": _slist(boll["mid"]),
            "lower": _slist(boll["lower"]),
        },
        "ma5": _slist(ma5),
        "macd_stable": {"dif": _slist(ms["dif"]), "dea": _slist(ms["dea"]), "hist": _slist(ms["hist"])},
        "macd_fast": {"dif": _slist(mf["dif"]), "dea": _slist(mf["dea"]), "hist": _slist(mf["hist"])},
        "box": box,
        "markers": markers,
    }
