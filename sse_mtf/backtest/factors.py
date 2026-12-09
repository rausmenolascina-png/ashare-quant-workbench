"""6 个独立子假设的严格历史统计检验（100% 复用现有指标与核心规则函数，无未来函数）"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .. import indicators, rules_engine


def _sf(v: Any, digits: int = 2) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return None
        return round(fv, digits)
    except Exception:
        return None


def compute_indicator_frame(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """复用意图与实时引擎完全一致的双参数 MACD、BOLL(含120期BBW分位)、ATR 与零轴状态机"""
    d = df.copy().reset_index(drop=True)
    c = pd.to_numeric(d["close"], errors="coerce").astype(float)
    h = pd.to_numeric(d["high"], errors="coerce").astype(float)
    l = pd.to_numeric(d["low"], errors="coerce").astype(float)
    v = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0).astype(float)

    ms = indicators.calc_macd(c, params["macd_stable_fast"], params["macd_stable_slow"], params["macd_stable_signal"])
    mf = indicators.calc_macd(c, params["macd_fast_fast"], params["macd_fast_slow"], params["macd_fast_signal"])
    boll = indicators.calc_boll(c, params["boll_period"], params["boll_std"], params["bbw_lookback"])
    atr = indicators.calc_atr(h, l, c, params["atr_period"])

    d["dif_s"] = ms["dif"]
    d["dea_s"] = ms["dea"]
    d["hist_s"] = ms["hist"]
    d["dif_f"] = mf["dif"]
    d["dea_f"] = mf["dea"]
    d["hist_f"] = mf["hist"]
    d["upper"] = boll["upper"]
    d["mid"] = boll["mid"]
    d["lower"] = boll["lower"]
    d["bbw"] = boll["bbw"]
    d["atr"] = atr
    d["vol_ma20"] = v.rolling(20, min_periods=5).mean()
    d["vol_ratio"] = v / d["vol_ma20"].replace(0, np.nan)

    # 滚动 120 期 BBW 分位数 (0-100)，严格仅用当前及历史 K 线
    lb = max(20, int(params.get("bbw_lookback", 120)))
    bbw_arr = d["bbw"].to_numpy(dtype=float)
    pct_ranks = np.full(len(d), 50.0, dtype=float)
    for i in range(len(d)):
        val = bbw_arr[i]
        if np.isnan(val):
            pct_ranks[i] = np.nan
            continue
        seg = bbw_arr[max(0, i - lb + 1) : i + 1]
        seg_v = seg[~np.isnan(seg)]
        if len(seg_v) >= 10:
            pct_ranks[i] = float(np.mean(seg_v <= val) * 100.0)
    d["bbw_pct_rank"] = pct_ranks

    # 逐根调用 rules_engine.classify_zero_axis_state，保证零轴状态机与看板 100% 一致
    zh = float(params.get("zero_high_atr", 0.60))
    zn = float(params.get("zero_near_atr", 0.18))
    dif_arr = d["dif_s"].to_numpy(dtype=float)
    dea_arr = d["dea_s"].to_numpy(dtype=float)
    atr_arr = d["atr"].to_numpy(dtype=float)
    c_arr = c.to_numpy(dtype=float)

    zero_states: List[str] = []
    for i in range(len(d)):
        if np.isnan(dif_arr[i]) or np.isnan(dea_arr[i]):
            zero_states.append("未知")
        else:
            st = rules_engine.classify_zero_axis_state(dif_arr[i], dea_arr[i], atr_arr[i], c_arr[i], zh, zn)
            zero_states.append(st["zero_state"])
    d["zero_state"] = zero_states
    return d


def _forward_ret_and_mae(c: np.ndarray, l: np.ndarray, h: np.ndarray, idx: int, horizon: int, direction: int = 1) -> Tuple[Optional[float], Optional[float]]:
    """计算严格因果的未来 horizon 根收益(%)与最大不利偏移 MAE(%)；direction=1 多头, -1 空头"""
    end_i = idx + horizon
    if end_i >= len(c) or c[idx] <= 0:
        return None, None
    entry = c[idx]
    if direction >= 0:
        ret = (c[end_i] / entry - 1.0) * 100.0
        min_l = float(np.min(l[idx + 1 : end_i + 1]))
        mae = min(0.0, (min_l / entry - 1.0) * 100.0)
    else:
        ret = (1.0 - c[end_i] / entry) * 100.0
        max_h = float(np.max(h[idx + 1 : end_i + 1]))
        mae = min(0.0, (1.0 - max_h / entry) * 100.0)
    return float(ret), float(mae)


def _summarize_group(label: str, rets: List[float], maes: List[float], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cnt = len(rets)
    if cnt == 0:
        out = {
            "group": label, "triggers": 0, "small_sample": True, "win_rate": None,
            "avg_ret": None, "payoff_ratio": None, "avg_mae": None, "worst_mae": None,
        }
    else:
        arr = np.array(rets, dtype=float)
        marr = np.array(maes, dtype=float) if maes else np.array([0.0], dtype=float)
        wins = arr[arr > 0]
        losses = arr[arr < 0]
        avg_win = float(np.mean(wins)) if len(wins) else 0.0
        avg_loss = float(abs(np.mean(losses))) if len(losses) else 0.0
        payoff = round(avg_win / avg_loss, 2) if avg_loss > 1e-6 else (9.99 if avg_win > 0 else 0.0)
        out = {
            "group": label,
            "triggers": cnt,
            "small_sample": bool(cnt < 15),
            "win_rate": round(float(np.mean(arr > 0) * 100.0), 1),
            "avg_ret": round(float(np.mean(arr)), 3),
            "payoff_ratio": payoff,
            "avg_mae": round(float(np.mean(marr)), 2),
            "worst_mae": round(float(np.min(marr)), 2),
        }
    if extra:
        out.update(extra)
    return out


def _verdict_with_sample(base_verdict: str, summary_stat: Optional[Dict[str, Any]]) -> str:
    trig = int((summary_stat or {}).get("triggers") or 0)
    if trig < 15:
        return "样本偏少(<15次·仅供参考) ⚪"
    return base_verdict


def eval_factor_a(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 A：零轴高度 × 下轨支撑过滤（单纯触及下轨 vs 稳定版MACD水上高位触及下轨，3/5/10根）"""
    c = ind["close"].to_numpy(dtype=float)
    l = ind["low"].to_numpy(dtype=float)
    h = ind["high"].to_numpy(dtype=float)
    lo = ind["lower"].to_numpy(dtype=float)
    zs = ind["zero_state"].tolist()

    raw_idx, high_idx, water_idx = [], [], []
    last_r, last_h, last_w = -10, -10, -10
    for i in range(25, len(ind) - 10):
        if np.isnan(lo[i]):
            continue
        touched = (l[i] <= lo[i] * 1.001) or (c[i] <= lo[i] * 1.002)
        if not touched:
            continue
        if i - last_r >= 5:
            raw_idx.append(i)
            last_r = i
        if zs[i] == "水上高位" and (i - last_h >= 5):
            high_idx.append(i)
            last_h = i
        if zs[i] in ("水上高位", "水上贴近零轴") and (i - last_w >= 5):
            water_idx.append(i)
            last_w = i

    rows = []
    for name, idxs in (("单纯触及下轨(基准)", raw_idx), ("水上含贴轴触及下轨", water_idx), ("仅水上高位触及下轨", high_idx)):
        for hz in (3, 5, 10):
            rets, maes = [], []
            for idx in idxs:
                r, m = _forward_ret_and_mae(c, l, h, idx, hz, direction=1)
                if r is not None:
                    rets.append(r); maes.append(m)
            rows.append(_summarize_group(f"{name} · {hz}根", rets, maes, {"horizon": hz, "bucket": name}))

    # 主展示取 5 根对比
    r5_raw = next((x for x in rows if x["bucket"] == "单纯触及下轨(基准)" and x["horizon"] == 5), {})
    r5_hi = next((x for x in rows if x["bucket"] == "仅水上高位触及下轨" and x["horizon"] == 5), {})
    r5_w = next((x for x in rows if x["bucket"] == "水上含贴轴触及下轨" and x["horizon"] == 5), {})
    best_hi = r5_hi if (r5_hi.get("triggers") or 0) >= 5 else r5_w
    diff_wr = round((best_hi.get("win_rate") or 0) - (r5_raw.get("win_rate") or 0), 1)
    return {
        "id": "factor_a",
        "name": "因子 A：零轴高度 × 下轨支撑过滤",
        "hypothesis": "稳定版 MACD 处于水上高位时触及下轨，比盲目触及下轨抄底具备显著更高胜率与更好回撤控制",
        "primary_win_rate": best_hi.get("win_rate"),
        "baseline_win_rate": r5_raw.get("win_rate"),
        "win_rate_lift": diff_wr,
        "summary_stat": best_hi,
        "rows": rows,
        "verdict": _verdict_with_sample("成立 ✅" if diff_wr >= 3.0 and (best_hi.get("win_rate") or 0) >= 52.0 else ("边缘有效 🟡" if diff_wr > 0 else "偏弱/需配合大周期 ⚠"), best_hi),
    }


def eval_factor_b(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 B：水下缩口向下变盘（BBW分位<20%，按稳定版MACD 水上 vs 水下深度空头检验顺向变盘准确率）"""
    c = ind["close"].to_numpy(dtype=float)
    l = ind["low"].to_numpy(dtype=float)
    h = ind["high"].to_numpy(dtype=float)
    pr = ind["bbw_pct_rank"].to_numpy(dtype=float)
    zs = ind["zero_state"].tolist()

    bull_idx, bear_idx = [], []
    lb_last, lr_last = -15, -15
    for i in range(60, len(ind) - 10):
        if np.isnan(pr[i]) or pr[i] >= 20.0:
            continue
        if zs[i] in ("水上高位", "水上贴近零轴") and (i - lb_last >= 10):
            bull_idx.append(i); lb_last = i
        elif zs[i] == "水下深度空头" and (i - lr_last >= 10):
            bear_idx.append(i); lr_last = i

    rows = []
    for lbl, idxs, drc in (("水上缩口→向上变盘准确率", bull_idx, 1), ("水下深度空头缩口→向下变盘准确率", bear_idx, -1)):
        for hz in (5, 10):
            rets, maes = [], []
            for idx in idxs:
                r, m = _forward_ret_and_mae(c, l, h, idx, hz, direction=drc)
                if r is not None:
                    rets.append(r); maes.append(m)
            rows.append(_summarize_group(f"{lbl} · {hz}根", rets, maes, {"horizon": hz, "bucket": lbl}))

    b5 = next((x for x in rows if "水下深度空头" in x["bucket"] and x["horizon"] == 5), {})
    u5 = next((x for x in rows if "水上缩口" in x["bucket"] and x["horizon"] == 5), {})
    b_sum = b5 if (b5.get("triggers") or 0) >= 3 else u5
    return {
        "id": "factor_b",
        "name": "因子 B：布林缩口方向与零轴耦合",
        "hypothesis": "BBW 低于近 120 期 20% 分位时，水上缩口易向上、水下深度空头缩口易向下中继破位",
        "primary_win_rate": b5.get("win_rate"),
        "baseline_win_rate": u5.get("win_rate"),
        "summary_stat": b_sum,
        "rows": rows,
        "verdict": _verdict_with_sample("成立 ✅" if (b5.get("win_rate") or 0) >= 52.0 else "样本偏震荡/中性 🟡", b_sum),
    }


def eval_factor_c(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 C：绿柱分堆单底背离摸中轨效应（按缩短比 <0.75 / 0.75-0.90 / 0.90-1.0 分组）"""
    c_ser = ind["close"]
    l_ser = ind["low"]
    h_ser = ind["high"]
    hist_ser = ind["hist_s"]
    mid_ser = ind["mid"]

    c = c_ser.to_numpy(dtype=float)
    l = l_ser.to_numpy(dtype=float)
    h = h_ser.to_numpy(dtype=float)
    hist = hist_ser.fillna(0.0).to_numpy(dtype=float)
    mid = mid_ser.to_numpy(dtype=float)

    # 识别每个完成的绿柱堆（即刚出现第1根非负柱 i 时，i-1 结束一个绿柱堆）
    events: List[Dict[str, Any]] = []
    for i in range(35, len(ind) - 12):
        if hist[i - 1] < 0 and hist[i] >= 0:
            res = rules_engine.detect_single_bottom_divergence(
                c_ser.iloc[: i + 1], l_ser.iloc[: i + 1], hist_ser.iloc[: i + 1], mid_ser.iloc[: i + 1]
            )
            ratio = res.get("ratio")
            if ratio is not None and res.get("status") != "无":
                # 统计后续 12 根内是否触及动态 BOLL 中轨及所需根数
                touched_bars = None
                for k in range(1, 13):
                    if not np.isnan(mid[i + k]) and h[i + k] >= mid[i + k]:
                        touched_bars = k
                        break
                r5, m5 = _forward_ret_and_mae(c, l, h, i, 5, direction=1)
                if r5 is not None:
                    events.append({
                        "idx": i,
                        "ratio": ratio,
                        "status": res["status"],
                        "touched": touched_bars is not None,
                        "touch_bars": touched_bars,
                        "ret5": r5,
                        "mae5": m5,
                    })

    buckets = [
        ("强缩柱(<0.75)", lambda x: x["ratio"] < 0.75),
        ("中度缩柱(0.75-0.90)", lambda x: 0.75 <= x["ratio"] < 0.90),
        ("弱缩柱/近平(0.90-1.00)", lambda x: 0.90 <= x["ratio"] < 1.00),
    ]
    rows = []
    for bname, pred in buckets:
        sub = [e for e in events if pred(e)]
        touch_prob = round(float(np.mean([e["touched"] for e in sub]) * 100.0), 1) if sub else None
        tb_list = [e["touch_bars"] for e in sub if e["touch_bars"] is not None]
        avg_bars = round(float(np.mean(tb_list)), 1) if tb_list else None
        st = _summarize_group(
            bname,
            [e["ret5"] for e in sub],
            [e["mae5"] for e in sub],
            {"touch_mid_prob": touch_prob, "avg_bars_to_mid": avg_bars},
        )
        rows.append(st)

    strong_row = rows[0]
    weak_row = rows[2]
    all_touch = round(float(np.mean([e["touched"] for e in events]) * 100.0), 1) if events else None
    c_sum = strong_row if (strong_row.get("triggers") or 0) >= 3 else rows[1]
    return {
        "id": "factor_c",
        "name": "因子 C：单底背离摸中轨效应",
        "hypothesis": "绿柱明显缩短(<0.75)的强单底背离，向本级别布林中轨修复的概率显著高于弱缩柱",
        "primary_win_rate": strong_row.get("touch_mid_prob") if (strong_row.get("triggers") or 0) >= 3 else all_touch,
        "baseline_win_rate": weak_row.get("touch_mid_prob"),
        "summary_stat": c_sum,
        "rows": rows,
        "_events": events,  # 供因子 D 复用，对外输出前剥离
        "verdict": _verdict_with_sample("成立 ✅" if (strong_row.get("touch_mid_prob") or 0) >= 60.0 else "中性 🟡", c_sum),
    }


def eval_factor_d(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 D：该强不强极弱信号（单底背离后 5 根内未摸到中轨且转跌 → 随后 5/10 根破前低概率）"""
    c_ser, l_ser, hist_ser, mid_ser = ind["close"], ind["low"], ind["hist_s"], ind["mid"]
    c = c_ser.to_numpy(dtype=float)
    l = l_ser.to_numpy(dtype=float)
    h = ind["high"].to_numpy(dtype=float)
    hist = hist_ser.fillna(0.0).to_numpy(dtype=float)
    mid = mid_ser.to_numpy(dtype=float)

    weak_fail_pts = []
    last_i = -15
    for i in range(35, len(ind) - 16):
        if i - last_i < 6:
            continue
        if hist[i - 1] < 0 and hist[i] >= 0:
            res = rules_engine.detect_single_bottom_divergence(
                c_ser.iloc[: i + 1], l_ser.iloc[: i + 1], hist_ser.iloc[: i + 1], mid_ser.iloc[: i + 1]
            )
            if res.get("status") in ("强单底背离", "弱单底背离"):
                heap_low = float(np.min(l[max(0, i - 6) : i + 1]))
                # 观察随后第1..5根是否从未摸到动态中轨，且在第5根(或第3-5根转头时)收盘低于前低附近
                touched_5 = any((not np.isnan(mid[i + k])) and h[i + k] >= mid[i + k] * 0.9985 for k in range(1, 6))
                if not touched_5 and c[i + 5] < c[i + 4]:
                    weak_fail_pts.append((i + 5, heap_low))
                    last_i = i

    rows = []
    for hz in (5, 10):
        new_low_hits, rets, maes = [], [], []
        for idx, ref_low in weak_fail_pts:
            if idx + hz >= len(c):
                continue
            broke = float(np.min(l[idx + 1 : idx + hz + 1])) < ref_low
            new_low_hits.append(1.0 if broke else 0.0)
            r, m = _forward_ret_and_mae(c, l, h, idx, hz, direction=-1)  # 空头视角检验下跌中继
            if r is not None:
                rets.append(r); maes.append(m)
        brk_prob = round(float(np.mean(new_low_hits) * 100.0), 1) if new_low_hits else None
        st = _summarize_group(f"未摸中轨拐头后 {hz} 根破新低(空头视角)", rets, maes, {"break_new_low_prob": brk_prob})
        rows.append(st)

    r10 = rows[1] if len(rows) > 1 else rows[0]
    return {
        "id": "factor_d",
        "name": "因子 D：该强不强（下跌中继极弱预警）",
        "hypothesis": "单底背离后 5 根内未能摸到中轨就掉头，极易演变为下跌中继并在未来 5-10 根再破新低",
        "primary_win_rate": r10.get("break_new_low_prob"),
        "summary_stat": r10,
        "rows": rows,
        "verdict": _verdict_with_sample("预警有效 ✅" if (r10.get("break_new_low_prob") or 0) >= 55.0 else "中性 🟡", r10),
    }


def eval_factor_e(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 E：支撑二次衰减律（首次回踩中轨/下轨 vs 短时间二次回踩同轨位，比较 5 根反弹胜率）"""
    c = ind["close"].to_numpy(dtype=float)
    l = ind["low"].to_numpy(dtype=float)
    h = ind["high"].to_numpy(dtype=float)
    mid = ind["mid"].to_numpy(dtype=float)
    lo = ind["lower"].to_numpy(dtype=float)

    first_rets, first_maes = [], []
    second_rets, second_maes = [], []

    for band_name, band in (("中轨", mid), ("下轨", lo)):
        last_touch = -99
        touch_cnt = 0
        max_since = 0.0
        for i in range(25, len(ind) - 6):
            bpx = band[i]
            if np.isnan(bpx) or bpx <= 0:
                continue
            max_since = max(max_since, c[i])
            if last_touch > 0 and ((i - last_touch) > 20 or (max_since / max(band[last_touch], 1e-6) - 1.0) >= 0.025):
                touch_cnt = 0
            # 回踩定义：前期收在轨上方或近轨，本根下探接近或刺穿轨位后未彻底崩溃
            is_pullback = (l[i] <= bpx * 1.003) and (c[i - 1] >= band[i - 1] * 0.992)
            if is_pullback and (i - last_touch) >= 3:
                touch_cnt += 1
                last_touch = i
                max_since = c[i]
                r5, m5 = _forward_ret_and_mae(c, l, h, i, 5, direction=1)
                if r5 is not None:
                    if touch_cnt == 1:
                        first_rets.append(r5); first_maes.append(m5)
                    else:
                        second_rets.append(r5); second_maes.append(m5)

    r_first = _summarize_group("首次回踩中/下轨 · 5根反弹", first_rets, first_maes)
    r_second = _summarize_group("二次及以上回踩同轨位 · 5根反弹", second_rets, second_maes)
    wr1 = r_first.get("win_rate") or 0.0
    wr2 = r_second.get("win_rate") or 0.0
    return {
        "id": "factor_e",
        "name": "因子 E：支撑二次衰减律",
        "hypothesis": "同一动态支撑轨（中轨/下轨）首次回踩反弹胜率高于短时二次回踩（二次易击穿）",
        "primary_win_rate": r_first.get("win_rate"),
        "baseline_win_rate": r_second.get("win_rate"),
        "summary_stat": r_first,
        "rows": [r_first, r_second],
        "verdict": _verdict_with_sample("衰减规律成立 ✅" if wr1 > wr2 + 2.0 else "两轮胜率接近 🟡", r_first),
    }


def eval_factor_f(ind: pd.DataFrame) -> Dict[str, Any]:
    """因子 F：水下超涨警示（收盘站上中轨，但灵敏版 MACD 双线仍在零轴下方 → 3/5 根跌回中轨下概率）"""
    c = ind["close"].to_numpy(dtype=float)
    l = ind["low"].to_numpy(dtype=float)
    h = ind["high"].to_numpy(dtype=float)
    mid = ind["mid"].to_numpy(dtype=float)
    df_f = ind["dif_f"].to_numpy(dtype=float)
    de_f = ind["dea_f"].to_numpy(dtype=float)

    sig_idx = []
    last_i = -10
    for i in range(25, len(ind) - 6):
        if np.isnan(mid[i]) or np.isnan(mid[i - 1]):
            continue
        cross_up = (c[i] > mid[i]) and (c[i - 1] <= mid[i - 1])
        fast_underwater = (df_f[i] < 0) and (de_f[i] < 0)
        if cross_up and fast_underwater and (i - last_i >= 4):
            sig_idx.append(i)
            last_i = i

    rows = []
    for hz in (3, 5):
        fall_hits, rets, maes = [], [], []
        for idx in sig_idx:
            if idx + hz >= len(c):
                continue
            fell_back = any((not np.isnan(mid[idx + k])) and c[idx + k] < mid[idx + k] for k in range(1, hz + 1))
            fall_hits.append(1.0 if fell_back else 0.0)
            r, m = _forward_ret_and_mae(c, l, h, idx, hz, direction=-1)  # 空头视角看回落幅度
            if r is not None:
                rets.append(r); maes.append(m)
        prob = round(float(np.mean(fall_hits) * 100.0), 1) if fall_hits else None
        rows.append(_summarize_group(f"未来 {hz} 根内跌回中轨下方", rets, maes, {"fall_back_prob": prob}))

    r5 = rows[1] if len(rows) > 1 else rows[0]
    return {
        "id": "factor_f",
        "name": "因子 F：水下超涨回落警示",
        "hypothesis": "站上中轨但灵敏版 MACD 快慢线仍完全在水下，属于水下超涨，短期易回落中轨下方",
        "primary_win_rate": r5.get("fall_back_prob"),
        "summary_stat": r5,
        "rows": rows,
        "verdict": _verdict_with_sample("警示有效 ✅" if (r5.get("fall_back_prob") or 0) >= 50.0 else "中性偏弱 🟡", r5),
    }


def run_all_factors(df: pd.DataFrame, params: Dict[str, Any]) -> Dict[str, Any]:
    ind = compute_indicator_frame(df, params)
    fa = eval_factor_a(ind)
    fb = eval_factor_b(ind)
    fc = eval_factor_c(ind)
    fc.pop("_events", None)
    fd = eval_factor_d(ind)
    fe = eval_factor_e(ind)
    ff = eval_factor_f(ind)

    factors = [fa, fb, fc, fd, fe, ff]
    chart_bars = [
        {
            "id": f["id"],
            "label": f["name"].split("：")[0] + "·" + f["name"].split("：")[1][:6],
            "win_rate": f.get("primary_win_rate") or 0.0,
            "baseline_rate": f.get("baseline_win_rate"),
            "triggers": (f.get("summary_stat") or {}).get("triggers", 0),
        }
        for f in factors
    ]
    return {"factors": factors, "chart": chart_bars, "ind_frame": ind}
