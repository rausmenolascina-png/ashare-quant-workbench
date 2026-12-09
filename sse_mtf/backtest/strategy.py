"""波段策略回测引擎（含交易成本与 Buy&Hold 基准对比）+ 牛/熊/震荡三工况绩效拆解"""
import math
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .. import rules_engine
from . import factors

DEFAULT_STRATEGY_CFG: Dict[str, Any] = {
    "use_factor_a": True,        # 水上多头回踩下轨/中轨买点
    "use_factor_c": True,        # 单底/双底背离反弹买点
    "use_trend_entry": False,    # 震荡市反复追高易磨损，默认关闭趋势追涨；可手动勾选对比
    "use_decay_filter": True,    # 过滤二次及以上支撑回踩防击穿
    "use_factor_f_exit": True,   # 水下超涨警示兑现/离场
    "use_mid_target": True,      # 水下背离反弹触及中轨按纪律止盈
}


def _bars_per_year(tf: str) -> float:
    return {
        "1M": 12.0,
        "1W": 52.0,
        "1D": 242.0,
        "120m": 484.0,
        "60m": 968.0,
        "30m": 1936.0,
        "15m": 3872.0,
    }.get(tf, 242.0)


def classify_market_regimes(df: pd.DataFrame, tf: str = "1D") -> List[str]:
    """按长期均线斜率与滚动累计涨跌幅切分为 bull(单边牛市) / bear(单边熊市) / range(宽幅震荡市)"""
    c = pd.to_numeric(df["close"], errors="coerce").astype(float)
    win = 60 if tf == "1D" else (26 if tf == "1W" else (12 if tf == "1M" else 120))
    thr = 0.06 if tf in ("1D", "1W", "1M") else 0.035

    ma = c.rolling(win, min_periods=max(10, win // 3)).mean()
    ret_w = c / c.shift(win) - 1.0
    ma_slope = (ma / ma.shift(max(5, win // 6)) - 1.0)

    out = []
    for i in range(len(c)):
        rw = ret_w.iloc[i]
        ms = ma_slope.iloc[i]
        mv = ma.iloc[i]
        if pd.isna(rw) or pd.isna(mv):
            out.append("range")
        elif rw >= thr and (pd.isna(ms) or ms > 0.01) and c.iloc[i] >= mv * 0.99:
            out.append("bull")
        elif rw <= -thr and (pd.isna(ms) or ms < -0.01) and c.iloc[i] <= mv * 1.01:
            out.append("bear")
        else:
            out.append("range")
    return out


def compute_perf_stats(bar_rets: np.ndarray, tf: str, trade_pnls: Optional[List[float]] = None) -> Dict[str, Any]:
    """计算年化收益、夏普、卡玛、最大回撤、胜率与盈亏比"""
    n = len(bar_rets)
    bpy = _bars_per_year(tf)
    if n < 2:
        return {
            "total_ret_pct": 0.0, "ann_ret_pct": 0.0, "sharpe": 0.0,
            "calmar": 0.0, "max_dd_pct": 0.0, "win_rate": 0.0, "payoff_ratio": 0.0,
            "trade_count": 0, "bars": n,
        }
    eq = np.cumprod(1.0 + bar_rets)
    tot_ret = float(eq[-1] - 1.0)
    years = max(n / bpy, 1e-4)
    ann_ret = (eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0

    std = float(np.std(bar_rets, ddof=1)) if n > 2 else 0.0
    mean_r = float(np.mean(bar_rets))
    sharpe = (mean_r / std * math.sqrt(bpy)) if std > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / peak - 1.0
    max_dd = float(np.min(dd))  # negative
    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    pnls = trade_pnls or []
    t_cnt = len(pnls)
    if t_cnt > 0:
        pa = np.array(pnls, dtype=float)
        wr = float(np.mean(pa > 0) * 100.0)
        w = pa[pa > 0]
        l = pa[pa < 0]
        aw = float(np.mean(w)) if len(w) else 0.0
        al = float(abs(np.mean(l))) if len(l) else 0.0
        pr = round(aw / al, 2) if al > 1e-8 else (9.99 if aw > 0 else 0.0)
    else:
        wr = float(np.mean(bar_rets > 0) * 100.0)
        pr = 0.0

    return {
        "total_ret_pct": round(tot_ret * 100.0, 2),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "win_rate": round(wr, 1),
        "payoff_ratio": pr,
        "trade_count": t_cnt,
        "bars": n,
    }


def _precompute_div_flags(ind: pd.DataFrame) -> np.ndarray:
    """在完成的绿柱堆终点处调用 rules_engine.detect_single_bottom_divergence，生成因果背离掩码"""
    n = len(ind)
    flags = np.zeros(n, dtype=int)  # 0=无, 1=弱背离, 2=强背离
    c_s, l_s, h_s, m_s = ind["close"], ind["low"], ind["hist_s"], ind["mid"]
    hist = h_s.fillna(0.0).to_numpy(dtype=float)
    for i in range(35, n):
        if hist[i - 1] < 0 and hist[i] >= 0:
            res = rules_engine.detect_single_bottom_divergence(
                c_s.iloc[: i + 1], l_s.iloc[: i + 1], h_s.iloc[: i + 1], m_s.iloc[: i + 1]
            )
            if res["status"] == "强单底背离":
                flags[i] = 2
            elif res["status"] == "弱单底背离":
                flags[i] = 1
    return flags


def run_swing_strategy(
    df: pd.DataFrame,
    params: Dict[str, Any],
    tf: str = "1D",
    cost_bps: float = 2.0,
    strategy_cfg: Optional[Dict[str, Any]] = None,
    ind_pre: Optional[pd.DataFrame] = None,
    start_bar: int = 30,
) -> Dict[str, Any]:
    """运行多因子组合波段策略并对比 Buy & Hold 及三工况绩效（严格信号确认在 i 收盘、仓位生效于 i+1）"""
    scfg = dict(DEFAULT_STRATEGY_CFG)
    if strategy_cfg:
        scfg.update(strategy_cfg)

    ind = ind_pre if ind_pre is not None else factors.compute_indicator_frame(df, params)
    n = len(ind)
    if n < 50:
        raise ValueError("回测 K 线数量不足 50 根，请扩大时间区间")

    c = ind["close"].to_numpy(dtype=float)
    l = ind["low"].to_numpy(dtype=float)
    mid = ind["mid"].to_numpy(dtype=float)
    lo = ind["lower"].to_numpy(dtype=float)
    up = ind["upper"].to_numpy(dtype=float)
    dif_s = ind["dif_s"].to_numpy(dtype=float)
    dea_s = ind["dea_s"].to_numpy(dtype=float)
    dif_f = ind["dif_f"].to_numpy(dtype=float)
    dea_f = ind["dea_f"].to_numpy(dtype=float)
    hist_f = ind["hist_f"].to_numpy(dtype=float)
    zs = ind["zero_state"].tolist()
    dts = ind["dt_str"].astype(str).tolist()
    div_flags = _precompute_div_flags(ind) if scfg["use_factor_c"] else np.zeros(n, dtype=int)

    cost_rate = max(0.0, float(cost_bps)) / 10000.0
    pos = np.zeros(n, dtype=float)
    cur_pos = 0
    entry_mode = ""
    entry_px = 0.0
    entry_bar = -1
    touched_mid_since_div = False

    # 追踪中/下轨回踩衰减计数（同 factors.eval_factor_e 逻辑）
    mid_touch_cnt, last_mid_touch, max_away_mid = 0, -99, 0.0
    trade_pnls: List[float] = []
    trades: List[Dict[str, Any]] = []

    st_idx = max(30, int(start_bar))
    for i in range(st_idx, n - 1):
        if np.isnan(mid[i]) or np.isnan(lo[i]):
            pos[i + 1] = cur_pos
            continue

        # 更新中轨测试次数衰减
        max_away_mid = max(max_away_mid, c[i])
        if last_mid_touch > 0 and ((i - last_mid_touch) > 20 or (max_away_mid / max(mid[last_mid_touch], 1e-6) - 1.0) >= 0.025):
            mid_touch_cnt = 0
        if (l[i] <= mid[i] * 1.003) and (c[i - 1] >= mid[i - 1] * 0.992) and (i - last_mid_touch) >= 3:
            mid_touch_cnt += 1
            last_mid_touch = i
            max_away_mid = c[i]

        z_now = zs[i]
        in_water_bull = z_now in ("水上高位", "水上贴近零轴")
        fast_bull = (dif_f[i] > 0) or (dif_f[i] > dea_f[i] and hist_f[i] > hist_f[i - 1])
        fast_under = (dif_f[i] < 0) and (dea_f[i] < 0)

        if cur_pos == 0:
            buy_reason = ""
            # 1) 因子 A：水上多头回踩下轨 / 首次回踩中轨
            if scfg["use_factor_a"] and in_water_bull:
                pull_lower = l[i] <= lo[i] * 1.003 and c[i] >= lo[i] * 0.994
                pull_mid = (l[i] <= mid[i] * 1.003) and (c[i] >= mid[i] * 0.998)
                decay_ok = (not scfg["use_decay_filter"]) or (mid_touch_cnt <= 1)
                if pull_lower or (pull_mid and decay_ok and fast_bull):
                    buy_reason = "因子A:水上回踩支撑"

            # 2) 因子 C：水下强单底背离反弹
            if not buy_reason and scfg["use_factor_c"] and div_flags[i] >= 1:
                if div_flags[i] == 2 or fast_bull:
                    buy_reason = "因子C:单底背离修复"

            # 3) 趋势跟随：有效站稳中轨且稳定/灵敏同步健康
            if not buy_reason and scfg["use_trend_entry"]:
                if c[i] > mid[i] and (dif_s[i] > dea_s[i]) and ((dif_f[i] > 0 and dea_f[i] > 0) or in_water_bull):
                    buy_reason = "趋势:站稳中轨"

            if buy_reason:
                cur_pos = 1
                entry_mode = buy_reason
                entry_px = c[i] * (1.0 + cost_rate)
                entry_bar = i
                touched_mid_since_div = (c[i] >= mid[i])
        else:
            if c[i] >= mid[i] * 0.998:
                touched_mid_since_div = True
            exit_reason = ""
            # 1) 因子 C 背离反弹触及中轨止盈（若稳定版仍水下）
            if entry_mode.startswith("因子C") and scfg["use_mid_target"] and c[i] >= mid[i] and dif_s[i] < 0:
                exit_reason = "因子C:摸中轨止盈"
            # 2) 因子 D 该强不强（背离后 5 根未摸中轨拐头破位）
            elif entry_mode.startswith("因子C") and (i - entry_bar) >= 5 and (not touched_mid_since_div) and c[i] < c[i - 1]:
                exit_reason = "因子D:极弱防中继止损"
            # 3) 因子 F 水下超涨跌回中轨下
            elif scfg["use_factor_f_exit"] and fast_under and c[i] < mid[i] and c[i - 1] >= mid[i - 1]:
                exit_reason = "因子F:水下超涨回落"
            # 4) 破中轨 / 水下深度空头离场
            elif z_now == "水下深度空头" and c[i] < mid[i] * 0.992 and not entry_mode.startswith("因子C"):
                exit_reason = "水下空头破位离场"
            elif entry_mode.startswith("趋势") and c[i] < mid[i] * 0.992 and dif_f[i] < dea_f[i]:
                exit_reason = "跌破中轨离场"
            # 5) 乖离上轨缩量/动能拐头兑现
            elif c[i] >= up[i] * 1.003 and hist_f[i] < hist_f[i - 1] and c[i] < c[i - 1]:
                exit_reason = "上轨动能钝化止盈"

            if exit_reason:
                exit_px = c[i] * (1.0 - cost_rate)
                pnl_pct = (exit_px / max(entry_px, 1e-6) - 1.0) * 100.0
                trade_pnls.append(pnl_pct)
                trades.append({
                    "entry_dt": dts[entry_bar],
                    "exit_dt": dts[i],
                    "entry_px": round(c[entry_bar], 2),
                    "exit_px": round(c[i], 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "entry_reason": entry_mode,
                    "exit_reason": exit_reason,
                })
                cur_pos = 0
                entry_mode = ""

        pos[i + 1] = cur_pos

    # 切出有效评估窗口 [st_idx:]
    sub_c = c[st_idx:]
    sub_pos = pos[st_idx:]
    sub_dts = dts[st_idx:]
    raw_rets = np.zeros(len(sub_c), dtype=float)
    raw_rets[1:] = sub_c[1:] / np.maximum(sub_c[:-1], 1e-8) - 1.0

    # 计算每次开/平仓双边万分之 cost_bps 交易成本
    pos_changes = np.abs(np.diff(sub_pos, prepend=0.0))
    strat_rets = sub_pos * raw_rets - pos_changes * cost_rate
    bh_rets = raw_rets

    # 若末期仍持仓，记入未实现浮动一笔用于胜率统计
    eval_pnls = list(trade_pnls)
    if cur_pos == 1 and entry_px > 0:
        eval_pnls.append(((c[-1] * (1.0 - cost_rate)) / entry_px - 1.0) * 100.0)

    strat_perf = compute_perf_stats(strat_rets, tf, eval_pnls)
    bh_perf = compute_perf_stats(bh_rets, tf, None)
    strat_perf["excess_ret_pct"] = round(strat_perf["total_ret_pct"] - bh_perf["total_ret_pct"], 2)

    strat_eq = np.cumprod(1.0 + strat_rets)
    bh_eq = np.cumprod(1.0 + bh_rets)
    strat_dd = (strat_eq / np.maximum.accumulate(np.insert(strat_eq, 0, 1.0))[1:] - 1.0) * 100.0
    bh_dd = (bh_eq / np.maximum.accumulate(np.insert(bh_eq, 0, 1.0))[1:] - 1.0) * 100.0

    # 三工况拆解绩效（单边牛市 / 单边熊市 / 宽幅震荡市）
    regimes_full = classify_market_regimes(ind, tf=tf)
    regimes_sub = regimes_full[st_idx:]
    regime_labels = {"bull": "🐂 单边牛市", "bear": "🐻 单边熊市", "range": "⚖ 宽幅震荡市"}
    regime_table = []
    for rk in ("bull", "bear", "range"):
        mask = np.array([x == rk for x in regimes_sub], dtype=bool)
        if int(np.sum(mask)) < 5:
            regime_table.append({
                "regime": rk, "label": regime_labels[rk], "bars": int(np.sum(mask)),
                "bar_share_pct": round(float(np.mean(mask) * 100.0), 1),
                "strat_ret_pct": 0.0, "bh_ret_pct": 0.0, "excess_pct": 0.0,
                "strat_sharpe": 0.0, "strat_max_dd_pct": 0.0, "bh_max_dd_pct": 0.0,
                "win_rate": 0.0, "trade_count": 0,
            })
            continue
        sr = strat_rets[mask]
        br = bh_rets[mask]
        sp = compute_perf_stats(sr, tf, None)
        bp = compute_perf_stats(br, tf, None)
        # 归属到该工况的平仓交易
        sub_tr = [
            t["pnl_pct"] for t in trades
            if any(sub_dts[j] == t["entry_dt"] and regimes_sub[j] == rk for j in range(len(sub_dts)))
        ]
        tr_wr = round(float(np.mean(np.array(sub_tr) > 0) * 100.0), 1) if sub_tr else sp["win_rate"]
        regime_table.append({
            "regime": rk,
            "label": regime_labels[rk],
            "bars": int(np.sum(mask)),
            "bar_share_pct": round(float(np.mean(mask) * 100.0), 1),
            "strat_ret_pct": sp["total_ret_pct"],
            "bh_ret_pct": bp["total_ret_pct"],
            "excess_pct": round(sp["total_ret_pct"] - bp["total_ret_pct"], 2),
            "strat_sharpe": sp["sharpe"],
            "strat_max_dd_pct": sp["max_dd_pct"],
            "bh_max_dd_pct": bp["max_dd_pct"],
            "win_rate": tr_wr,
            "trade_count": len(sub_tr),
        })

    # 下采样曲线点至最多 400 点，保持图表轻盈丝滑
    step = max(1, len(sub_dts) // 400)
    idx_plot = list(range(0, len(sub_dts), step))
    if idx_plot[-1] != len(sub_dts) - 1:
        idx_plot.append(len(sub_dts) - 1)

    bear_row = next((r for r in regime_table if r["regime"] == "bear"), None)
    range_row = next((r for r in regime_table if r["regime"] == "range"), None)
    bull_row = next((r for r in regime_table if r["regime"] == "bull"), None)
    trend_on = bool(scfg.get("use_trend_entry"))
    dd_saved = round(abs(bh_perf["max_dd_pct"]) - abs(strat_perf["max_dd_pct"]), 1)

    bear_ex = (bear_row or {}).get("excess_pct") or 0.0
    range_ret = (range_row or {}).get("strat_ret_pct") or 0.0
    tot_ret = strat_perf["total_ret_pct"]
    bh_tot = bh_perf["total_ret_pct"]

    if not trend_on:
        if range_ret < -5.0:
            headline = (
                f"白话体检结论：策略总收益 {tot_ret:+.2f}%（沪指基准 {bh_tot:+.2f}%），"
                f"熊市防守超额 {bear_ex:+.2f}%、最大回撤 {strat_perf['max_dd_pct']:.2f}% 优于基准，"
                f"但宽幅震荡期仍回撤 {range_ret:.2f}%，切勿仅靠日/周线做震荡波段，请搭配「上证多周期」箱体下沿与情绪门禁使用。"
            )
        else:
            headline = (
                f"白话体检结论：策略总收益 {tot_ret:+.2f}%（沪指基准 {bh_tot:+.2f}%），"
                f"最大回撤 {strat_perf['max_dd_pct']:.2f}%（基准 {bh_perf['max_dd_pct']:.2f}%），"
                f"{'熊市避险表现突出，' if bear_ex > 5.0 else ''}震荡与防守期整体控制稳健。"
            )
    else:
        headline = (
            f"白话体检结论：当前开启“站稳中轨趋势追涨”（总收益 {tot_ret:+.2f}% vs 基准 {bh_tot:+.2f}%），"
            "注意历史显示宽幅震荡市中轨反复穿刺容易增加无效交易与磨损，建议对比「稳健避险低吸模式」。"
        )

    bullets: List[str] = []
    if bear_row and bear_row["bars"] >= 5:
        if bear_row["excess_pct"] >= 3.0:
            bullets.append(
                f"🐻 熊市避险力突出：策略收益 {bear_row['strat_ret_pct']:+.2f}% vs 沪指 {bear_row['bh_ret_pct']:+.2f}%（超额 {bear_row['excess_pct']:+.2f}%），有效躲开主跌段。"
            )
        else:
            bullets.append(
                f"🐻 熊市表现：策略收益 {bear_row['strat_ret_pct']:+.2f}% vs 沪指 {bear_row['bh_ret_pct']:+.2f}%（超额 {bear_row['excess_pct']:+.2f}%）。"
            )
    bullets.append(
        f"🛡 回撤对比：策略最大回撤 {strat_perf['max_dd_pct']:.2f}%（沪指 {bh_perf['max_dd_pct']:.2f}%，{'少回撤 ' + str(dd_saved) + '%' if dd_saved > 0 else '回撤差 ' + str(dd_saved) + '%'}），夏普 {strat_perf['sharpe']} vs 基准 {bh_perf['sharpe']}。"
    )
    if range_row and range_row["bars"] >= 5:
        if range_ret < -5.0:
            bullets.append(
                f"⚠ 震荡市磨损偏大：收益 {range_row['strat_ret_pct']:+.2f}%（基准 {range_row['bh_ret_pct']:+.2f}%，超额 {range_row['excess_pct']:+.2f}%），"
                "说明纯日线/周线规则在宽幅箱体里容易反复止损；震荡期请改用「上证多周期」的箱体下沿低吸+情绪温度门禁。"
            )
        elif range_ret <= 5.0:
            bullets.append(
                f"⚖ 震荡市基本持平：收益 {range_row['strat_ret_pct']:+.2f}%（基准 {range_row['bh_ret_pct']:+.2f}%），总体以控制波动为主。"
            )
        else:
            bullets.append(
                f"⚖ 震荡市正收益：收益 {range_row['strat_ret_pct']:+.2f}%（基准 {range_row['bh_ret_pct']:+.2f}%，超额 {range_row['excess_pct']:+.2f}%）。"
            )
    if bull_row and bull_row["bars"] >= 5 and bull_row["excess_pct"] < -3.0:
        bullets.append(
            f"🐂 单边牛市提示：避险过滤下主升浪收益 {bull_row['strat_ret_pct']:+.2f}%（跑输基准 {abs(bull_row['excess_pct']):.1f}%）；"
            "周线大反转确认后可顺势放开主线仓位。"
        )

    plain_diagnosis = {
        "mode": "defensive" if not trend_on else "full_trend",
        "mode_label": "🛡 稳健避险低吸模式（推荐）" if not trend_on else "⚔ 全规则对比模式（含趋势追涨）",
        "headline": headline,
        "bullets": bullets,
    }

    return {
        "strategy_perf": strat_perf,
        "benchmark_perf": bh_perf,
        "regime_breakdown": regime_table,
        "plain_diagnosis": plain_diagnosis,
        "trades_tail": trades[-25:][::-1],
        "curves": {
            "dates": [sub_dts[j] for j in idx_plot],
            "strategy_nav": [round(float(strat_eq[j]), 4) for j in idx_plot],
            "benchmark_nav": [round(float(bh_eq[j]), 4) for j in idx_plot],
            "strategy_dd": [round(float(strat_dd[j]), 2) for j in idx_plot],
            "benchmark_dd": [round(float(bh_dd[j]), 2) for j in idx_plot],
        },
        "eval_start": sub_dts[0],
        "eval_end": sub_dts[-1],
    }
