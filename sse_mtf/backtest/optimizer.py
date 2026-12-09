"""双 MACD 参数网格敏感性测试、样本内外(70%/30%)划分与参数高原防过拟合优选"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from . import factors, strategy

STABLE_GRID: List[Tuple[int, int, int]] = [(12, 26, 9), (10, 22, 8), (15, 30, 9)]
FAST_GRID: List[Tuple[int, int, int]] = [(6, 13, 5), (5, 13, 5), (6, 19, 6), (8, 17, 6)]


def run_param_grid(
    df: pd.DataFrame,
    base_params: Dict[str, Any],
    tf: str = "1D",
    cost_bps: float = 2.0,
    strategy_cfg: Optional[Dict[str, Any]] = None,
    is_ratio: float = 0.70,
) -> Dict[str, Any]:
    """
    在样本内(前70%)与样本外(后30%)严格检验 3×4 双 MACD 网格，
    通过邻域稳健性(Plateau Score)过滤孤立尖峰，推荐参数高原。
    """
    n = len(df)
    if n < 120:
        raise ValueError("参数网格校验至少需要 120 根 K 线")

    split_idx = max(60, min(n - 35, int(round(n * is_ratio))))
    warmup = 45
    df_is = df.iloc[:split_idx].reset_index(drop=True)
    oos_slice_start = max(0, split_idx - warmup)
    df_oos = df.iloc[oos_slice_start:].reset_index(drop=True)
    oos_eval_start = split_idx - oos_slice_start

    cells: List[Dict[str, Any]] = []
    grid_oos_sharpe = np.zeros((len(STABLE_GRID), len(FAST_GRID)), dtype=float)

    for si, (sf, ss, ssig) in enumerate(STABLE_GRID):
        for fi, (ff, fs, fsig) in enumerate(FAST_GRID):
            p = dict(base_params)
            p.update({
                "macd_stable_fast": sf, "macd_stable_slow": ss, "macd_stable_signal": ssig,
                "macd_fast_fast": ff, "macd_fast_slow": fs, "macd_fast_signal": fsig,
            })
            res_is = strategy.run_swing_strategy(df_is, p, tf=tf, cost_bps=cost_bps, strategy_cfg=strategy_cfg, start_bar=30)
            res_oos = strategy.run_swing_strategy(df_oos, p, tf=tf, cost_bps=cost_bps, strategy_cfg=strategy_cfg, start_bar=oos_eval_start)
            sp_is = res_is["strategy_perf"]
            sp_oos = res_oos["strategy_perf"]
            bh_oos = res_oos["benchmark_perf"]

            grid_oos_sharpe[si, fi] = float(sp_oos["sharpe"])
            cells.append({
                "si": si,
                "fi": fi,
                "stable_label": f"({sf},{ss},{ssig})",
                "fast_label": f"({ff},{fs},{fsig})",
                "params": {
                    "macd_stable_fast": sf, "macd_stable_slow": ss, "macd_stable_signal": ssig,
                    "macd_fast_fast": ff, "macd_fast_slow": fs, "macd_fast_signal": fsig,
                },
                "is_sharpe": sp_is["sharpe"],
                "is_ret_pct": sp_is["total_ret_pct"],
                "is_dd_pct": sp_is["max_dd_pct"],
                "oos_sharpe": sp_oos["sharpe"],
                "oos_ret_pct": sp_oos["total_ret_pct"],
                "oos_dd_pct": sp_oos["max_dd_pct"],
                "oos_excess_pct": round(sp_oos["total_ret_pct"] - bh_oos["total_ret_pct"], 2),
                "oos_trades": sp_oos["trade_count"],
                "is_trades": sp_is["trade_count"],
            })

    # 计算邻域平均样本外夏普 + 高原稳健分（拒绝只看单一孤立尖峰）
    best_cell = None
    best_score = -1e9
    for cell in cells:
        si, fi = cell["si"], cell["fi"]
        nbrs = []
        for d_s in (-1, 0, 1):
            for d_f in (-1, 0, 1):
                ns, nf = si + d_s, fi + d_f
                if 0 <= ns < len(STABLE_GRID) and 0 <= nf < len(FAST_GRID) and not (d_s == 0 and d_f == 0):
                    nbrs.append(grid_oos_sharpe[ns, nf])
        nbr_avg = float(np.mean(nbrs)) if nbrs else cell["oos_sharpe"]
        gap = abs(cell["is_sharpe"] - cell["oos_sharpe"])
        # 高原分：兼顾样本外表现、邻域高原平滑度、样本内外一致性
        plateau_score = round(
            0.45 * cell["oos_sharpe"]
            + 0.35 * nbr_avg
            + 0.20 * (min(cell["is_sharpe"], cell["oos_sharpe"]) - 0.35 * gap),
            3,
        )
        is_spike = bool((cell["is_sharpe"] - cell["oos_sharpe"] >= 0.45) or (cell["oos_sharpe"] - nbr_avg >= 0.45))
        cell["neighbor_oos_sharpe"] = round(nbr_avg, 2)
        cell["plateau_score"] = plateau_score
        cell["is_spike"] = is_spike
        if plateau_score > best_score:
            best_score = plateau_score
            best_cell = cell

    for cell in cells:
        cell["is_recommended"] = bool(best_cell is not None and cell["si"] == best_cell["si"] and cell["fi"] == best_cell["fi"])

    return {
        "is_period": f"{df_is['dt_str'].iloc[0]} ~ {df_is['dt_str'].iloc[-1]} ({len(df_is)}根)",
        "oos_period": f"{df_oos['dt_str'].iloc[oos_eval_start]} ~ {df_oos['dt_str'].iloc[-1]} ({len(df_oos) - oos_eval_start}根)",
        "stable_labels": [f"({a},{b},{c})" for a, b, c in STABLE_GRID],
        "fast_labels": [f"({a},{b},{c})" for a, b, c in FAST_GRID],
        "cells": cells,
        "recommended": best_cell,
    }
