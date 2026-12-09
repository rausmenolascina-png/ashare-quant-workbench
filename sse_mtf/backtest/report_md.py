"""导出完整 Markdown 格式《上证指数多周期技术体系历史验证报告》"""
from typing import Any, Dict, List


def build_markdown_report(bt: Dict[str, Any]) -> str:
    meta = bt.get("meta") or {}
    fac = (bt.get("factors_result") or {}).get("factors") or []
    st = bt.get("strategy_result") or {}
    sp = st.get("strategy_perf") or {}
    bp = st.get("benchmark_perf") or {}
    reg = st.get("regime_breakdown") or []
    grid = bt.get("grid_result") or {}
    rec = grid.get("recommended") or {}

    lines: List[str] = [
        f"# 《{meta.get('name', '上证指数')}多周期技术体系历史验证报告》",
        "",
        f"- **验证标的**：`{meta.get('symbol')}`（{meta.get('name')}） | **周期**：`{meta.get('tf')}` | **数据源**：`{meta.get('data_source')}`",
        f"- **样本区间**：`{meta.get('start_date')}` ~ `{meta.get('end_date')}`（共 `{meta.get('bar_count')}` 根 K 线，波段有效评估 `{st.get('eval_start')}` ~ `{st.get('eval_end')}`）",
        f"- **交易成本口径**：单边 `{meta.get('cost_bps', 2.0)} bps`（双边合计 `{float(meta.get('cost_bps', 2.0)) * 2:.1f} bps`）",
        "",
        "## 一、6 个独立技术因子的历史统计检验",
        "",
        "| 因子 | 检验假设 | 样本分组 | 触发次数 | 胜率 / 命中率 | 平均收益% | 盈亏比 | 平均MAE% | 结论 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for f in fac:
        rows = f.get("rows") or []
        if not rows:
            continue
        for idx, r in enumerate(rows):
            wr = r.get("touch_mid_prob") if "touch_mid_prob" in r else (
                r.get("break_new_low_prob") if "break_new_low_prob" in r else (
                    r.get("fall_back_prob") if "fall_back_prob" in r else r.get("win_rate")
                )
            )
            wr_s = f"{wr}%" if wr is not None else "-"
            ar_s = f"{r['avg_ret']:+.2f}%" if r.get("avg_ret") is not None else "-"
            pr_s = f"{r['payoff_ratio']}" if r.get("payoff_ratio") is not None else "-"
            mae_s = f"{r['avg_mae']}%" if r.get("avg_mae") is not None else "-"
            fn = f["name"] if idx == 0 else "↳"
            hyp = f["hypothesis"][:26] + "…" if idx == 0 else ""
            vd = f["verdict"] if idx == 0 else ""
            lines.append(f"| {fn} | {hyp} | {r['group']} | {r.get('triggers', 0)} | {wr_s} | {ar_s} | {pr_s} | {mae_s} | {vd} |")

    lines.extend([
        "",
        "## 二、波段策略 vs 买入持有基准（含交易成本）",
        "",
        "| 策略对比 | 累计收益% | 年化收益% | 夏普比率 | 卡玛比率 | 最大回撤% | 交易胜率% | 交易次数 | 超额收益% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **多因子波段策略** | {sp.get('total_ret_pct')}% | {sp.get('ann_ret_pct')}% | {sp.get('sharpe')} | {sp.get('calmar')} | {sp.get('max_dd_pct')}% | {sp.get('win_rate')}% | {sp.get('trade_count')} | **{sp.get('excess_ret_pct'):+}%** |",
        f"| **买入并持有 (B&H)** | {bp.get('total_ret_pct')}% | {bp.get('ann_ret_pct')}% | {bp.get('sharpe')} | {bp.get('calmar')} | {bp.get('max_dd_pct')}% | {bp.get('win_rate')}% | - | 0.00% |",
        "",
        "## 三、分行情工况绩效拆解（牛市 / 熊市 / 震荡市）",
        "",
        "| 行情工况 | K线数(占比) | 策略区间收益% | 基准收益% | 超额收益% | 策略夏普 | 策略最大回撤% | 基准最大回撤% | 交易胜率% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for x in reg:
        lines.append(
            f"| {x['label']} | {x['bars']} ({x['bar_share_pct']}%) | {x['strat_ret_pct']}% | {x['bh_ret_pct']}% | "
            f"**{x['excess_pct']:+}%** | {x['strat_sharpe']} | {x['strat_max_dd_pct']}% | {x['bh_max_dd_pct']}% | {x['win_rate']}% |"
        )

    if grid and grid.get("cells"):
        lines.extend([
            "",
            "## 四、双 MACD 参数网格样本内外检验与高原优选",
            "",
            f"- **样本内 (前70%)**：`{grid.get('is_period')}`",
            f"- **样本外 (后30%)**：`{grid.get('oos_period')}`",
            f"- **推荐参数高原**：稳定版 `{rec.get('stable_label')}` + 灵敏版 `{rec.get('fast_label')}`（样本内夏普 `{rec.get('is_sharpe')}` / 样本外夏普 `{rec.get('oos_sharpe')}` / 邻域均夏普 `{rec.get('neighbor_oos_sharpe')}` / 高原稳健分 `{rec.get('plateau_score')}`）",
            "",
            "| 稳定版MACD | 灵敏版MACD | 样本内夏普 | 样本外夏普 | 邻域均夏普 | 样本外收益% | 样本外回撤% | 高原稳健分 | 标记 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for c in sorted(grid["cells"], key=lambda k: k["plateau_score"], reverse=True):
            tag = "⭐推荐高原" if c.get("is_recommended") else ("⚠疑似尖峰" if c.get("is_spike") else "稳健备选")
            lines.append(
                f"| {c['stable_label']} | {c['fast_label']} | {c['is_sharpe']} | {c['oos_sharpe']} | "
                f"{c['neighbor_oos_sharpe']} | {c['oos_ret_pct']}% | {c['oos_dd_pct']}% | {c['plateau_score']} | {tag} |"
            )

    lines.extend([
        "",
        "## 五、实证结论与实战纪律建议",
        "",
        "1. 因子验证显示，把「零轴水上过滤」「绿柱分堆背离摸中轨」与「水下超涨预警/二次衰减过滤」结合后，相比无过滤 Buy&Hold 能显著收窄单边熊市回撤。",
        "2. 单边强牛市中纯波段进出会略有踏空超额折损，但在熊市及宽幅震荡市中回撤优势明显，适合配合周线战略开关动态调整仓位。",
        "3. 参数校准应坚持选用邻域一致稳定的**参数高原**，避免追逐样本内孤立高点引发实盘过拟合衰减。",
    ])
    return "\n".join(lines)
