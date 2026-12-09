"""双引擎盘面解构报告生成（OpenAI兼容大模型 + 本地确定性规则兜底）与 Webhook 推送"""
import json
from typing import Any, Dict, List, Optional, Tuple
import requests

from .prompts import ANALYST_SYSTEM_PROMPT
from . import storage


def generate_local_rule_report(analysis: Dict[str, Any]) -> str:
    """无 API Key 或调用失败时，基于 8 周期状态机确定性输出严格同格式的 5 板块分析文本"""
    st = analysis.get("strategic") or {}
    matrix: List[Dict[str, Any]] = [r for r in (analysis.get("matrix") or []) if not r.get("empty")]
    by_tf = {r["tf"]: r for r in matrix}

    name = st.get("name", "上证指数")
    symbol = st.get("symbol", "000001.SH")
    px = st.get("price", "-")
    pct = st.get("pct", 0.0)
    w_sw = st.get("weekly_switch") or {}
    bull_tf = st.get("highest_bull_tf", "无(全周期水下)")

    d1 = by_tf.get("1D") or {}
    w1 = by_tf.get("1W") or {}
    m120 = by_tf.get("120m") or {}
    m60 = by_tf.get("60m") or {}
    m30 = by_tf.get("30m") or {}

    # 1. 大格局定性
    d1_zs = (d1.get("macd_stable") or {}).get("zero_state", "-")
    if w_sw.get("is_down_open"):
        nature = "周线向下开口未止，当前定性为「反弹/下跌结构中的修复」而非大反转"
    elif bull_tf in ("1M", "1W", "1D"):
        nature = f"大周期主导的「多头趋势/水上结构」（日线 {d1_zs}）"
    elif bull_tf in ("120m", "60m"):
        nature = f"中大级别主导的「反弹行情」（周线约束下重点看 {bull_tf} 生命线）"
    elif "水下" in str(d1_zs):
        nature = "多周期水下主导的「弱势震荡/寻底防御」"
    else:
        nature = "多周期零轴附近「箱体震荡分化」"

    sec1 = (
        f"1. 【大格局定性】：{name}（{symbol}）最新点位 {px}（{pct:+.2f}%），{nature}；"
        f"当前多头最高有效生命线级别为 **{bull_tf}**"
        + (f"（守住零轴反弹结构仍在，完全入水归零）。" if not str(bull_tf).startswith("无") else "（目前无中大级别水上防线，以防守控仓为主）。")
    )

    # 2. 多周期共振与反常扫描
    key_tfs = []
    for tf in ("1W", "1D", "120m", "60m", "30m"):
        rt = by_tf.get(tf)
        if not rt:
            continue
        ms = rt["macd_stable"]
        b = rt["boll"]
        t_names = [t["text"] for t in rt.get("tags", [])]
        if tf in ("1D", "120m", "60m") or any("背离" in x or "超涨" in x or "极弱" in x or "强拉" in x or "M顶" in x or "加油" in x for x in t_names):
            tag_str = "、".join(t_names[:3]) if t_names else "常态结构"
            key_tfs.append(
                f"   - **{rt['label']}**：稳定版 `{ms['zero_state']}`（DIF {ms['dif']} / {rt['zero_countdown']}），"
                f"布林 `{b['open_qual']}`（带宽分位 {b['bbw_pct_rank']}%），信号：{tag_str}。"
            )
    if not key_tfs:
        key_tfs.append("   - 暂无显著异常背离，各周期以震荡整理为主。")
    sec2 = "2. 【多周期共振与反常扫描】：\n" + "\n".join(key_tfs[:4])

    # 3. 动态支撑与压力（看线不看点）
    sups = st.get("supports") or []
    prss = st.get("pressures") or []
    def _fmt_lv(items, label):
        if not items:
            return f"{label}暂无明确参考位"
        parts = []
        for idx, it in enumerate(items[:2], 1):
            sl = it.get("slope") or 0.0
            dir_s = f"每根{'上移' if sl > 0 else '下移' if sl < 0 else '走平'}{abs(sl):.2f}"
            res_s = "·多维共振" if it.get("resonant") else ""
            dec_s = f"·{it['decay']}" if it.get("decay") and "二次" in it["decay"] else ""
            parts.append(f"第{idx}{label} `{it['name']}` **{it['price']}**（{dir_s}{res_s}{dec_s}）")
        return "；".join(parts)

    d1_mid = (d1.get("boll") or {}).get("mid")
    d1_proj = ((d1.get("boll") or {}).get("projections") or [{}])[0]
    proj_hint = f"日线中轨当前 {d1_mid}，下一根动态预演 {d1_proj.get('mid', '-')}" if d1_mid else "看线不看点"
    sec3 = (
        f"3. 【动态支撑与压力（看线不看点）】：\n"
        f"   - 支撑：{_fmt_lv(sups, '支撑')}\n"
        f"   - 压力：{_fmt_lv(prss, '压力')}\n"
        f"   - 动态轨位推演：{proj_hint}，严禁死守静态整数点位。"
    )

    # 4. 接下来双剧本推演
    first_prs = prss[0] if prss else {"name": "日线中轨", "price": d1_mid or px}
    first_sup = sups[0] if sups else {"name": "箱体下沿", "price": (d1.get("box") or {}).get("box_low") or px}
    life_tf = bull_tf if not str(bull_tf).startswith("无") else "60m"
    sec4 = (
        f"4. 【接下来双剧本推演】：\n"
        f"   - **偏强剧本**：放量（量比≥1.2）站稳 `{first_prs['name']}({first_prs['price']})`，"
        f"且 `{life_tf}` 稳定版 MACD 保持水上或做出双底背离向上传导 → 上看第二压力 {prss[1]['price'] if len(prss) > 1 else '布林上轨'}。\n"
        f"   - **偏弱剧本**：在 `{first_prs['name']}` 缩量滞涨或 `{life_tf}` 快慢线跌破零轴入水、有效跌破 `{first_sup['name']}({first_sup['price']})` → 防守下移至 {sups[1]['price'] if len(sups) > 1 else '大级别布林下轨'}。"
    )

    # 5. 交易纪律与风控提醒
    d1_box = d1.get("box") or {}
    safety = "当前处于箱体下沿安全垫区，容错率相对较好" if d1_box.get("in_safety_cushion") else (
        "当前逼近箱体上沿分歧区，缺乏低吸安全垫，须防缩量假突破" if d1_box.get("near_box_top") else "当前处于箱体中轴震荡区，宜轻仓等确认信号"
    )
    pitfalls = []
    if st.get("gap_shock"):
        pitfalls.append(f"大幅跳空({st.get('gap_pct'):+.2f}%)已开启外部冲击保护，忽略15m以下噪音、死盯日线快慢线是否创新低")
    if any("水下超涨" in t["text"] for r in matrix for t in r.get("tags", [])):
        pitfalls.append("部分周期已触发「水下超涨」警报，站上中轨谨防回落")
    if any("强拉" in t["text"] for r in matrix for t in r.get("tags", [])):
        pitfalls.append("无背离强拉过中轨属于资金硬拉，绝不追高谨防还技术债")
    if any("单底背离" in t["text"] for r in matrix for t in r.get("tags", [])):
        pitfalls.append("单底背离目标直指本级别布林中轨，到中轨按纪律兑现忌贪")
    if not pitfalls:
        pitfalls.append("保持「看线不看点」纪律，若遇同一支撑二次试探警惕击穿，切勿逆势重仓反 T")
    ampm = (st.get("volume_1d") or {}).get("ampm") or {}
    if ampm.get("benign_wash"):
        pitfalls.append("盘面呈上午放量+下午缩量回踩，暂按良性洗盘观察")

    sec5 = f"5. 【交易纪律与风控提醒】：{safety}。核心避坑：{'；'.join(pitfalls)}。"
    return "\n\n".join([sec1, sec2, sec3, sec4, sec5])


def _call_openai_compatible(snapshot: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[Optional[str], str]:
    api_base = str(cfg.get("api_base") or "").strip().rstrip("/")
    api_key = str(cfg.get("api_key") or "").strip()
    model = str(cfg.get("model_name") or "deepseek-chat").strip()
    if not api_base or not api_key:
        return None, "local_rules"
    url = api_base if api_base.endswith("/chat/completions") else (
        f"{api_base}/chat/completions" if api_base.endswith("/v1") else f"{api_base}/v1/chat/completions"
    )
    user_payload = json.dumps(snapshot, ensure_ascii=False)
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
                    {"role": "user", "content": f"以下是今日多周期技术指标 JSON 快照，请严格按公理和 5 板块格式输出解构报告：\n{user_payload}"},
                ],
            },
            timeout=45,
        )
        if resp.status_code == 200:
            data = resp.json()
            text = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content")
            if text and str(text).strip():
                return str(text).strip(), f"llm:{model}"
    except Exception:
        pass
    return None, "local_rules_fallback"


def send_webhook(report_md: str, title: str, cfg: Dict[str, Any]) -> bool:
    if not cfg.get("webhook_enabled") or not str(cfg.get("webhook_url") or "").strip():
        return False
    url = str(cfg["webhook_url"]).strip()
    wtype = str(cfg.get("webhook_type") or "feishu").lower()
    content = f"{title}\n\n{report_md}"
    try:
        if wtype == "feishu":
            payload = {"msg_type": "text", "content": {"text": content}}
        elif wtype == "wecom":
            payload = {"msgtype": "markdown", "markdown": {"content": f"### {title}\n{report_md}"}}
        elif wtype == "dingtalk":
            payload = {"msgtype": "markdown", "markdown": {"title": title, "text": f"### {title}\n{report_md}"}}
        else:
            payload = {"title": title, "content": report_md}
        r = requests.post(url, json=payload, timeout=10)
        return r.status_code < 300
    except Exception:
        return False


def generate_and_save_report(
    analysis: Dict[str, Any],
    report_type: str = "manual",
    cfg_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = cfg_override or storage.get_settings()
    st = analysis["strategic"]
    snapshot = analysis["snapshot"]

    llm_text, source = _call_openai_compatible(snapshot, cfg)
    if llm_text:
        report_md = llm_text
    else:
        report_md = generate_local_rule_report(analysis)

    rid = storage.save_report(
        trade_date=st["trade_date"],
        symbol=st["symbol"],
        report_type=report_type,
        source=source,
        summary={"price": st["price"], "pct": st["pct"], "highest_bull_tf": st["highest_bull_tf"], "weekly_down_open": st["weekly_switch"]["is_down_open"]},
        report_md=report_md,
    )
    if report_type == "daily_1600":
        send_webhook(report_md, f"【{st['trade_date']}】{st['name']}({st['symbol']}) 盘后多周期技术解构", cfg)

    return storage.get_report_by_id(rid) or {
        "id": rid,
        "trade_date": st["trade_date"],
        "symbol": st["symbol"],
        "report_type": report_type,
        "source": source,
        "report_md": report_md,
    }
