"""本地热度验证工作台  运行: .venv/bin/python app.py  然后打开 http://127.0.0.1:8765"""
import os, re, json, glob, uuid, time, threading, traceback, datetime as dt
from flask import Flask, request, jsonify, send_from_directory
import engine
import radar
from sse_mtf.blueprint import sse_bp
from sse_mtf.scheduler import start_sse_scheduler

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "data", "runs"); NOTES = os.path.join(BASE, "data", "notes")
os.makedirs(RUNS, exist_ok=True); os.makedirs(NOTES, exist_ok=True)
app = Flask(__name__, static_folder="static", static_url_path="/static")
JOBS = {}


@app.get("/")
def index(): return send_from_directory(os.path.join(BASE, "static"), "index.html")


@app.get("/api/search")
def search():
    q = request.args.get("q", "").strip()
    return jsonify(engine.search_stocks(q, limit=10) if q else [])


@app.get("/api/concepts")
def concepts():
    q = request.args.get("code", "").strip()
    try:
        res = engine.suggest_concepts(q)
        return (jsonify(res), 404) if res.get("error") else jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _run(jid, code, themes, peers, end, refresh):
    job = JOBS[jid]
    def prog(msg, pct): job.update(msg=msg, pct=pct)
    try:
        r = engine.analyze(code, themes, peers or None, end or None, prog, refresh)
        fn = f"{r['meta']['code']}_{r['meta']['last_date']}_{dt.datetime.now().strftime('%H%M%S')}.json"
        json.dump(r, open(os.path.join(RUNS, fn), "w"), ensure_ascii=False)
        r["meta"]["file"] = fn
        job.update(status="done", result=r, pct=100)
    except Exception as e:
        job.update(status="error", error=f"{e}", trace=traceback.format_exc()[-1500:])


@app.post("/api/run")
def run():
    d = request.get_json(force=True)
    raw = str(d.get("code", "")).strip()
    code, mkt, _ = engine.resolve_stock(raw)
    themes = [t for t in d.get("themes", []) if t]
    if not code or not themes: return jsonify({"error": "需要有效股票代码/名称和至少一个产业概念"}), 400
    peers = [p.strip() for p in str(d.get("peers", "")).replace(",", "\n").split() if p.strip()]
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"status": "running", "msg": "开始", "pct": 0}
    threading.Thread(target=_run, args=(jid, code, themes, peers, d.get("end"), bool(d.get("refresh"))), daemon=True).start()
    return jsonify({"job": jid})


@app.get("/api/job/<jid>")
def job(jid):
    j = JOBS.get(jid)
    return jsonify(j) if j else (jsonify({"error": "no job"}), 404)


@app.get("/api/history")
def history():
    out = []
    for f in sorted(glob.glob(os.path.join(RUNS, "*.json")), reverse=True)[:50]:
        try:
            r = json.load(open(f)); m = r["meta"]; c = r["conclusion"]
            out.append({"file": os.path.basename(f), "code": m["code"], "name": m.get("name"), "market": m.get("market", "A"),
                        "date": m["last_date"], "themes": m["themes"], "stage": c["stage"], "green": c["green"],
                        "red": c["red"], "at": m["generated_at"]})
        except Exception: pass
    return jsonify(out)


@app.get("/api/history/<fn>")
def history_one(fn):
    p = os.path.join(RUNS, os.path.basename(fn))
    if not os.path.exists(p): return jsonify({"error": "not found"}), 404
    r = json.load(open(p)); r["meta"]["file"] = fn
    return jsonify(r)


@app.get("/api/realtime/<q>")
def realtime(q):
    code, market, _ = engine.resolve_stock(q)
    if not code:
        return jsonify({"error": f"无效股票代码或名称：{q}"}), 400
    raw_peers = request.args.get("peers", "")
    peer_pat = r"^\d{5}$" if market == "HK" else r"^\d{6}$"
    peer_len = 5 if market == "HK" else 6
    peer_list, seen = [], {code}
    for p in raw_peers.split(","):
        px = p.strip()[:peer_len]
        if re.match(peer_pat, px) and px not in seen:
            seen.add(px)
            peer_list.append(px)
            if len(peer_list) >= 60:
                break
    board = request.args.get("board", "").strip()

    if market == "HK":
        quotes = engine.hk_quotes_batch([code] + peer_list + ["HSI", "HSTECH"])
        if code not in quotes:
            return jsonify({"error": "新浪港股实时行情获取失败"}), 502
        src_label = "新浪港股实时行情"
    else:
        quotes = engine.em_quotes_batch([code] + peer_list)
        if code not in quotes:
            return jsonify({"error": "东方财富实时行情获取失败"}), 502
        src_label = "东方财富实时行情 (hsmarketwg)"

    stock_q = quotes[code]
    peers_list = []
    for c in peer_list:
        qp = quotes.get(c)
        if not qp or qp.get("price") is None:
            continue
        peers_list.append({
            "code": c, "name": qp["name"], "price": qp["price"], "pct": qp["pct"],
            "turnover": qp.get("turnover"), "amount_yi": qp["amount_yi"],
            "is_zt": qp["is_zt"], "is_dt": qp["is_dt"], "time": qp["time"],
        })
    peers_list.sort(key=lambda x: x["pct"] if x["pct"] is not None else -999, reverse=True)
    peers_summary = None
    if peers_list:
        pcts = [x["pct"] for x in peers_list if x["pct"] is not None]
        tot = len(pcts)
        up = sum(p > 0 for p in pcts)
        dn = sum(p < 0 for p in pcts)
        avg_pct = round(sum(pcts) / tot, 2) if tot else None
        peers_summary = {
            "total": tot,
            "up": up,
            "down": dn,
            "flat": tot - up - dn,
            "up_ratio": round(up / tot * 100, 1) if tot else 0.0,
            "zt": sum(x["is_zt"] for x in peers_list),
            "dt": sum(x["is_dt"] for x in peers_list),
            "gt5": sum(p >= 5 for p in pcts),
            "lt5": sum(p <= -5 for p in pcts),
            "gt10": sum(p >= 10 for p in pcts),
            "lt10": sum(p <= -10 for p in pcts),
            "avg_pct": avg_pct,
            "amount_yi": round(sum(x["amount_yi"] or 0 for x in peers_list), 2),
            "gap": round((stock_q["pct"] or 0) - avg_pct, 2) if avg_pct is not None and stock_q["pct"] is not None else None,
        }

    board_live = None
    intraday = None
    sentiment = None
    if market == "A":
        board_live = engine.ths_board_live(board) if board else None
        prev_amt = request.args.get("prev_amt")
        intraday = engine.intraday_a_metrics(code, stock_q.get("pre_close"), prev_amt, stock_q.get("date"))
        sentiment = engine.market_sentiment_a()
    else:
        hsi, ht = quotes.get("HSI"), quotes.get("HSTECH")
        sentiment = {
            "market": "HK",
            "hsi_pct": hsi["pct"] if hsi else None,
            "hstech_pct": ht["pct"] if ht else None,
        }
        if board == "恒生指数" and hsi:
            board_live = {"板块涨幅": f"{hsi['pct']:+.2f}%", "昨收": str(hsi["pre_close"]),
                          "涨跌家数": f"{peers_summary['up']}/{peers_summary['down']}" if peers_summary else "-",
                          "成交额(亿)": str(hsi["amount_yi"])}
        elif board == "恒生科技" and ht:
            board_live = {"板块涨幅": f"{ht['pct']:+.2f}%", "昨收": str(ht["pre_close"]),
                          "涨跌家数": f"{peers_summary['up']}/{peers_summary['down']}" if peers_summary else "-",
                          "成交额(亿)": str(ht["amount_yi"])}
        elif board.startswith("港股同业") and peers_summary:
            board_live = {"板块涨幅": f"{peers_summary['avg_pct']:+.2f}%",
                          "涨跌家数": f"{peers_summary['up']}/{peers_summary['down']}",
                          "涨幅排名": f"恒科 {ht['pct']:+.2f}%" if ht and ht.get("pct") is not None else "-",
                          "成交额(亿)": str(peers_summary["amount_yi"])}

    return jsonify({
        "market": market,
        "currency": "HKD" if market == "HK" else "CNY",
        "stock": stock_q,
        "peers_summary": peers_summary,
        "peers_list": peers_list,
        "board_live": board_live,
        "intraday": intraday,
        "sentiment": sentiment,
        "source": src_label,
        "fetched_at": dt.datetime.now().strftime("%H:%M:%S"),
    })


@app.post("/api/decision")
def decision():
    d = request.get_json(force=True)
    sig_ctx = d.get("signal_ctx")
    frames = d.get("replay_frames")
    if (not sig_ctx or frames is None) and d.get("file"):
        p = os.path.join(RUNS, os.path.basename(str(d["file"])))
        if os.path.exists(p):
            saved = json.load(open(p))
            if not sig_ctx: sig_ctx = saved.get("signal_ctx")
            if frames is None: frames = saved.get("replay_frames")
    if not sig_ctx:
        return jsonify({"error": "缺少 signal_ctx（请重新运行一次完整验证以生成买点上下文）"}), 400
    params = d.get("params")
    dec = engine.compute_buy_signals(sig_ctx, d.get("live"), params)
    if frames:
        dec["replay"] = engine.evaluate_replay(frames, params)
    return jsonify(dec)


@app.route("/api/notes/<code>", methods=["GET", "POST"])
def notes(code):
    p = os.path.join(NOTES, f"{os.path.basename(code)[:6]}.json")
    if request.method == "POST":
        d = request.get_json(force=True); d["updated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        json.dump(d, open(p, "w"), ensure_ascii=False, indent=1)
        return jsonify({"ok": True, "updated": d["updated"]})
    return jsonify(json.load(open(p)) if os.path.exists(p) else {})


# ==================== 全市场选股雷达接口（独立于买入决策） ====================
RADAR_JOBS = {}


@app.get("/api/radar/overview")
def radar_overview():
    refresh = request.args.get("refresh") == "1"
    try:
        macro = radar.macro_overview(refresh=refresh)
        themes = radar.scan_themes(refresh=refresh)
        return jsonify({"macro": macro, "themes": themes})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _run_radar_screen(jid, themes):
    job = RADAR_JOBS[jid]
    def prog(msg, pct): job.update(msg=msg, pct=pct)
    try:
        res = radar.screen_candidates(themes, progress_cb=prog)
        job.update(status="done", result=res, pct=100)
    except Exception as e:
        job.update(status="error", error=f"{e}", trace=traceback.format_exc()[-1500:])


@app.post("/api/radar/screen")
def radar_screen():
    d = request.get_json(force=True)
    themes = d.get("themes") or []
    if not themes:
        return jsonify({"error": "请至少选择或输入 1 个主线板块"}), 400
    jid = uuid.uuid4().hex[:8]
    RADAR_JOBS[jid] = {"status": "running", "msg": "准备筛选…", "pct": 0}
    threading.Thread(target=_run_radar_screen, args=(jid, themes), daemon=True).start()
    return jsonify({"job": jid})


@app.get("/api/radar/job/<jid>")
def radar_job(jid):
    j = RADAR_JOBS.get(jid)
    return jsonify(j) if j else (jsonify({"error": "no radar job"}), 404)


@app.route("/api/radar/watchlist", methods=["GET", "POST"])
def radar_watchlist():
    if request.method == "POST":
        d = request.get_json(force=True)
        q = str(d.get("code") or "").strip()
        if not q:
            return jsonify({"error": "请输入股票代码或名称"}), 400
        item, err = radar.watchlist_add(q, theme=d.get("theme", ""), note=d.get("note", ""), role=d.get("role", ""))
        if err:
            return jsonify({"error": err}), 400
        return jsonify({"ok": True, "item": item, "list": radar.watchlist_load()})
    return jsonify(radar.watchlist_load())


@app.delete("/api/radar/watchlist/<code>")
def radar_watchlist_del(code):
    return jsonify({"ok": True, "list": radar.watchlist_remove(code)})


@app.get("/api/radar/monitor")
def radar_monitor():
    mode = request.args.get("mode", "intraday")
    if mode not in ("intraday", "auction"):
        mode = "intraday"
    eco = request.args.get("eco", "").strip()
    if eco in ("", "auto"):
        eco = None
    try:
        return jsonify(radar.monitor_watchlist(mode=mode, eco=eco))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/api/radar/stock_audit/<code>")
def radar_stock_audit(code):
    try:
        res = radar.stock_audit(code)
        return (jsonify(res), 404) if res.get("error") else jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _start_early30_scheduler():
    """交易日早盘 09:45 与 10:00 自动无感采集全市场及同花顺板块早盘半小时快照"""
    def _loop():
        done_keys = set()
        while True:
            try:
                now = dt.datetime.now()
                if now.weekday() < 5:
                    hm = now.hour * 60 + now.minute
                    day_s = now.strftime("%Y%m%d")
                    if (9 * 60 + 45) <= hm <= (9 * 60 + 52) and f"{day_s}:0945" not in done_keys:
                        done_keys.add(f"{day_s}:0945")
                        radar.capture_early30_snapshot("snap_0945")
                    elif (10 * 60) <= hm <= (10 * 60 + 8) and f"{day_s}:1000" not in done_keys:
                        done_keys.add(f"{day_s}:1000")
                        radar.capture_early30_snapshot("snap_1000")
            except Exception as e:
                print(f"[early30] snapshot skip: {e}")
            time.sleep(45)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


app.register_blueprint(sse_bp)


if __name__ == "__main__":
    start_sse_scheduler()
    _start_early30_scheduler()
    print("工作台已启动: http://127.0.0.1:8765")
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
