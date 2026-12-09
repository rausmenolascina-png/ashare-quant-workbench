"""Flask Blueprint: /api/sse/* 路由层（完全独立于原工作台接口）"""
from flask import Blueprint, jsonify, request

from .config import DEFAULT_SETTINGS, SUPPORTED_SYMBOLS, TIMEFRAMES
from . import report_service, rules_engine, scheduler, storage
from .backtest import data_loader as bt_loader, factors as bt_factors, optimizer as bt_optimizer, report_md as bt_report, strategy as bt_strategy

sse_bp = Blueprint("sse_mtf", __name__, url_prefix="/api/sse")


def _get_market_macro_safe(refresh: bool = False):
    """懒加载全市场情绪数据（直接复用 radar.macro_overview 与前日成交额快照，异常时安全兜底为 None）"""
    try:
        import radar
        macro = radar.macro_overview(refresh=refresh)
        if isinstance(macro, dict):
            macro = dict(macro)
            try:
                prev_facts = radar._load_prev_macro_facts(radar._latest_trade_date()) or {}
                if prev_facts.get("total_amt_yi") is not None:
                    macro["prev_total_amt_yi"] = prev_facts["total_amt_yi"]
            except Exception:
                pass
        return macro
    except Exception:
        return None


@sse_bp.route("/analyze", methods=["GET", "POST"])
def sse_analyze():
    try:
        if request.method == "POST":
            body = request.get_json(force=True, silent=True) or {}
            symbol = str(body.get("symbol") or "000001.SH")
            refresh = bool(body.get("refresh"))
            params = body.get("params") or None
        else:
            symbol = str(request.args.get("symbol") or "000001.SH")
            refresh = request.args.get("refresh") == "1"
            params = None

        macro = _get_market_macro_safe(refresh=refresh)
        res = rules_engine.run_full_analysis(symbol=symbol, params=params, refresh=refresh, market_macro=macro)
        res["symbols"] = [{"symbol": k, "name": v["name"]} for k, v in SUPPORTED_SYMBOLS.items()]
        res["timeframes"] = TIMEFRAMES
        res["scheduler"] = scheduler.get_scheduler_status()
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/referee")
def sse_referee():
    """轻量裁判卡接口：供「选股雷达」与「买入决策」首页同步大盘红绿灯、情绪温度与建议仓位上限"""
    try:
        symbol = str(request.args.get("symbol") or "000001.SH")
        macro = _get_market_macro_safe(refresh=False)
        res = rules_engine.run_full_analysis(symbol=symbol, refresh=False, market_macro=macro)
        st = res.get("strategic") or {}
        return jsonify({
            "symbol": st.get("symbol", symbol),
            "name": st.get("name", "上证指数"),
            "price": st.get("price"),
            "pct": st.get("pct"),
            "trade_date": st.get("trade_date"),
            "referee": res.get("referee") or {},
            "thermometer": res.get("thermometer") or [],
            "reversal": res.get("reversal") or {},
            "sentiment_meter": res.get("sentiment_meter") or {},
            "daily_action": res.get("daily_action") or {},
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.route("/kline/<tf>", methods=["GET", "POST"])
def sse_kline(tf):
    try:
        if request.method == "POST":
            body = request.get_json(force=True, silent=True) or {}
            symbol = str(body.get("symbol") or "000001.SH")
            bars = int(body.get("bars") or 160)
            params = body.get("params") or None
        else:
            symbol = str(request.args.get("symbol") or "000001.SH")
            bars = int(request.args.get("bars") or 160)
            params = None
        payload = rules_engine.get_kline_payload(symbol=symbol, tf=tf, params=params, bars=bars)
        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.route("/settings", methods=["GET", "POST"])
def sse_settings():
    try:
        if request.method == "POST":
            body = request.get_json(force=True, silent=True) or {}
            saved = storage.save_settings(body)
            return jsonify({"ok": True, "settings": saved})
        return jsonify({"settings": storage.get_settings(), "defaults": DEFAULT_SETTINGS})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/reports")
def sse_reports_list():
    try:
        symbol = str(request.args.get("symbol") or "000001.SH")
        rows = storage.list_reports(symbol=symbol, limit=60)
        latest = storage.get_latest_report(symbol=symbol)
        return jsonify({"items": rows, "latest": latest, "scheduler": scheduler.get_scheduler_status()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/reports/<int:report_id>")
def sse_report_one(report_id):
    try:
        rep = storage.get_report_by_id(report_id)
        return jsonify(rep) if rep else (jsonify({"error": "报告不存在"}), 404)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/reports/by-date/<trade_date>")
def sse_report_by_date(trade_date):
    try:
        symbol = str(request.args.get("symbol") or "000001.SH")
        rep = storage.get_latest_report(symbol=symbol, trade_date=trade_date)
        return jsonify(rep) if rep else (jsonify({"error": "该日暂无报告"}), 404)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.post("/reports/generate")
def sse_report_generate():
    try:
        body = request.get_json(force=True, silent=True) or {}
        symbol = str(body.get("symbol") or "000001.SH")
        refresh = bool(body.get("refresh", True))
        params = body.get("params") or None
        analysis = rules_engine.run_full_analysis(symbol=symbol, params=params, refresh=refresh)
        rep = report_service.generate_and_save_report(analysis, report_type="manual")
        return jsonify({"ok": True, "report": rep, "items": storage.list_reports(symbol=symbol, limit=60)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/export")
def sse_export():
    try:
        symbol = str(request.args.get("symbol") or "000001.SH")
        res = rules_engine.run_full_analysis(symbol=symbol, refresh=False)
        return jsonify(res["snapshot"])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.get("/scheduler/status")
def sse_sched_status():
    return jsonify(scheduler.get_scheduler_status())


@sse_bp.get("/backtest/datasets")
def sse_bt_datasets():
    return jsonify({
        "symbols": [{"symbol": k, "name": v["name"]} for k, v in SUPPORTED_SYMBOLS.items()],
        "uploaded": bt_loader.list_imported_datasets(),
    })


@sse_bp.post("/backtest/upload-csv")
def sse_bt_upload_csv():
    try:
        if "file" not in request.files:
            return jsonify({"error": "请上传 CSV 或通达信导出文件"}), 400
        f = request.files["file"]
        raw = f.read()
        target_tf = str(request.form.get("target_tf") or "auto")
        meta = bt_loader.import_user_csv(raw, f.filename or "import.csv", target_tf=target_tf)
        return jsonify({"ok": True, "dataset": meta, "uploaded": bt_loader.list_imported_datasets()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@sse_bp.post("/backtest/run")
def sse_bt_run():
    try:
        body = request.get_json(force=True, silent=True) or {}
        symbol = str(body.get("symbol") or "000001.SH")
        dataset_id = body.get("dataset_id") or None
        tf = str(body.get("tf") or "1D")
        start_date = body.get("start_date") or None
        end_date = body.get("end_date") or None
        cost_bps = float(body.get("cost_bps") if body.get("cost_bps") is not None else 2.0)
        run_grid = bool(body.get("run_grid", True))
        refresh = bool(body.get("refresh", False))

        cfg = dict(storage.get_settings())
        if isinstance(body.get("params"), dict):
            for k, v in body["params"].items():
                if k in cfg and v is not None:
                    cfg[k] = type(DEFAULT_SETTINGS[k])(v) if not isinstance(DEFAULT_SETTINGS[k], bool) else bool(v)

        loaded = bt_loader.load_historical_bars(
            symbol=symbol, tf=tf, start_date=start_date, end_date=end_date,
            dataset_id=dataset_id, refresh=refresh,
        )
        df = loaded["df"]
        if len(df) < 60:
            return jsonify({"error": f"有效 K 线仅 {len(df)} 根（至少需要 60 根），请放宽日期范围"}), 400

        fac_res = bt_factors.run_all_factors(df, cfg)
        ind_frame = fac_res.pop("ind_frame")
        strat_cfg = body.get("strategy_cfg") or None
        strat_res = bt_strategy.run_swing_strategy(
            df, cfg, tf=tf, cost_bps=cost_bps, strategy_cfg=strat_cfg, ind_pre=ind_frame,
        )
        grid_res = (
            bt_optimizer.run_param_grid(df, cfg, tf=tf, cost_bps=cost_bps, strategy_cfg=strat_cfg)
            if (run_grid and len(df) >= 120) else None
        )

        meta = {
            "symbol": loaded["symbol"],
            "name": loaded["name"],
            "tf": tf,
            "data_source": loaded["data_source"],
            "bar_count": loaded["bar_count"],
            "start_date": loaded["start_date"],
            "end_date": loaded["end_date"],
            "cost_bps": cost_bps,
        }
        payload = {
            "meta": meta,
            "params": {k: cfg[k] for k in DEFAULT_SETTINGS if k not in ("api_key", "webhook_url")},
            "factors_result": fac_res,
            "strategy_result": strat_res,
            "grid_result": grid_res,
        }
        payload["report_md"] = bt_report.build_markdown_report(payload)
        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@sse_bp.post("/backtest/apply-params")
def sse_bt_apply_params():
    try:
        body = request.get_json(force=True, silent=True) or {}
        params = body.get("params") or {}
        allowed = {
            "macd_stable_fast", "macd_stable_slow", "macd_stable_signal",
            "macd_fast_fast", "macd_fast_slow", "macd_fast_signal",
        }
        patch = {k: int(v) for k, v in params.items() if k in allowed}
        if not patch:
            return jsonify({"error": "未提供有效双 MACD 参数"}), 400
        saved = storage.save_settings(patch)
        return jsonify({"ok": True, "settings": saved})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
