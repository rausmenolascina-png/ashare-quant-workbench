"""每个 A 股交易日 16:00 (Asia/Shanghai) 自动盘后深度分析与启动补跑机制"""
import threading
import time
import datetime as dt
from typing import Any, Callable, Dict, Optional

from . import data_feed, report_service, rules_engine, storage

_TZ_SH = dt.timezone(dt.timedelta(hours=8))
_SCHED_STARTED = False
_SCHED_LOCK = threading.Lock()
_LAST_RUN_DATE: Optional[str] = None
_SCHED_BACKEND = "stdlib_utc8"


def now_shanghai() -> dt.datetime:
    return dt.datetime.now(_TZ_SH)


def check_and_catchup_daily_report(
    symbol: str = "000001.SH",
    now_dt: Optional[dt.datetime] = None,
    force: bool = False,
    is_trading_fn: Optional[Callable[[str], bool]] = None,
    analyzer_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    reporter_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    若当天为 A 股交易日、北京时间已过 16:00、且数据库尚无当日 daily_1600 盘后报告，则自动补跑/生成并存档。
    """
    cur_dt = now_dt or now_shanghai()
    if cur_dt.tzinfo is None:
        cur_dt = cur_dt.replace(tzinfo=_TZ_SH)
    else:
        cur_dt = cur_dt.astimezone(_TZ_SH)

    day_str = cur_dt.strftime("%Y-%m-%d")
    trading_chk = is_trading_fn or data_feed.is_trading_day
    if not force:
        if not trading_chk(day_str):
            return None
        if cur_dt.hour < 16:
            return None
        if storage.has_daily_report(day_str, symbol):
            return None

    run_ana = analyzer_fn or rules_engine.run_full_analysis
    run_rep = reporter_fn or report_service.generate_and_save_report
    analysis = run_ana(symbol=symbol, refresh=True)
    # 若数据源日期恰为当日则按 daily_1600 存档，确保幂等
    return run_rep(analysis, report_type="daily_1600")


def _run_daily_job() -> None:
    global _LAST_RUN_DATE
    cur = now_shanghai()
    day_str = cur.strftime("%Y-%m-%d")
    if _LAST_RUN_DATE == day_str:
        return
    try:
        rep = check_and_catchup_daily_report(symbol="000001.SH", now_dt=cur)
        if rep is not None or storage.has_daily_report(day_str, "000001.SH"):
            _LAST_RUN_DATE = day_str
    except Exception as e:
        print(f"[sse_mtf] daily 16:00 job skip: {e}")


def start_sse_scheduler() -> None:
    """启动补跑检测 + 每日 16:00 (Asia/Shanghai) 定时调度（优先 APScheduler，缺失则用 UTC+8 后台线程）"""
    global _SCHED_STARTED, _SCHED_BACKEND
    with _SCHED_LOCK:
        if _SCHED_STARTED:
            return
        _SCHED_STARTED = True

    # 1) 启动时异步检查是否需补跑当日 16:00 报告（不阻塞 Flask 端口绑定）
    threading.Thread(target=_run_daily_job, daemon=True, name="sse-catchup").start()

    # 2) 优先尝试 APScheduler (Asia/Shanghai 16:00)
    try:
        from apscheduler.schedulers.background import BackgroundScheduler  # type: ignore
        from apscheduler.triggers.cron import CronTrigger  # type: ignore

        sched = BackgroundScheduler(timezone="Asia/Shanghai")
        sched.add_job(
            _run_daily_job,
            CronTrigger(hour=16, minute=0, timezone="Asia/Shanghai"),
            id="sse_daily_1600",
            replace_existing=True,
        )
        sched.start()
        _SCHED_BACKEND = "apscheduler(Asia/Shanghai 16:00)"
        return
    except Exception:
        pass

    # 3) 兜底 UTC+8 调度线程
    _SCHED_BACKEND = "utc8_timer(Asia/Shanghai 16:00)"

    def _loop():
        while True:
            try:
                cur = now_shanghai()
                if (cur.hour == 16 and cur.minute <= 5) or (cur.hour > 16):
                    _run_daily_job()
            except Exception:
                pass
            time.sleep(30)

    threading.Thread(target=_loop, daemon=True, name="sse-daily-1600").start()


def get_scheduler_status() -> Dict[str, Any]:
    cur = now_shanghai()
    day_str = cur.strftime("%Y-%m-%d")
    return {
        "timezone": "Asia/Shanghai",
        "now_beijing": cur.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": _SCHED_BACKEND,
        "today_is_trading_day": data_feed.is_trading_day(day_str),
        "today_daily_report_saved": storage.has_daily_report(day_str, "000001.SH"),
    }
