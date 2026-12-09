"""
热度验证引擎：产业变化 -> 分歧 -> 分歧后板块是否共振 -> 资金是否跟上
所有函数返回可 JSON 序列化的 dict，供 app.py / 前端使用。
"""
import os, re, time, json, pickle, hashlib, threading, warnings, datetime as dt
warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
import requests
from bs4 import BeautifulSoup
import numpy as np, pandas as pd
import akshare as ak

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "data", "cache")
os.makedirs(CACHE, exist_ok=True)
_MEM_CACHE = {}
_MEM_LOCK = threading.Lock()


def _mem_get(key, ttl):
    with _MEM_LOCK:
        it = _MEM_CACHE.get(key)
        if it and (time.time() - it[0]) < ttl:
            return it[1]
    return None


def _mem_set(key, val):
    with _MEM_LOCK:
        _MEM_CACHE[key] = (time.time(), val)
    return val

# 按走势/交易属性划分的"伪概念"，不能代表产业逻辑
TECH_PAT = re.compile(r"近期新高|新低|趋势|换手|融资融券|股通|富时|MSCI|标普|罗素|昨日|涨停|连板|破净|低价|高价|"
                      r"送转|预盈|预增|扭亏|QFII|社保|基金重仓|机构重仓|证金|汇金|次新|ST|股权激励|转债|AH股|"
                      r"深成500|上证|中证|创业板综|HS300|央视50|茅指数|宁组合|专精特新|百元股|微盘|小盘|大盘|"
                      r"举牌|回购|养老金|保险重仓|券商重仓|信托重仓|密集调研|龙虎榜|热门|人气")


def is_tech(name): return bool(TECH_PAT.search(str(name)))


# ---------------------------------------------------------------- 工具
class Ctx:
    def __init__(self, progress=None, refresh=False):
        self.log, self.progress, self.refresh = [], progress or (lambda m, p: None), refresh

    def call(self, name, fn, cache_key=None, **kw):
        path = None
        if cache_key:
            path = os.path.join(CACHE, hashlib.md5(cache_key.encode()).hexdigest() + ".pkl")
            if not self.refresh and os.path.exists(path):
                try:
                    r = pickle.load(open(path, "rb")); self.log.append(f"CACHE {name}"); return r
                except Exception: pass
        err = ""
        for _ in range(2):
            try:
                r = fn(**kw)
                self.log.append(f"OK    {name}")
                if path is not None and r is not None:
                    pickle.dump(r, open(path, "wb"))
                return r
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:100]}"; time.sleep(0.8)
        self.log.append(f"FAIL  {name} -> {err}")
        return None


def sina_sym(code):
    if code.startswith("92") or code.startswith(("8", "4")): return "bj" + code
    if code.startswith(("6", "9")): return "sh" + code
    return "sz" + code


def rows(df, n=None):
    if df is None: return []
    d = df if n is None else df.head(n)
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.astype(object).where(pd.notna(d), None)
    out = d.to_dict(orient="records")
    for r in out:
        for k, v in r.items():
            if isinstance(v, (pd.Timestamp, dt.date)): r[k] = str(v)[:10]
            elif isinstance(v, (np.integer,)): r[k] = int(v)
            elif isinstance(v, (np.floating,)): r[k] = float(v)
    return out


def V(status, title, detail=""):
    return {"status": status, "title": title, "detail": detail}


def f2(x, n=2):
    try:
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)
    except Exception:
        return None


def daily(ctx, code, start, end):
    df = ctx.call(f"新浪日线 {code}", ak.stock_zh_a_daily, cache_key=f"sina|{code}|{start}|{end}",
                  symbol=sina_sym(code), start_date=start, end_date=end)
    if df is None or len(df) == 0:
        df = ctx.call(f"东财日线 {code}", ak.stock_zh_a_hist, cache_key=f"em|{code}|{start}|{end}",
                      symbol=code, start_date=start, end_date=end, adjust="")
        if df is None or len(df) == 0: return None
        df = df.rename(columns={"日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
                                "成交额": "amount", "换手率": "turnover"})
        df["turnover"] = df["turnover"] / 100
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df["ret"] = df["close"].pct_change()
    return df


_ths_map = None
_tl = threading.local()


def _sess():
    s = getattr(_tl, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"})
        _tl.s = s
    return s


def _fnum(v):
    if v is None: return None
    s = str(v).strip().replace("%", "").replace(",", "")
    if not s or s in ("-", "--", "null", "None"): return None
    try: return float(s)
    except Exception: return None


def em_quote(code):
    """获取东方财富个股/五档实时行情（hsmarketwg 接口）"""
    code = str(code).strip()[:6]
    if not re.match(r"^\d{6}$", code): return None
    try:
        r = _sess().get("https://hsmarketwg.eastmoney.com/api/SHSZQuoteSnapshot", params={"id": code}, timeout=5)
        if r.status_code != 200: return None
        d = r.json()
        rq = d.get("realtimequote")
        fq = d.get("fivequote") or {}
        if not isinstance(rq, dict) or not rq.get("date"): return None
        ds = str(rq["date"])
        date_fmt = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}" if len(ds) == 8 else ds
        price = _fnum(rq.get("currentPrice"))
        pre_close = _fnum(fq.get("yesClosePrice"))
        top_p = _fnum(d.get("topprice"))
        bot_p = _fnum(d.get("bottomprice"))
        vol = int(_fnum(rq.get("volume")) or 0)
        amt = float(_fnum(rq.get("amount")) or 0.0)
        asks = []
        for i in range(5, 0, -1):
            asks.append({"price": _fnum(fq.get(f"sale{i}")), "vol": int(_fnum(fq.get(f"sale{i}_count")) or 0)})
        bids = []
        for i in range(1, 6):
            bids.append({"price": _fnum(fq.get(f"buy{i}")), "vol": int(_fnum(fq.get(f"buy{i}_count")) or 0)})
        return {
            "code": code,
            "name": d.get("name") or code,
            "date": date_fmt,
            "time": rq.get("time") or "",
            "tradeperiod": d.get("tradeperiod"),
            "price": price,
            "pre_close": pre_close,
            "open": _fnum(rq.get("open")),
            "high": _fnum(rq.get("high")),
            "low": _fnum(rq.get("low")),
            "avg": _fnum(rq.get("avg")),
            "chg": _fnum(rq.get("zd")),
            "pct": _fnum(rq.get("zdf")),
            "turnover": _fnum(rq.get("turnover")),
            "vol": vol,
            "amount": amt,
            "amount_yi": round(amt / 1e8, 2),
            "wp": int(_fnum(rq.get("wp")) or 0),
            "np": int(_fnum(rq.get("np")) or 0),
            "top_price": top_p,
            "bottom_price": bot_p,
            "is_zt": bool(price and top_p and price >= top_p - 0.005),
            "is_dt": bool(price and bot_p and price <= bot_p + 0.005),
            "market": "A",
            "currency": "CNY",
            "five": {"asks": asks, "bids": bids},
        }
    except Exception:
        return None


def detect_market(code):
    c = str(code or "").strip()
    if re.match(r"^\d{6}$", c): return "A"
    if re.match(r"^\d{5}$", c): return "HK"
    return None


def _a_board_label(code, st=""):
    c = str(code or "").strip()
    if c.startswith(("688", "689")): return "科创板"
    if c.startswith(("300", "301")): return "创业板"
    if c.startswith(("92", "8", "4")) or st == "京A": return "北交所"
    if c.startswith("6"): return "沪A"
    if c.startswith(("0", "3")): return "深A"
    return st or "A股"


def search_stocks(query, limit=10):
    """统一搜索 A股(含主板/创业板/科创板/北交所) 与 港股（支持代码、中文名称、拼音首字母）"""
    q = str(query or "").strip()
    if not q: return []
    try:
        r = _sess().get(
            "https://searchapi.eastmoney.com/api/suggest/get",
            params={"input": q, "type": "14", "token": "D43BF722C8E33BDC906FB84D85E326E8", "count": "30"},
            timeout=5,
        )
        items = ((r.json().get("QuotationCodeTable") or {}).get("Data") or [])
    except Exception:
        return []
    out, seen = [], set()
    for it in items:
        code = str(it.get("Code") or "").strip()
        cls = str(it.get("Classify") or "")
        st = str(it.get("SecurityTypeName") or "")
        if re.match(r"^\d{6}$", code) and (
            st in {"沪A", "深A", "京A", "科创板", "创业板"} or cls in {"AStock", "23"}
        ):
            mkt = "A"
        elif re.match(r"^\d{5}$", code) and (st == "港股" or cls == "HK"):
            mkt = "HK"
            if code.startswith("8") and not q.startswith("8"):
                continue  # 跳过港股人民币双柜台 8xxxx，除非明确以 8 开头查询
        else:
            continue
        key = (mkt, code)
        if key in seen: continue
        seen.add(key)
        out.append({
            "code": code,
            "name": str(it.get("Name") or code),
            "market": mkt,
            "market_label": _a_board_label(code, st) if mkt == "A" else "港股",
            "pinyin": str(it.get("PinYin") or ""),
        })
        if len(out) >= limit: break
    return out


def resolve_stock(query):
    """将输入的代码或名称解析为 (code, market, name)"""
    q = str(query or "").strip()
    if not q: return None, None, None
    m = detect_market(q)
    if m: return q, m, None
    res = search_stocks(q, limit=10)
    if not res: return None, None, None
    for it in res:
        if it["name"] == q or it["code"] == q.zfill(5):
            return it["code"], it["market"], it["name"]
    return res[0]["code"], res[0]["market"], res[0]["name"]


def hk_quotes_batch(codes):
    """批量获取港股（及恒指/恒生科技）新浪实时行情"""
    uniq, seen = [], set()
    for c in codes:
        c = str(c or "").strip().upper()
        if (re.match(r"^\d{5}$", c) or c in ("HSI", "HSTECH")) and c not in seen:
            seen.add(c); uniq.append(c)
    if not uniq: return {}
    out = {}
    for i in range(0, len(uniq), 50):
        batch = uniq[i:i + 50]
        try:
            r = _sess().get(
                "https://hq.sinajs.cn/list=" + ",".join(f"rt_hk{c}" for c in batch),
                headers={"Referer": "https://finance.sina.com.cn/"},
                timeout=6,
            )
            r.encoding = "gbk"
            for line in r.text.splitlines():
                m = re.match(r'var hq_str_rt_hk([^=]+)="([^"]*)";', line.strip())
                if not m or not m.group(2): continue
                c = m.group(1)
                f = m.group(2).split(",")
                if len(f) < 19: continue
                is_idx = c in ("HSI", "HSTECH")
                price = _fnum(f[6])
                pre_close = _fnum(f[3])
                vol = int(_fnum(f[12]) or 0)
                raw_amt = float(_fnum(f[11]) or 0.0)
                amount = raw_amt * 1000.0 if is_idx else raw_amt
                amount_yi = round(raw_amt / 1e5, 2) if is_idx else round(raw_amt / 1e8, 2)
                out[c] = {
                    "code": c,
                    "name": f[1] or c,
                    "date": f[17].replace("/", "-"),
                    "time": f[18],
                    "tradeperiod": None,
                    "price": price,
                    "pre_close": pre_close,
                    "open": _fnum(f[2]),
                    "high": _fnum(f[4]),
                    "low": _fnum(f[5]),
                    "avg": round(amount / vol, 3) if vol and not is_idx else None,
                    "chg": _fnum(f[7]),
                    "pct": _fnum(f[8]),
                    "buy1": _fnum(f[9]),
                    "sell1": _fnum(f[10]),
                    "pe": _fnum(f[13]),
                    "high52": _fnum(f[15]),
                    "low52": _fnum(f[16]),
                    "turnover": None,
                    "vol": vol,
                    "amount": amount,
                    "amount_yi": amount_yi,
                    "wp": None, "np": None,
                    "top_price": None, "bottom_price": None,
                    "is_zt": False, "is_dt": False,
                    "market": "HK",
                    "currency": "HKD",
                    "five": None,
                }
        except Exception:
            pass
    return out


def hk_quote(code):
    return hk_quotes_batch([code]).get(str(code).strip().upper())


def em_quotes_batch(codes):
    """并发批量获取东方财富实时行情"""
    uniq = []
    seen = set()
    for c in codes:
        c6 = str(c).strip()[:6]
        if re.match(r"^\d{6}$", c6) and c6 not in seen:
            seen.add(c6)
            uniq.append(c6)
    if not uniq: return {}
    out = {}
    with ThreadPoolExecutor(max_workers=min(10, len(uniq))) as ex:
        for c, q in zip(uniq, ex.map(em_quote, uniq)):
            if q is not None:
                out[c] = q
    return out


def _load_ths_map(ctx=None):
    global _ths_map
    if _ths_map: return _ths_map
    cp = os.path.join(CACHE, f"ths_code_map_{dt.date.today().strftime('%Y%m%d')}.json")
    if os.path.exists(cp):
        try:
            _ths_map = json.load(open(cp))
            if _ths_map: return _ths_map
        except Exception:
            pass
    if ctx is not None:
        df = ctx.call("同花顺 概念列表", ak.stock_board_concept_name_ths, cache_key=f"thsnames|{dt.date.today()}")
    else:
        try: df = ak.stock_board_concept_name_ths()
        except Exception: df = None
    if df is not None and len(df):
        _ths_map = {str(r["name"]): str(r["code"]) for _, r in df.iterrows()}
        try: json.dump(_ths_map, open(cp, "w"), ensure_ascii=False)
        except Exception: pass
    return _ths_map or {}


def ths_names(ctx):
    return list(_load_ths_map(ctx).keys())


def ths_board_live(board_name):
    """快速获取同花顺概念板块当日实时概况"""
    mp = _load_ths_map()
    code = mp.get(board_name)
    if not code: return None
    try:
        r = _sess().get(f"https://q.10jqka.com.cn/gn/detail/code/{code}/", timeout=6)
        if r.status_code != 200: return None
        soup = BeautifulSoup(r.text, "lxml")
        box = soup.find("div", class_="board-infos")
        if not box: return None
        dts = [x.text.strip() for x in box.find_all("dt")]
        dds = [x.text.strip().replace("\n", "/") for x in box.find_all("dd")]
        return dict(zip(dts, dds)) if dts else None
    except Exception:
        return None


def map_ths(ctx, name):
    names = ths_names(ctx)
    if name in names: return name
    base = re.sub(r"概念|股|板块", "", name)
    for n in names:
        if base and (base in n or re.sub(r"概念|股|\(.*\)", "", n) == base): return n
    return None


def hk_core_info(ctx, code):
    def _fetch():
        r = _sess().get("https://emweb.securities.eastmoney.com/PC_HKF10/CoreReading/PageAjax", params={"code": code}, timeout=6)
        return r.json() if r.status_code == 200 else None
    return ctx.call(f"东财港股F10 {code}", _fetch, cache_key=f"hkcore|{code}|{dt.date.today()}")


def hk_company_profile(ctx, code):
    def _fetch():
        r = _sess().get("https://emweb.securities.eastmoney.com/PC_HKF10/CompanyProfile/PageAjax", params={"code": code}, timeout=6)
        return r.json() if r.status_code == 200 else None
    return ctx.call(f"东财港股资料 {code}", _fetch, cache_key=f"hkprof|{code}|{dt.date.today()}")


def hk_industry_peers(ctx, code, limit=25):
    def _fetch():
        r = _sess().get(
            "https://datacenter.eastmoney.com/securities/api/data/v1/get",
            params={
                "reportName": "RPT_PCF10_INDUSTRY_SCALE",
                "columns": "CORRE_SECURITY_CODE,CORRE_SECURITY_NAME,TYPE_NAME,HKTOTAL_MARKET_CAP,OPERATE_INCOME,HKTOTAL_CAP_RANK",
                "filter": f'(SECUCODE="{code}.HK")',
                "sortColumns": "HKTOTAL_CAP_RANK",
                "sortTypes": "1",
                "pageSize": "40",
            },
            timeout=8,
        )
        return (r.json().get("result") or {}).get("data") or []
    raw = ctx.call(f"东财港股同业 {code}", _fetch, cache_key=f"hkpeers|{code}|{dt.date.today()}") or []
    ind = str(raw[0]["TYPE_NAME"]) if raw and raw[0].get("TYPE_NAME") else "港股同业"
    peers = []
    for x in raw:
        c = str(x.get("CORRE_SECURITY_CODE") or "").strip()
        if not re.match(r"^\d{5}$", c) or c == code or c.startswith("8"):
            continue
        mc = x.get("HKTOTAL_MARKET_CAP")
        peers.append({
            "代码": c,
            "名称": str(x.get("CORRE_SECURITY_NAME") or c),
            "所属行业": str(x.get("TYPE_NAME") or ind),
            "总市值(亿港元)": f2(float(mc) / 1e8, 1) if mc else None,
            "行业排名": x.get("HKTOTAL_CAP_RANK"),
        })
        if len(peers) >= limit:
            break
    return ind, peers


def daily_hk(ctx, code, start, end):
    df = ctx.call(f"港股日线 {code}", ak.stock_hk_daily, cache_key=f"hkdaily|{code}|{dt.date.today()}",
                  symbol=code, adjust="")
    if df is None or len(df) == 0: return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df["ret"] = df["close"].pct_change()
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    return df if len(df) else None


def _build_divergences(B, dates, stk_ret, upr_s):
    b = B.copy()
    b["vol_ma5"] = b["vol"].rolling(5).mean().shift(1)
    b["run10"] = b["close"].shift(1) / b["close"].shift(11) - 1
    b["upper"] = (b["high"] - b["close"]) / b["close"].shift(1)
    cond_drop = (b["ret"] <= -0.02) & (b["vol"] > 1.2 * b["vol_ma5"])
    cond_shadow = (b["upper"] >= 0.03) & (b["vol"] > 1.2 * b["vol_ma5"])
    cond_breadth = (upr_s < 45) & (upr_s.shift(1) >= 80)
    divmask = (cond_drop | cond_shadow | cond_breadth) & (b["run10"] > 0.05)
    divs, idx = [], list(b.index)
    for d in b.index[divmask]:
        if d < dates[0]: continue
        i = idx.index(d)
        typ = "放量下跌" if cond_drop[d] else "放量长上影" if cond_shadow[d] else "同伴普跌"
        prev_close = b["close"].iloc[i - 1]
        post = b.iloc[i + 1:i + 4]
        ev = {"日期": str(d.date()), "类型": typ, "板块涨幅%": f2(b.loc[d, "ret"] * 100),
              "同伴上涨占比%": f2(upr_s.get(d), 0), "成交占大盘%": f2(b.loc[d, "share"]),
              "个股涨幅%": f2(stk_ret.get(d, np.nan) * 100), "收复线": f2(prev_close)}
        if len(post) == 0:
            ev.update({"分歧后天数": 0, "结果": "待观察"})
        else:
            d1 = post.index[0]
            rec = bool((post["close"] >= prev_close).any())
            up1 = upr_s.get(d1)
            sh_keep = bool(post["share"].mean() >= 0.8 * b.loc[d, "share"]) if pd.notna(b.loc[d, "share"]) else None
            ok = rec and (up1 is not None and up1 >= 60)
            ev.update({"分歧后天数": int(len(post)), "次日板块%": f2(post["ret"].iloc[0] * 100),
                       "次日同伴上涨占比%": f2(up1, 0), "3日内收复": "是" if rec else "否",
                       "成交维持": "是" if sh_keep else "否" if sh_keep is not None else None,
                       "结果": "分歧转一致✅" if ok and sh_keep is not False else ("弱修复" if rec else "未修复❌")})
        divs.append(ev)
    return divs


# ---------------------------------------------------------------- 概念建议
def suggest_concepts(query):
    ctx = Ctx()
    code, market, resolved_name = resolve_stock(query)
    if not code:
        return {"error": f"未找到匹配的 A股/港股：{query}"}
    if market == "HK":
        core = hk_core_info(ctx, code) or {}
        ind, peers = hk_industry_peers(ctx, code)
        name = resolved_name or ((core.get("zqzl") or {}).get("zqjc")) or code
        q = hk_quote(code)
        if q and q.get("name"): name = q["name"]
        concepts = []
        if ind:
            concepts.append({"name": f"港股同业：{ind}", "heat": len(peers), "tech": False, "ths": f"港股同业：{ind}"})
        concepts.append({"name": "恒生科技", "heat": 30, "tech": False, "ths": "恒生科技"})
        concepts.append({"name": "恒生指数", "heat": 80, "tech": False, "ths": "恒生指数"})
        return {"code": code, "name": name, "market": "HK", "market_label": "港股",
                "concepts": concepts, "ths_all": [c["ths"] for c in concepts], "log": ctx.log}

    kw = ctx.call("东财 个股热门概念", ak.stock_hot_keyword_em, symbol=sina_sym(code).upper())
    irm = ctx.call("巨潮 互动易", ak.stock_irm_cninfo, cache_key=f"irm|{code}|{dt.date.today()}", symbol=code)
    name = str(irm["公司简称"].iloc[0]) if irm is not None and len(irm) else (resolved_name or code)
    if name == code:
        q = em_quote(code)
        if q and q.get("name"): name = q["name"]
    out = []
    if kw is not None:
        for _, r in kw.iterrows():
            n = r["概念名称"]
            out.append({"name": n, "heat": int(r["热度"]), "tech": is_tech(n), "ths": map_ths(ctx, n)})
    return {"code": code, "name": name, "market": "A", "market_label": _a_board_label(code),
            "concepts": out, "ths_all": ths_names(ctx), "log": ctx.log}


# ---------------------------------------------------------------- 情绪 / 分时 / 买点决策
DEFAULT_DECISION_PARAMS = {
    "max_stop_pct": 5.0,
    "high_run_pct": 30.0,
    "res_pct": 60.0,
    "dt_red": 25,
    "allow_high_div": False,
}


def market_sentiment_a(date_str=None):
    """A股全市场短线情绪门禁（涨停/炸板/跌停/昨日涨停溢价）"""
    ds = (date_str or dt.date.today().strftime("%Y%m%d")).replace("-", "")
    is_today = ds >= dt.date.today().strftime("%Y%m%d")
    if is_today:
        cached = _mem_get(f"sent|{ds}", 60)
        if cached is not None: return cached
    else:
        cp = os.path.join(CACHE, f"sent_{ds}.json")
        if os.path.exists(cp):
            try: return json.load(open(cp))
            except Exception: pass

    def _safe_pool(fn):
        try:
            df = fn(date=ds)
            return df if df is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    zt = _safe_pool(ak.stock_zt_pool_em)
    zb = _safe_pool(ak.stock_zt_pool_zbgc_em)
    dt_df = _safe_pool(ak.stock_zt_pool_dtgc_em)
    prev = _safe_pool(ak.stock_zt_pool_previous_em)
    n_zt, n_zb, n_dt = len(zt), len(zb), len(dt_df)
    zb_rate = round(n_zb / (n_zt + n_zb) * 100, 1) if (n_zt + n_zb) else 0.0
    max_lb = int(pd.to_numeric(zt["连板数"], errors="coerce").max()) if n_zt and "连板数" in zt.columns else 0
    prev_pcts = pd.to_numeric(prev["涨跌幅"], errors="coerce").dropna() if len(prev) and "涨跌幅" in prev.columns else pd.Series(dtype=float)
    res = {
        "market": "A",
        "date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}" if len(ds) == 8 else ds,
        "zt": n_zt,
        "zb": n_zb,
        "dt": n_dt,
        "zb_rate": zb_rate,
        "max_lb": max_lb,
        "prev_cnt": len(prev),
        "prev_avg_pct": f2(prev_pcts.mean(), 2) if len(prev_pcts) else None,
        "prev_red_pct": f2((prev_pcts > 0).mean() * 100, 1) if len(prev_pcts) else None,
    }
    if is_today:
        _mem_set(f"sent|{ds}", res)
    elif (n_zt + n_zb + n_dt) > 0:
        try: json.dump(res, open(os.path.join(CACHE, f"sent_{ds}.json"), "w"), ensure_ascii=False)
        except Exception: pass
    return res


def intraday_a_metrics(code, pre_close=None, prev_day_amt=None, target_date=None):
    """A股1分钟分时与VWAP均价线承接指标"""
    code = str(code).strip()[:6]
    if not re.match(r"^\d{6}$", code): return None
    ck = f"m1|{code}|{target_date or 'latest'}"
    cached = _mem_get(ck, 30)
    if cached is not None:
        # 若调用方补充了 pre_close / prev_day_amt，按最新参数更新衍生指标
        res = dict(cached)
    else:
        try:
            df = ak.stock_zh_a_minute(symbol=sina_sym(code), period="1")
        except Exception:
            return None
        if df is None or len(df) == 0: return None
        df = df.copy()
        df["dstr"] = df["day"].astype(str).str.slice(0, 10)
        td = target_date if (target_date and (df["dstr"] == target_date).any()) else df["dstr"].iloc[-1]
        day_df = df[df["dstr"] == td].copy()
        if len(day_df) == 0: return None
        for col in ("open", "high", "low", "close", "volume", "amount"):
            day_df[col] = pd.to_numeric(day_df[col], errors="coerce")
        day_df = day_df.dropna(subset=["close", "volume"])
        if len(day_df) == 0: return None
        cvol = day_df["volume"].cumsum().replace(0, np.nan)
        camt = day_df["amount"].cumsum()
        day_df["vwap"] = (camt / cvol).fillna(day_df["close"])
        res = {
            "date": td,
            "times": [str(x)[11:16] for x in day_df["day"]],
            "prices": [round(float(x), 2) for x in day_df["close"]],
            "vwap": [round(float(x), 2) for x in day_df["vwap"]],
            "open_price": round(float(day_df["open"].iloc[0]), 2),
            "intraday_low": round(float(day_df["low"].min()), 2),
            "intraday_high": round(float(day_df["high"].max()), 2),
            "latest_price": round(float(day_df["close"].iloc[-1]), 2),
            "latest_vwap": round(float(day_df["vwap"].iloc[-1]), 2),
            "above_vwap_now": bool(day_df["close"].iloc[-1] >= day_df["vwap"].iloc[-1]),
            "above_vwap_pct": round(float((day_df["close"] >= day_df["vwap"]).mean() * 100), 1),
            "first15_high": round(float(day_df.iloc[:15]["high"].max()), 2),
            "first30_amt": float(day_df.iloc[:30]["amount"].sum()),
        }
        _mem_set(ck, res)
        res = dict(res)

    pc = _fnum(pre_close)
    res["pre_close"] = pc
    res["open_pct"] = f2((res["open_price"] / pc - 1) * 100, 2) if pc and pc > 0 else None
    res["first15_red"] = bool(res["first15_high"] >= pc) if pc and pc > 0 else None
    pa = _fnum(prev_day_amt)
    res["first30_amt_ratio"] = f2(res["first30_amt"] / pa * 100, 1) if pa and pa > 0 else None
    return res


def _compute_role_and_pos(stk, stk1y, dates, Rt, At, ignition_date=None):
    """计算位置指标（距启动涨幅/MA5/MA10）与板块角色/卡位警告"""
    price = float(stk1y["close"].iloc[-1])
    ma5 = float(stk1y["close"].tail(5).mean()) if len(stk1y) >= 5 else None
    ma10 = float(stk1y["close"].tail(10).mean()) if len(stk1y) >= 10 else None
    pre_close = float(stk1y["close"].iloc[-2]) if len(stk1y) >= 2 else None
    prev_day_amt = float(stk1y["amount"].iloc[-2]) if len(stk1y) >= 2 and "amount" in stk1y.columns else None
    amt_ma5 = float(stk1y["amount"].tail(6).iloc[:-1].mean()) if len(stk1y) >= 6 and "amount" in stk1y.columns else None
    latest_amt = float(stk1y["amount"].iloc[-1]) if "amount" in stk1y.columns else None
    vol_ratio = f2(latest_amt / amt_ma5, 2) if amt_ma5 and amt_ma5 > 0 and latest_amt is not None else None

    run_pct = None
    if ignition_date:
        ig = pd.Timestamp(ignition_date)
        before_ig = stk1y[stk1y.index < ig]
        base_px = float(before_ig["close"].iloc[-1]) if len(before_ig) else float(stk1y.loc[ig, "open"]) if ig in stk1y.index else None
        if base_px and base_px > 0:
            run_pct = f2((price / base_px - 1) * 100, 1)
    if run_pct is None and len(stk1y) >= 11:
        run_pct = f2((price / float(stk1y["close"].iloc[-11]) - 1) * 100, 1)

    role_type, role_label = "follow", "后排跟风"
    run_rank, amt_rank, peer_n = None, None, int(Rt.shape[1]) if Rt is not None else 0
    cut_in_warn, cut_in_names = False, []
    if Rt is not None and Rt.shape[1]:
        w = min(10, len(dates))
        peer_cum = (1.0 + Rt.tail(w).fillna(0.0)).prod() - 1.0
        stk_cum = float((1.0 + stk["ret"].tail(w).fillna(0.0)).prod() - 1.0)
        run_rank = int((peer_cum > stk_cum).sum() + 1)
        peer_amt5 = At.tail(5).mean()
        stk_amt5 = float(stk["amount"].tail(5).mean()) if "amount" in stk.columns else 0.0
        amt_rank = int((peer_amt5 > stk_amt5).sum() + 1)
        if run_rank <= max(2, int(round(peer_n * 0.15))) and stk_cum > 0.05:
            role_type, role_label = "leader", "核心龙头"
        elif amt_rank <= 3 and stk_cum > 0 and (ma10 is None or price >= ma10 * 0.98):
            role_type, role_label = "midcap", "容量中军"
        elif run_rank <= max(5, int(round(peer_n * 0.35))) and stk_cum > 0:
            role_type, role_label = "front", "前排助攻"
        # 卡位警告：同伴最新日大涨≥8%且近5日累计涨幅反超本股，同时本股当日跑输同伴中位数
        peer_5d = (1.0 + Rt.tail(5).fillna(0.0)).prod() - 1.0
        stk_5d = float((1.0 + stk["ret"].tail(5).fillna(0.0)).prod() - 1.0)
        last_r = Rt.iloc[-1]
        med_r = float(last_r.median()) if last_r.notna().any() else 0.0
        stk_last = float(stk["ret"].iloc[-1]) if pd.notna(stk["ret"].iloc[-1]) else 0.0
        cut_cands = last_r[(last_r >= 0.08) & (peer_5d > stk_5d)].index.tolist()
        if cut_cands and stk_last < med_r:
            cut_in_warn = True
            cut_in_names = [str(c) for c in cut_cands[:3]]

    return {
        "price": f2(price),
        "pre_close": f2(pre_close),
        "latest_low": f2(float(stk1y["low"].iloc[-1])) if "low" in stk1y.columns else None,
        "latest_high": f2(float(stk1y["high"].iloc[-1])) if "high" in stk1y.columns else None,
        "prev_day_amt": prev_day_amt,
        "amt_ma5": amt_ma5,
        "vol_ratio": vol_ratio,
        "ma5": f2(ma5),
        "ma10": f2(ma10),
        "run_pct": run_pct,
        "role_type": role_type,
        "role_label": role_label,
        "run_rank": run_rank,
        "amt_rank": amt_rank,
        "peer_n": peer_n,
        "cut_in_warn": cut_in_warn,
        "cut_in_names": cut_in_names,
    }


def _norm_params(params):
    p = dict(DEFAULT_DECISION_PARAMS)
    if isinstance(params, dict):
        for k, fn in (("max_stop_pct", float), ("high_run_pct", float), ("res_pct", float), ("dt_red", int)):
            if params.get(k) is not None:
                try: p[k] = fn(params[k])
                except Exception: pass
        if "allow_high_div" in params:
            p["allow_high_div"] = bool(params["allow_high_div"])
    return p


def compute_buy_signals(signal_ctx, live=None, params=None):
    """基于大盘情绪门禁、位置分歧、板块角色、盘中承接计算一票否决与三类买点状态"""
    cfg = _norm_params(params)
    ctx = dict(signal_ctx or {})
    live = live or {}
    market = ctx.get("market", "A")
    stock_l = live.get("stock") or {}
    ps = live.get("peers_summary") or {}
    bl = live.get("board_live") or {}
    intra = live.get("intraday") or ctx.get("intraday") or {}
    sent = live.get("sentiment") or ctx.get("sentiment") or {}

    price = _fnum(stock_l.get("price")) or _fnum(ctx.get("price"))
    pre_close = _fnum(stock_l.get("pre_close")) or _fnum(ctx.get("pre_close"))
    intraday_low = _fnum(intra.get("intraday_low")) or _fnum(stock_l.get("low")) or _fnum(ctx.get("latest_low"))
    latest_vwap = _fnum(intra.get("latest_vwap")) or _fnum(stock_l.get("avg"))
    open_px = _fnum(intra.get("open_price")) or _fnum(stock_l.get("open"))
    open_pct = _fnum(intra.get("open_pct"))
    if open_pct is None and open_px and pre_close and pre_close > 0:
        open_pct = f2((open_px / pre_close - 1) * 100, 2)

    above_vwap_now = intra.get("above_vwap_now")
    if above_vwap_now is None and price is not None and latest_vwap is not None:
        above_vwap_now = bool(price >= latest_vwap)
    above_vwap_pct = _fnum(intra.get("above_vwap_pct"))
    first15_red = intra.get("first15_red")
    if first15_red is None and open_pct is not None and open_pct >= 0:
        first15_red = True
    first30_amt_ratio = _fnum(intra.get("first30_amt_ratio"))
    res_trend = live.get("res_trend") or "flat"

    # 若实时交易日比静态报告最后一天新，动态修正 MA5/MA10/距启动涨幅/分歧距今天数
    base_price = _fnum(ctx.get("price"))
    ma5 = _fnum(ctx.get("ma5"))
    ma10 = _fnum(ctx.get("ma10"))
    run_pct = _fnum(ctx.get("run_pct"))
    live_date = stock_l.get("date")
    last_date = ctx.get("last_date")
    is_new_live_day = bool(live_date and last_date and live_date > last_date and price and base_price and base_price > 0)
    if is_new_live_day and run_pct is not None:
        run_pct = f2(((1 + run_pct / 100.0) * (price / base_price) - 1) * 100, 1)
    ma5_bias = f2((price / ma5 - 1) * 100, 1) if price and ma5 and ma5 > 0 else None
    ma10_bias = f2((price / ma10 - 1) * 100, 1) if price and ma10 and ma10 > 0 else None

    div_count = int(ctx.get("div_count") or 0)
    last_div_date = ctx.get("last_div_date")
    last_div_age = ctx.get("last_div_age")
    if last_div_date and live_date:
        if live_date > last_div_date and (last_div_age is None or last_div_age == 0):
            last_div_age = 1
        elif live_date == last_div_date:
            last_div_age = 0
    div_low = _fnum(ctx.get("div_low"))
    div_recover_px = _fnum(ctx.get("div_recover_px"))
    board_est_px = None
    if bl.get("昨收") and bl.get("板块涨幅"):
        _pre = _fnum(bl.get("昨收")); _bp = _fnum(bl.get("板块涨幅"))
        if _pre and _bp is not None:
            board_est_px = round(_pre * (1 + _bp / 100.0), 2)
    board_last_px = board_est_px or _fnum(ctx.get("board_last_px"))

    peer_up_ratio = _fnum(ps.get("up_ratio")) if ps else _fnum(ctx.get("peer_up_ratio"))
    peer_tot = int(ps.get("total") or ctx.get("peer_n") or 0)
    lt5_cnt = int(ps.get("lt5") if ps else (ctx.get("peer_lt5") or 0))
    lt5_ratio = round(lt5_cnt / peer_tot * 100, 1) if peer_tot else 0.0
    gt_strong = int((ps.get("zt") or 0) + (ps.get("gt5") or 0) if market == "A" and ps else
                    (ps.get("gt10") or 0) if ps else (ctx.get("peer_zt") or 0))
    gap = _fnum(ps.get("gap")) if ps else _fnum(ctx.get("gap"))
    vol_ratio = _fnum(ctx.get("vol_ratio"))
    if stock_l.get("amount") and ctx.get("amt_ma5") and ctx["amt_ma5"] > 0:
        vol_ratio = f2(float(stock_l["amount"]) / float(ctx["amt_ma5"]), 2)

    # 1. 大盘情绪门禁
    if market == "A":
        n_zt = int(sent.get("zt") or 0); n_dt = int(sent.get("dt") or 0)
        zb_rate = _fnum(sent.get("zb_rate")) or 0.0
        prev_avg = _fnum(sent.get("prev_avg_pct"))
        if n_dt >= cfg["dt_red"] or zb_rate >= 40 or (prev_avg is not None and prev_avg < -1.0):
            s_st, s_lbl = "red", "亏钱效应重"
        elif n_zt >= 45 and n_dt <= 15 and zb_rate <= 30 and (prev_avg is None or prev_avg > 0):
            s_st, s_lbl = "green", "情绪健康"
        else:
            s_st, s_lbl = "yellow", "震荡分化"
        s_det = f"涨停 {n_zt} / 跌停 {n_dt} · 炸板 {zb_rate}% · 昨涨停溢价 {f'{prev_avg:+.2f}%' if prev_avg is not None else '-'}"
    else:
        hsi_pct = _fnum(sent.get("hsi_pct")); ht_pct = _fnum(sent.get("hstech_pct"))
        if (hsi_pct is not None and hsi_pct <= -2.0) or (ht_pct is not None and ht_pct <= -3.0) or lt5_ratio >= 25:
            s_st, s_lbl = "red", "港股情绪偏弱"
        elif (ht_pct is not None and ht_pct > 0) and lt5_ratio < 10:
            s_st, s_lbl = "green", "情绪偏暖"
        else:
            s_st, s_lbl = "yellow", "震荡分化"
        s_det = f"恒指 {f'{hsi_pct:+.2f}%' if hsi_pct is not None else '-'} · 恒科 {f'{ht_pct:+.2f}%' if ht_pct is not None else '-'} · 同业大跌 {lt5_ratio}%"

    # 2. 位置与分歧
    tv_pct = _fnum(ctx.get("turnover_pct1y"))
    is_high = (div_count >= 3) or (run_pct is not None and run_pct >= cfg["high_run_pct"]) or (tv_pct is not None and tv_pct >= 0.95)
    is_low = (div_count <= 1) and (run_pct is None or run_pct < cfg["high_run_pct"] * 0.5) and (ma5_bias is None or ma5_bias < 10)
    pos_st = "red" if is_high else ("green" if is_low else "yellow")
    pos_lbl = f"{'高位' if is_high else '低位' if is_low else '中位'}·第{div_count}次分歧"
    pos_det = f"距启动 {f'{run_pct:+.1f}%' if run_pct is not None else '-'} · MA5乖离 {f'{ma5_bias:+.1f}%' if ma5_bias is not None else '-'}"

    # 3. 板块角色
    role_type = ctx.get("role_type") or "follow"
    role_label = ctx.get("role_label") or "后排跟风"
    cut_warn = bool(ctx.get("cut_in_warn"))
    role_st = "green" if role_type in ("leader", "midcap") and not cut_warn else ("yellow" if role_type == "front" or cut_warn else "red")
    rk = f"涨幅第{ctx.get('run_rank')}/{peer_tot or ctx.get('peer_n') or '-'} · 成交第{ctx.get('amt_rank') or '-'}"
    role_det = rk + (f" · ⚠疑似卡位:{','.join(ctx.get('cut_in_names') or [])}" if cut_warn else " · 暂无卡位")

    # 4. 盘中承接
    in_st = "green" if (above_vwap_now and (above_vwap_pct is None or above_vwap_pct >= 55)) else (
        "red" if (above_vwap_now is False and open_pct is not None and open_pct < -2.0) else "yellow")
    in_lbl = "均线上方强承接" if in_st == "green" else ("弱势承接差" if in_st == "red" else "均线附近博弈")
    vol_lbl = f"早盘量比 {first30_amt_ratio:.0f}%" if first30_amt_ratio is not None else (f"日量比 {vol_ratio}x" if vol_ratio is not None else "日量比 -")
    in_det = f"开盘 {f'{open_pct:+.1f}%' if open_pct is not None else '-'} · 均线上时长 {f'{above_vwap_pct:.0f}%' if above_vwap_pct is not None else '-'} · {vol_lbl}"

    # 硬否决
    vetoes = []
    if div_count >= 1 and peer_up_ratio is not None and peer_up_ratio < 35 and lt5_ratio >= 20:
        vetoes.append(f"板块退潮：分歧后同伴上涨占比仅 {peer_up_ratio}% 且大跌≤-5%占比 {lt5_ratio}%（≥20%）")
    if div_low and price and price < div_low:
        vetoes.append(f"跌破分歧日低点：现价 {price} < 分歧低点 {div_low}")
    elif ma10 and price and price < ma10 * 0.98:
        vetoes.append(f"有效跌破10日线：现价 {price} < MA10×0.98（{round(ma10*0.98,2)}）")
    if is_high and ctx.get("lhb_one_day_dom"):
        vetoes.append("高位派发风险：处高位极端区且龙虎榜买方重复/一日游主导")
    if div_count >= 3 and not cfg["allow_high_div"]:
        vetoes.append(f"高位第 {div_count} 次分歧：默认不参与第3次及以上高位分歧")

    def _stop_info(sp):
        if sp is None or not price or price <= 0:
            return None, None, False
        sp = round(float(sp), 2)
        spct = round((sp / price - 1) * 100, 2)
        ok = (sp <= price) and (abs(spct) <= cfg["max_stop_pct"])
        return sp, spct, ok

    def _mk_mode(mid, name, checks, sp):
        sp, spct, sok = _stop_info(sp)
        checks = list(checks) + [{"ok": sok, "text": f"止损空间 ≤ {cfg['max_stop_pct']}%（失效位 {sp if sp is not None else '-'}，{f'{spct:+.1f}%' if spct is not None else '-'}）"}]
        if vetoes:
            st = "blocked"
        elif all(c["ok"] for c in checks):
            st = "triggered"
        else:
            st = "wait"
        return {"id": mid, "name": name, "status": st, "stop_price": sp, "stop_pct": spct, "stop_ok": sok, "checks": checks}

    # 模式 1：弱转强
    sp1_cands = [x for x in (intraday_low, round(pre_close * 0.97, 2) if pre_close else None) if x is not None]
    sp1 = min(sp1_cands) if sp1_cands else None
    m1 = _mk_mode("weak_to_strong", "模式 1：弱转强", [
        {"ok": role_type != "follow", "text": f"角色为龙头/中军/前排（当前：{role_label}）"},
        {"ok": last_div_age in (0, 1, 2), "text": f"近1~2日发生过分歧（分歧距今：{last_div_age if last_div_age is not None else '无'} 日）"},
        {"ok": bool((open_pct is not None and open_pct >= -1.0) or first15_red), "text": f"开盘该弱不弱（开盘 {f'{open_pct:+.1f}%' if open_pct is not None else '-'}，15分内翻红：{'是' if first15_red else '否'}）"},
        {"ok": bool(above_vwap_now and (above_vwap_pct is None or above_vwap_pct >= 55) and ((first30_amt_ratio is not None and first30_amt_ratio >= 20) or (vol_ratio is not None and vol_ratio >= 1.0))),
         "text": f"站稳分时均线且量能达标（均线上{f'{above_vwap_pct:.0f}%' if above_vwap_pct is not None else ('是' if above_vwap_now else '否')}，{vol_lbl}）"},
        {"ok": bool(peer_up_ratio is not None and peer_up_ratio >= max(50.0, cfg["res_pct"] - 10.0) and res_trend != "down" and s_st != "red"),
         "text": f"同伴上涨≥{int(max(50.0, cfg['res_pct']-10.0))}%且大盘非红灯（当前 {peer_up_ratio if peer_up_ratio is not None else '-'}%，大盘{'红灯' if s_st=='red' else '正常'}）"},
    ], sp1)

    # 模式 2：核心分歧低吸
    sp2_cands = [x for x in (div_low, round(ma5 * 0.98, 2) if ma5 else None) if x is not None]
    sp2 = min(sp2_cands) if sp2_cands else None
    supp_ref = div_low or ma5
    near_supp = bool(price and supp_ref and (supp_ref * 0.99 <= price <= supp_ref * 1.03))
    bounce_ok = bool(price and intraday_low and intraday_low > 0 and (price / intraday_low - 1) * 100 >= 0.8)
    corr20 = _fnum(ctx.get("corr20"))
    m2 = _mk_mode("core_dip", "模式 2：核心低吸", [
        {"ok": role_type in ("leader", "midcap"), "text": f"仅限龙头或容量中军（当前：{role_label}）"},
        {"ok": (not is_high) and div_count <= 2, "text": f"非高位极端区且第1~2次分歧（当前：{pos_lbl}）"},
        {"ok": bool((corr20 is None or corr20 > 0.5) and (peer_up_ratio is None or peer_up_ratio >= 35)),
         "text": f"主线未破且同伴未退潮（相关 {corr20 or '-'}，上涨占比 {peer_up_ratio if peer_up_ratio is not None else '-'}%）"},
        {"ok": near_supp and bounce_ok,
         "text": f"回踩支撑({supp_ref or '-'})并自日内低点企稳回升≥0.8%（现价 {price or '-'}，低点 {intraday_low or '-'}）"},
    ], sp2)

    # 模式 3：反包确认
    sp3_cands = [x for x in (div_low, round(latest_vwap * 0.97, 2) if latest_vwap else None) if x is not None]
    sp3 = max(sp3_cands) if (div_low and sp3_cands) else (round(ma5 * 0.98, 2) if ma5 else None)
    rec_ok = bool(last_div_age in (0, 1, 2, 3) and div_recover_px and board_last_px and board_last_px >= div_recover_px)
    m3 = _mk_mode("rebound_confirm", "模式 3：反包确认", [
        {"ok": role_type != "follow", "text": f"角色为龙头/中军/前排（当前：{role_label}）"},
        {"ok": bool(rec_ok and (vol_ratio is None or vol_ratio >= 1.0)),
         "text": f"分歧后放量收复收复线（板块 {board_last_px or '-'} vs 收复线 {div_recover_px or '-'}，量比 {vol_ratio or '-'}x）"},
        {"ok": bool(peer_up_ratio is not None and peer_up_ratio >= cfg["res_pct"] and gt_strong >= 2),
         "text": f"板块共振达标（上涨占比 {peer_up_ratio if peer_up_ratio is not None else '-'}% ≥ {int(cfg['res_pct'])}%，强势助攻 {gt_strong} 只）"},
        {"ok": bool((gap is None or gap > 0) and s_st != "red"),
         "text": f"跑赢同伴且大盘非红灯（偏离 {f'{gap:+.1f}%' if gap is not None else '-'}，大盘{'红灯' if s_st=='red' else '正常'}）"},
    ], sp3)

    modes = [m1, m2, m3]
    trig = [m["name"].split("：")[1] for m in modes if m["status"] == "triggered"]
    if vetoes:
        overall, overall_label = "red", "禁止买入（触发一票否决）"
    elif trig:
        overall, overall_label = "green", "可关注（" + " / ".join(trig) + "）"
    else:
        overall, overall_label = "yellow", "观望（买入条件未齐）"

    return {
        "overall": overall,
        "overall_label": overall_label,
        "params": cfg,
        "vetoes": vetoes,
        "dims": {
            "sentiment": {"status": s_st, "title": "大盘情绪门禁", "label": s_lbl, "detail": s_det},
            "position": {"status": pos_st, "title": "位置与分歧", "label": pos_lbl, "detail": pos_det},
            "role": {"status": role_st, "title": "板块角色", "label": role_label, "detail": role_det},
            "intraday": {"status": in_st, "title": "盘中承接", "label": in_lbl, "detail": in_det},
        },
        "modes": modes,
        "updated_at": dt.datetime.now().strftime("%H:%M:%S"),
    }


def ths_concept_top_peers(ctx, board_name):
    """获取同花顺概念页前排成分股（单页HTML直取，无需翻页403接口）"""
    mp = _load_ths_map(ctx)
    bcode = mp.get(board_name)
    if not bcode: return []
    def _fetch():
        r = _sess().get(f"https://q.10jqka.com.cn/gn/detail/code/{bcode}/", timeout=8)
        if r.status_code != 200: return []
        soup = BeautifulSoup(r.text, "lxml")
        out = []
        for tr in soup.select("table.m-table tbody tr"):
            tds = [td.text.strip() for td in tr.find_all("td")]
            if len(tds) >= 3 and re.match(r"^\d{6}$", tds[1]):
                out.append({"代码": tds[1], "名称": tds[2], "来源": f"同花顺·{board_name}"})
        return out
    return ctx.call(f"同花顺 成分前排 {board_name}", _fetch, cache_key=f"thspeers|{bcode}|{dt.date.today()}") or []


def sina_concept_peers(ctx, themes, limit=35):
    """通过新浪概念板块匹配并按成交额拉取真实概念成分股"""
    df = ctx.call("新浪 概念列表", ak.stock_sector_spot, cache_key=f"sinaclist|{dt.date.today()}", indicator="概念")
    if df is None or len(df) == 0: return None, []
    names = list(df["板块"].astype(str))
    labels = dict(zip(df["板块"].astype(str), df["label"].astype(str)))
    matched = None
    for t in themes:
        if t in labels:
            matched = t; break
    if not matched:
        for t in themes:
            base = re.sub(r"概念|股|板块|\(.*\)", "", t).strip()
            hits = [n for n in names if base and (base in n or n.replace("概念", "") in base)]
            if hits:
                matched = hits[0]; break
    if not matched:
        for t in themes:
            keys = [t[:2]] if len(t) >= 2 else []
            if "信创" in t or "软件" in t: keys += ["国产软件", "软件"]
            if "鸿蒙" in t or "昇腾" in t or "欧拉" in t: keys += ["华为"]
            for k in keys:
                hits = [n for n in names if k in n]
                if hits:
                    matched = hits[0]; break
            if matched: break
    if not matched: return None, []
    node = labels[matched]
    def _fetch():
        r = _sess().get(
            "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/Market_Center.getHQNodeData",
            params={"page": "1", "num": str(limit + 5), "sort": "amount", "asc": "0", "node": node},
            timeout=8,
        )
        data = r.json() if r.status_code == 200 else []
        out = []
        for it in (data or []):
            c = str(it.get("code") or "").strip()
            if re.match(r"^\d{6}$", c):
                out.append({"代码": c, "名称": str(it.get("name") or c), "来源": f"新浪·{matched}",
                            "成交额(亿)": f2(float(it.get("amount") or 0) / 1e8, 2)})
        return out[:limit]
    res = ctx.call(f"新浪 成分股 {matched}", _fetch, cache_key=f"sinapeers|{node}|{dt.date.today()}") or []
    return matched, res


def _build_replay_frames(market, stk, stk1y, dates, B, Rt, At, divs, ignition_date, lhb_bad=False):
    """构建历史分歧日及T+1..T+3的无未来函数回放样本帧"""
    idx_set = set()
    date_to_pos = {d: i for i, d in enumerate(dates)}
    for ev in divs:
        dt_ev = pd.Timestamp(ev["日期"])
        if dt_ev in date_to_pos:
            p = date_to_pos[dt_ev]
            for off in (0, 1, 2, 3):
                if p + off < len(dates) - 1:
                    idx_set.add(p + off)
    if not idx_set and len(dates) >= 7:
        for p in range(max(5, len(dates) - 6), len(dates) - 1):
            idx_set.add(p)

    frames = []
    for i in sorted(idx_set):
        dt_i = dates[i]
        dstr = str(dt_i.date())
        stk_i = stk.iloc[:i + 1]
        stk1y_i = stk1y[stk1y.index <= dt_i]
        Rt_i = Rt.iloc[:i + 1]
        At_i = At.iloc[:i + 1]
        B_i = B[B.index <= dt_i]
        if len(stk_i) < 6 or len(B_i) < 2: continue

        pos_i = _compute_role_and_pos(stk_i, stk1y_i, stk_i.index, Rt_i, At_i, ignition_date)
        past_divs = [ev for ev in divs if ev["日期"] <= dstr]
        run_divs = [ev for ev in past_divs if not ignition_date or ev["日期"] >= str((pd.Timestamp(ignition_date) - pd.Timedelta(days=3)).date())]
        last_ev = past_divs[-1] if past_divs else None
        div_dt = pd.Timestamp(last_ev["日期"]) if last_ev else None
        div_age = int((stk_i.index > div_dt).sum()) if div_dt is not None else None
        div_low = f2(float(stk_i.loc[div_dt, "low"])) if (div_dt is not None and div_dt in stk_i.index and "low" in stk_i.columns) else None

        ew_i = Rt_i.mean(axis=1) if Rt_i.shape[1] else pd.Series(dtype=float)
        upr_i = ((Rt_i > 0).sum(axis=1) / Rt_i.notna().sum(axis=1) * 100) if Rt_i.shape[1] else pd.Series(dtype=float)
        peer_up = f2(float(upr_i.iloc[-1]), 1) if len(upr_i) and pd.notna(upr_i.iloc[-1]) else None
        corr20 = f2(stk_i["ret"].tail(20).corr(ew_i.tail(20))) if len(ew_i) else None

        if market == "A" and "turnover" in stk1y_i.columns and stk1y_i["turnover"].dropna().shape[0]:
            tv_i = stk1y_i["turnover"].dropna()
            tv_pct = f2(float((tv_i < tv_i.iloc[-1]).mean()))
        else:
            am_i = stk1y_i["amount"].dropna()
            tv_pct = f2(float((am_i < am_i.iloc[-1]).mean())) if len(am_i) else None

        sent_i = {}
        if market == "A":
            cp = os.path.join(CACHE, f"sent_{dstr.replace('-', '')}.json")
            if os.path.exists(cp):
                try: sent_i = json.load(open(cp))
                except Exception: pass

        op = float(stk_i["open"].iloc[-1]) if "open" in stk_i.columns else float(stk_i["close"].iloc[-1])
        hi = float(stk_i["high"].iloc[-1]) if "high" in stk_i.columns else op
        lo = float(stk_i["low"].iloc[-1]) if "low" in stk_i.columns else op
        cl = float(stk_i["close"].iloc[-1])
        pc = pos_i.get("pre_close")
        intra_i = {
            "open_price": f2(op),
            "open_pct": f2((op / pc - 1) * 100, 2) if pc and pc > 0 else None,
            "intraday_low": f2(lo),
            "above_vwap_now": bool(cl >= (op + hi + lo + cl) / 4.0),
            "above_vwap_pct": None,
            "first15_red": bool(hi >= pc) if pc and pc > 0 else None,
            "first30_amt_ratio": None,
        }
        ctx_i = {
            **pos_i,
            "market": market,
            "last_date": dstr,
            "last_stk_ret": f2(float(stk_i["ret"].iloc[-1]) * 100, 2) if pd.notna(stk_i["ret"].iloc[-1]) else None,
            "turnover_pct1y": tv_pct,
            "corr20": corr20,
            "peer_up_ratio": peer_up,
            "peer_lt5": int((Rt_i.iloc[-1] < -0.05).sum()) if Rt_i.shape[1] else 0,
            "peer_zt": int((Rt_i.iloc[-1] > (0.08 if market == "HK" else 0.05)).sum()) if Rt_i.shape[1] else 0,
            "gap": f2((float(stk_i["ret"].iloc[-1]) - float(ew_i.iloc[-1])) * 100, 2) if len(ew_i) and pd.notna(ew_i.iloc[-1]) else None,
            "div_count": len(run_divs),
            "last_div_date": last_ev["日期"] if last_ev else None,
            "last_div_age": div_age,
            "div_low": div_low,
            "div_recover_px": last_ev["收复线"] if last_ev else None,
            "board_last_px": f2(float(B_i["close"].iloc[-1]), 2),
            "lhb_one_day_dom": lhb_bad,
            "sentiment": sent_i,
            "intraday": intra_i,
        }
        fwd = stk.iloc[i + 1:i + 4]
        next1 = f2((float(fwd["close"].iloc[0]) / cl - 1) * 100, 2) if len(fwd) else None
        max3 = f2((float(fwd["high"].max() if "high" in fwd.columns else fwd["close"].max()) / cl - 1) * 100, 2) if len(fwd) else None
        min3 = f2((float(fwd["low"].min() if "low" in fwd.columns else fwd["close"].min()) / cl - 1) * 100, 2) if len(fwd) else None
        rel_tag = "分歧日" if div_age == 0 else (f"分歧T+{div_age}" if div_age is not None and div_age <= 3 else "近期样本")
        frames.append({
            "date": dstr, "rel_tag": rel_tag, "day_pct": ctx_i["last_stk_ret"],
            "peer_up_ratio": peer_up, "ctx": ctx_i,
            "forward": {"next1_pct": next1, "max3_pct": max3, "min3_pct": min3},
        })
    return frames


def evaluate_replay(frames, params=None):
    """按给定参数对历史分歧回放帧进行无未来函数评估"""
    if not frames:
        return {"rows": [], "summary": {"total": 0, "triggered": 0, "vetoed": 0, "wait": 0}}
    out_rows = []
    trig_n1, trig_m3, veto_n1, veto_mn3 = [], [], [], []
    cnt = {"triggered": 0, "vetoed": 0, "wait": 0}
    for fr in frames:
        dec = compute_buy_signals(fr["ctx"], params=params)
        ov = dec["overall"]
        fwd = fr.get("forward") or {}
        n1, m3, mn3 = fwd.get("next1_pct"), fwd.get("max3_pct"), fwd.get("min3_pct")
        trig_modes = [m["name"].split("：")[1] for m in dec["modes"] if m["status"] == "triggered"]
        best_stop = next((m["stop_price"] for m in dec["modes"] if m["status"] == "triggered"), dec["modes"][0].get("stop_price"))
        if ov == "green":
            cnt["triggered"] += 1
            lbl = "🟢 触发买入"
            if n1 is not None: trig_n1.append(n1)
            if m3 is not None: trig_m3.append(m3)
        elif ov == "red":
            cnt["vetoed"] += 1
            lbl = "🔴 否决"
            if n1 is not None: veto_n1.append(n1)
            if mn3 is not None: veto_mn3.append(mn3)
        else:
            cnt["wait"] += 1
            lbl = "🟡 观望"
        out_rows.append({
            "日期": fr["date"],
            "节点": fr["rel_tag"],
            "当日%": fr["day_pct"],
            "同伴上涨%": fr["peer_up_ratio"],
            "结论": lbl,
            "命中模式": " / ".join(trig_modes) if trig_modes else (dec["vetoes"][0][:14] if dec["vetoes"] else "-"),
            "失效位": best_stop,
            "次日%": n1,
            "3日最高%": m3,
            "3日最低%": mn3,
        })
    summary = {
        "total": len(out_rows),
        "triggered": cnt["triggered"],
        "vetoed": cnt["vetoed"],
        "wait": cnt["wait"],
        "trig_avg_next1": f2(sum(trig_n1) / len(trig_n1), 2) if trig_n1 else None,
        "trig_avg_max3": f2(sum(trig_m3) / len(trig_m3), 2) if trig_m3 else None,
        "trig_win_rate": f2(sum(x > 0 for x in trig_m3) / len(trig_m3) * 100, 1) if trig_m3 else None,
        "veto_avg_next1": f2(sum(veto_n1) / len(veto_n1), 2) if veto_n1 else None,
        "veto_avg_min3": f2(sum(veto_mn3) / len(veto_mn3), 2) if veto_mn3 else None,
    }
    return {"rows": out_rows, "summary": summary}


# ---------------------------------------------------------------- 主分析
def analyze(code, themes, peers=None, end=None, progress=None, refresh=False):
    resolved_code, market, resolved_name = resolve_stock(code)
    if not resolved_code:
        raise RuntimeError(f"未找到股票：{code}")
    if market == "HK":
        return analyze_hk(resolved_code, themes, peers, end, progress, refresh, resolved_name)
    code = resolved_code
    ctx = Ctx(progress, refresh)
    P = ctx.progress
    end = end or dt.date.today().strftime("%Y%m%d")
    start = (pd.Timestamp(end) - pd.Timedelta(days=100)).strftime("%Y%m%d")
    start_1y = (pd.Timestamp(end) - pd.Timedelta(days=380)).strftime("%Y%m%d")
    R = {"meta": {"code": code, "market": "A", "currency": "CNY", "themes": themes, "end": end,
                  "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}}

    P("个股日线", 3)
    stk1y = daily(ctx, code, start_1y, end)
    if stk1y is None: raise RuntimeError("个股日线获取失败，检查代码或网络")
    q_main = None
    if end >= dt.date.today().strftime("%Y%m%d"):
        q_main = em_quote(code)
        if q_main and q_main.get("date") and q_main.get("price") and q_main["price"] > 0 and q_main.get("vol") and q_main["vol"] > 0:
            q_dt = pd.Timestamp(q_main["date"])
            if q_dt > stk1y.index[-1]:
                row = {"open": q_main["open"] or q_main["price"], "high": q_main["high"] or q_main["price"],
                       "low": q_main["low"] or q_main["price"], "close": q_main["price"],
                       "volume": q_main["vol"] * 100.0, "amount": q_main["amount"],
                       "turnover": (q_main["turnover"] or 0.0) / 100.0,
                       "ret": (q_main["pct"] or 0.0) / 100.0}
                for col in stk1y.columns:
                    if col not in row: row[col] = np.nan
                stk1y.loc[q_dt] = {col: row[col] for col in stk1y.columns}
                stk1y = stk1y.sort_index()
                R["meta"]["live_intraday"] = True
                R["meta"]["live_time"] = f"{q_main['date']} {q_main['time']}"
                ctx.log.append(f"OK    东财实时融合 {code} {q_main['date']} {q_main['time']}")
    stk = stk1y[stk1y.index >= pd.Timestamp(start)]
    dates = stk.index
    R["meta"]["last_date"] = str(dates[-1].date())

    # ============ 1 概念 ============
    P("核验概念：主营构成 / 互动易", 8)
    s1 = {"verdicts": []}
    zy = ctx.call("东财 主营构成", ak.stock_zygc_em, cache_key=f"zygc|{code}|{end[:6]}", symbol=sina_sym(code).upper())
    if zy is not None and len(zy):
        rp = zy["报告日期"].max()
        z = zy[zy["报告日期"] == rp].copy()
        z["收入占比%"] = (z["收入比例"] * 100).round(1); z["毛利率%"] = (z["毛利率"] * 100).round(1)
        s1["zygc_date"] = str(rp)[:10]
        s1["zygc"] = rows(z[z["分类类型"] != "按地区分类"][["分类类型", "主营构成", "收入占比%", "毛利率%"]])
    kw = ctx.call("东财 个股热门概念", ak.stock_hot_keyword_em, symbol=sina_sym(code).upper())
    if kw is not None:
        k = kw[["概念名称", "热度"]].copy()
        k["类型"] = k["概念名称"].map(lambda n: "走势/交易属性(剔除)" if is_tech(n) else "产业概念")
        k["你选中"] = k["概念名称"].map(lambda n: "✓" if n in themes or map_ths(ctx, n) in themes else "")
        s1["hot"] = rows(k)
        hit = [t for t in themes if t in set(k["概念名称"]) or any(map_ths(ctx, n) == t for n in k["概念名称"])]
        s1["verdicts"].append(V("green" if hit else "red", "市场认知：所选概念是否被市场关联",
                                f"东财热门关联中命中 {hit or '无'}"))
    irm = ctx.call("巨潮 互动易", ak.stock_irm_cninfo, cache_key=f"irm|{code}|{end}", symbol=code)
    name = resolved_name or (q_main.get("name") if q_main else None) or code
    if irm is not None and len(irm):
        name = str(irm["公司简称"].iloc[0])
        keys = set()
        for t in themes: keys |= {re.sub(r"概念|股|\(.*\)", "", t)}
        if any("华为" in t or "鸿蒙" in t or "昇腾" in t for t in themes): keys |= {"华为", "鸿蒙", "昇腾", "鲲鹏"}
        pat = "|".join(re.escape(x) for x in keys if x) + "|订单|业务|收入"
        ir = irm[irm["问题"].str.contains(pat, na=False)].copy()
        ir["回答内容"] = ir["回答内容"].fillna("（未回答）")
        s1["irm"] = rows(ir[["提问时间", "问题", "回答内容"]])
    if name == code:
        q_fallback = q_main or em_quote(code)
        if q_fallback and q_fallback.get("name"):
            name = q_fallback["name"]
    R["meta"]["name"] = name
    s1["verdicts"].append(V("gray", "需你人工确认：相关业务营收占比 & 公司表态",
                            "看主营构成里与产业逻辑对应的产品占比；看互动易/公告中公司是否承认或否认"))
    R["s1"] = s1

    # ============ 2 产业逻辑 ============
    P("事件时间线", 14)
    s2 = {"verdicts": []}
    news = ctx.call("东财 个股新闻", ak.stock_news_em, symbol=code)
    if news is not None and len(news):
        n = news[["发布时间", "新闻标题", "文章来源", "新闻链接"]].sort_values("发布时间")
        s2["news"] = rows(n)
    # 本轮启动日：最近一次 (前期弱势后) 涨幅≥5% 且量能放大
    st = stk.copy()
    st["amt_ma5"] = st["amount"].rolling(5).mean().shift(1)
    ign = st[(st["ret"] >= 0.05) & (st["amount"] > 1.5 * st["amt_ma5"])]
    first = None
    if len(ign):
        # 取最近一段连续上涨的起点
        idx = list(st.index)
        first = ign.index[-1]
        i = idx.index(first)
        while i > 0 and idx[i - 1] in ign.index: i -= 1
        # 向前回溯：若前面5日内还有启动日，取更早的
        for d in reversed(ign.index[:-1]):
            if (first - d).days <= 7: first = d
            else: break
        s2["ignition"] = str(first.date())
        if news is not None and len(news):
            nt = pd.to_datetime(news["发布时间"])
            before = (nt < first + pd.Timedelta(hours=9, minutes=30)).sum()
            s2["verdicts"].append(V("yellow" if before == 0 else "green", "事件时间 vs 启动时间",
                f"个股本轮启动日 {first.date()}；接口返回的新闻中有 {before} 条早于启动日开盘。"
                "（接口只给最近若干条新闻，若全部在启动之后，需自行查启动前是否有产业事件）"))
    s2["verdicts"].append(V("gray", "需你人工确认：这次的'产业变化'是什么",
                            "写在右侧笔记里：哪条政策/订单/技术/供需变化，发生在哪天"))
    R["s2"] = s2

    # ============ 3 板块与分歧 ============
    P("板块指数（同花顺）", 20)
    s3 = {"verdicts": []}
    sh = ctx.call("新浪 上证指数", ak.stock_zh_index_daily, cache_key=f"idx|sh|{end}", symbol="sh000001")
    sz = ctx.call("新浪 深证成指", ak.stock_zh_index_daily, cache_key=f"idx|sz|{end}", symbol="sz399001")
    mkt = None
    if sh is not None and sz is not None:
        a_ = sh.assign(date=pd.to_datetime(sh["date"])).set_index("date")["volume"]
        b_ = sz.assign(date=pd.to_datetime(sz["date"])).set_index("date")["volume"]
        mkt = (a_ + b_).rename("mkt")
    boards, btab = {}, []
    for t in themes:
        b = ctx.call(f"同花顺 概念指数 {t}", ak.stock_board_concept_index_ths, cache_key=f"thsidx|{t}|{start}|{end}",
                     symbol=t, start_date=start, end_date=end)
        if b is None or len(b) == 0: continue
        b = b.rename(columns={"日期": "date", "开盘价": "open", "最高价": "high", "最低价": "low", "收盘价": "close",
                              "成交量": "vol", "成交额": "amt"})
        b["date"] = pd.to_datetime(b["date"]); b = b.set_index("date").sort_index()
        b = b[b.index <= pd.Timestamp(end)]
        b["ret"] = b["close"].pct_change()
        b["share"] = b["vol"] / mkt.reindex(b.index) * 100 if mkt is not None else np.nan
        boards[t] = b
        iv = {}
        if end >= dates[-1].strftime("%Y%m%d"):
            iv = ths_board_live(t) or {}
            if iv:
                ctx.log.append(f"OK    同花顺 板块实时 {t}")
            else:
                info = ctx.call(f"同花顺 板块简介 {t}", ak.stock_board_concept_info_ths, symbol=t)
                iv = dict(zip(info["项目"], info["值"])) if info is not None else {}
        sh_ = b["share"].dropna()
        btab.append({"概念": t, "最新涨幅%": f2(b["ret"].iloc[-1] * 100), "20日涨幅%": f2((b["close"].iloc[-1] / b["close"].iloc[-21] - 1) * 100, 1) if len(b) > 21 else None,
                     "当日排名": iv.get("涨幅排名"), "涨跌家数": iv.get("涨跌家数"), "成交额(亿)": iv.get("成交额(亿)"),
                     "成交占两市%": f2(sh_.iloc[-1]) if len(sh_) else None,
                     "5日前占比%": f2(sh_.iloc[-6]) if len(sh_) > 6 else None,
                     "与个股20日相关": f2(stk["ret"].tail(20).corr(b["ret"].reindex(stk.index).tail(20)))})
    s3["boards"] = btab
    if not boards: raise RuntimeError("所选概念在同花顺均取不到指数，请换用同花顺概念名称")
    main_t = max(btab, key=lambda r: r["与个股20日相关"] or -1)["概念"]
    s3["main"] = main_t
    B = boards[main_t]

    # ============ 4 同伴篮子（用于分歧判定和共振） ============
    P("构建同伴篮子", 28)
    s4 = {"verdicts": []}
    tds = [d.strftime("%Y%m%d") for d in dates[-10:]]
    if peers:
        plist = [p[:6] for p in peers if re.match(r"^\d{6}", p) and p[:6] != code]
        s4["source"] = f"你提供的 {len(plist)} 只成分股"
        s4["proxy"] = False
    else:
        ths_p = ths_concept_top_peers(ctx, main_t)
        sina_name, sina_p = sina_concept_peers(ctx, [main_t] + [t for t in themes if t != main_t], limit=35)
        merged, seen_p = [], {code}
        for it in ths_p + sina_p:
            c = it["代码"]
            if c not in seen_p:
                seen_p.add(c); merged.append(it)
            if len(merged) >= 45: break
        if len(merged) >= 15:
            plist = [it["代码"] for it in merged]
            s4["peer_table"] = merged
            s4["source"] = (f"真实概念成分股：同花顺「{main_t}」前{len(ths_p)} + "
                            f"新浪「{sina_name or '-'}」成交额前{len(sina_p)}（去重共 {len(plist)} 只）")
            s4["proxy"] = False
        else:
            pool = []
            for d in tds:
                for fn, nm in ((ak.stock_zt_pool_em, "涨停池"), (ak.stock_zt_pool_zbgc_em, "炸板池")):
                    z = ctx.call(f"东财 {nm} {d}", fn, cache_key=f"{nm}|{d}", date=d)
                    if z is not None and len(z):
                        pool.append(z[["代码", "名称", "所属行业"]].assign(日=d))
            pool = pd.concat(pool) if pool else pd.DataFrame(columns=["代码", "名称", "所属行业", "日"])
            mine = pool[pool["代码"] == code]
            own = set(mine["所属行业"]) if len(mine) else set()
            inds = {"IT服务Ⅱ", "软件开发", "计算机设备", "通信设备"} if not own else own | (
                {"IT服务Ⅱ", "软件开发", "计算机设备", "通信设备"} if own & {"IT服务Ⅱ", "软件开发", "计算机设备", "通信设备"} else set())
            cand = pool[pool["所属行业"].isin(inds) & (pool["代码"] != code)]
            cnt = cand.groupby(["代码", "名称", "所属行业"]).size().sort_values(ascending=False).reset_index(name="近10日涨停/炸板次数")
            rel = ctx.call("东财 相关股票", ak.stock_hot_rank_relate_em, symbol=sina_sym(code).upper())
            relc = [s[2:] for s in rel["相关股票代码"]] if rel is not None else []
            plist = list(dict.fromkeys([it["代码"] for it in merged] + list(cnt["代码"].head(40)) + relc))[:45]
            s4["peer_table"] = rows(cnt, 30)
            s4["source"] = (f"补充代理篮子（真实成分仅 {len(merged)} 只）：行业 {sorted(inds)} 涨停/炸板池 + 相关股票，共 {len(plist)} 只。"
                            f"建议从券商导出「{main_t}」成分股粘贴到左侧。")
            s4["proxy"] = True
    rets, amts = {}, {}
    R["meta"]["peers"] = plist
    def _fetch_a_peer(c):
        return c, daily(ctx, c, start, end)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (c, d) in enumerate(ex.map(_fetch_a_peer, plist)):
            P(f"同伴日线 {i+1}/{len(plist)}", 30 + int(40 * i / max(len(plist), 1)))
            if d is not None and len(d) > 5:
                rets[c] = d["ret"]; amts[c] = d["amount"]
    Rt = pd.DataFrame(rets).reindex(dates); At = pd.DataFrame(amts).reindex(dates)
    if R["meta"].get("live_intraday") and q_main and plist:
        P("东财实时行情融合同伴", 70)
        q_dt = pd.Timestamp(q_main["date"])
        q_peers = em_quotes_batch(plist)
        fused = 0
        for c, qp in q_peers.items():
            if qp.get("date") == q_main["date"] and qp.get("price") and qp["price"] > 0:
                if c not in Rt.columns:
                    Rt[c] = np.nan; At[c] = np.nan
                Rt.loc[q_dt, c] = (qp["pct"] or 0.0) / 100.0
                At.loc[q_dt, c] = qp["amount"]
                fused += 1
        ctx.log.append(f"OK    东财实时融合 同伴 {fused}/{len(plist)}")
        s4["source"] += f"（今日盘中已融合东财实时行情 {fused} 只）"
    breadth = None
    if Rt.shape[1]:
        ew = Rt.mean(axis=1)
        upr = (Rt > 0).sum(axis=1) / Rt.notna().sum(axis=1) * 100
        breadth = pd.DataFrame({
            "日期": dates.date, "个股涨幅%": (stk["ret"] * 100).round(2).values,
            "同伴等权%": (ew * 100).round(2).values, "同伴上涨占比%": upr.round(0).values,
            "涨超5%": (Rt > 0.05).sum(axis=1).values, "涨停": (Rt > 0.098).sum(axis=1).values,
            "跌超5%": (Rt < -0.05).sum(axis=1).values, "同伴成交额(亿)": (At.sum(axis=1) / 1e8).round(0).values})
        s4["breadth"] = rows(breadth.tail(20))
        x = stk["ret"]
        c20 = x.tail(20).corr(ew.tail(20))
        up = x > 0.03; dn = x < -0.03
        fu = (ew[up] > 0).mean() if up.sum() else np.nan
        fd = (ew[dn] < 0).mean() if dn.sum() else np.nan
        s4["stats"] = {"n": int(Rt.shape[1]), "corr20": f2(c20), "follow_up": f2(fu), "follow_dn": f2(fd),
                       "up_days": int(up.sum()), "dn_days": int(dn.sum())}
        s4["verdicts"].append(V("green" if c20 > 0.5 else "yellow" if c20 > 0.3 else "red",
                                "个股与同伴的联动强度", f"20日收益相关系数 {c20:.2f}（>0.5 明显联动）"))
        if dn.sum():
            s4["verdicts"].append(V("green" if fd >= 0.6 else "red", "跟涨也跟跌（排除假联动）",
                                    f"个股大涨日同伴同涨 {fu:.0%}，大跌日同伴同跌 {fd:.0%}"))
        gap = x.iloc[-1] - ew.iloc[-1]
        if abs(gap) > 0.04:
            s4["verdicts"].append(V("yellow", "最新日个股与同伴明显背离",
                                    f"个股 {x.iloc[-1]:+.1%} vs 同伴 {ew.iloc[-1]:+.1%}：区分'龙头抗跌/资金向龙头集中'还是'抱团最后一棒'"))
    R["s4"] = s4

    # ---------- 分歧识别 & 分歧后评估 ----------
    P("识别分歧并评估分歧后表现", 72)
    b = B.copy()
    b["vol_ma5"] = b["vol"].rolling(5).mean().shift(1)
    b["run10"] = b["close"].shift(1) / b["close"].shift(11) - 1
    b["upper"] = (b["high"] - b["close"]) / b["close"].shift(1)
    upr_s = ((Rt > 0).sum(axis=1) / Rt.notna().sum(axis=1) * 100).reindex(b.index) if Rt.shape[1] else pd.Series(np.nan, index=b.index)
    cond_drop = (b["ret"] <= -0.02) & (b["vol"] > 1.2 * b["vol_ma5"])
    cond_shadow = (b["upper"] >= 0.03) & (b["vol"] > 1.2 * b["vol_ma5"])
    cond_breadth = (upr_s < 45) & (upr_s.shift(1) >= 80)
    divmask = (cond_drop | cond_shadow | cond_breadth) & (b["run10"] > 0.05)
    divs = []
    idx = list(b.index)
    for d in b.index[divmask]:
        if d < dates[0]: continue
        i = idx.index(d)
        typ = "放量下跌" if cond_drop[d] else "放量长上影" if cond_shadow[d] else "同伴普跌"
        prev_close = b["close"].iloc[i - 1]
        post = b.iloc[i + 1:i + 4]
        ev = {"日期": str(d.date()), "类型": typ, "板块涨幅%": f2(b.loc[d, "ret"] * 100),
              "同伴上涨占比%": f2(upr_s.get(d), 0), "成交占两市%": f2(b.loc[d, "share"]),
              "个股涨幅%": f2(stk["ret"].get(d, np.nan) * 100), "收复线": f2(prev_close)}
        if len(post) == 0:
            ev.update({"分歧后天数": 0, "结果": "待观察"})
        else:
            d1 = post.index[0]
            rec = bool((post["close"] >= prev_close).any())
            up1 = upr_s.get(d1)
            sh_keep = bool(post["share"].mean() >= 0.8 * b.loc[d, "share"]) if pd.notna(b.loc[d, "share"]) else None
            ok = rec and (up1 is not None and up1 >= 60)
            ev.update({"分歧后天数": int(len(post)), "次日板块%": f2(post["ret"].iloc[0] * 100),
                       "次日同伴上涨占比%": f2(up1, 0), "3日内收复": "是" if rec else "否",
                       "成交维持": "是" if sh_keep else "否" if sh_keep is not None else None,
                       "结果": "分歧转一致✅" if ok and sh_keep is not False else ("弱修复" if rec else "未修复❌")})
        divs.append(ev)
    s3["divergences"] = divs
    # 图表序列
    ser = pd.DataFrame({"stock": stk["close"], "board": b["close"].reindex(dates),
                        "share": b["share"].reindex(dates), "turnover": stk["turnover"] * 100,
                        "peer_up": upr_s.reindex(dates)}).tail(40)
    s3["series"] = {"dates": [str(d.date()) for d in ser.index],
                    "stock": [f2(v) for v in ser["stock"] / ser["stock"].iloc[0] * 100],
                    "board": [f2(v) for v in ser["board"] / ser["board"].iloc[0] * 100],
                    "share": [f2(v) for v in ser["share"]], "turnover": [f2(v, 1) for v in ser["turnover"]],
                    "peer_up": [f2(v, 0) for v in ser["peer_up"]],
                    "div_dates": [e["日期"] for e in divs]}
    if divs:
        last = divs[-1]
        s3["verdicts"].append(V("yellow" if last["结果"] == "待观察" else "green" if "✅" in last["结果"] else "red",
                                f"最近一次分歧 {last['日期']}（{last['类型']}）", f"结果：{last['结果']}"))
        hist_ok = [e for e in divs[:-1] if "✅" in str(e.get("结果"))]
        if len(divs) > 1:
            s3["verdicts"].append(V("green" if hist_ok else "red", "本轮此前的分歧是否被修复",
                                    f"此前 {len(divs)-1} 次分歧，{len(hist_ok)} 次转一致"))
    else:
        s3["verdicts"].append(V("gray", "近期无符合规则的分歧", "可能尚未启动或仍在一致上涨中"))
    r = next(x for x in btab if x["概念"] == main_t)
    if r.get("涨跌家数"):
        try:
            u, dn_ = map(int, str(r["涨跌家数"]).split("/"))
            s3["verdicts"].append(V("green" if u / (u + dn_) >= 0.6 else "red", "最新日板块共振（同花顺涨跌家数）",
                                    f"{u}/{dn_}，上涨占比 {u/(u+dn_):.0%}（≥60% 算共振）"))
        except Exception: pass
    R["s3"] = s3

    # ============ 5 资金 ============
    P("资金：龙虎榜 / 融资 / 量能", 78)
    s5 = {"verdicts": []}
    if r.get("成交占两市%") and r.get("5日前占比%"):
        up_ = r["成交占两市%"] > r["5日前占比%"]
        s5["verdicts"].append(V("green" if up_ else "red", f"板块资金热度（{main_t} 成交量占两市）",
                                f"5日前 {r['5日前占比%']}% → 最新 {r['成交占两市%']}%"))
    lhbd = ctx.call("东财 龙虎榜上榜日", ak.stock_lhb_stock_detail_date_em, symbol=code)
    seats = {}
    lrows = []
    if lhbd is not None and len(lhbd):
        lhbd["交易日"] = pd.to_datetime(lhbd["交易日"])
        rec = lhbd[(lhbd["交易日"] >= dates[-15]) & (lhbd["交易日"] <= dates[-1])].drop_duplicates("交易日").sort_values("交易日")
        for d in rec["交易日"]:
            ds = d.strftime("%Y%m%d")
            buy = ctx.call(f"龙虎榜买入 {ds}", ak.stock_lhb_stock_detail_em, cache_key=f"lhb|{code}|{ds}|b", symbol=code, date=ds, flag="买入")
            sell = ctx.call(f"龙虎榜卖出 {ds}", ak.stock_lhb_stock_detail_em, cache_key=f"lhb|{code}|{ds}|s", symbol=code, date=ds, flag="卖出")
            if buy is None: continue
            buy = buy.drop_duplicates("交易营业部名称").head(5)
            sell = sell.drop_duplicates("交易营业部名称").head(5) if sell is not None else buy.iloc[0:0]
            seats[d] = (buy, sell)
            kind = lambda s: "机构" if "机构专用" in s else "外资通道" if "股通" in s else "游资"
            lrows.append({"日期": str(d.date()), "买五净额(亿)": f2(buy["净额"].sum() / 1e8),
                          "买方构成": "、".join(f"{k}{v}" for k, v in buy["交易营业部名称"].map(kind).value_counts().items()),
                          "买方席位": " | ".join(buy["交易营业部名称"].str.replace("股份有限公司|有限责任公司|有限公司|证券营业部", "", regex=True)),
                          "卖五净额(亿)": f2(sell["净额"].sum() / 1e8)})
    s5["lhb"] = lrows
    relay = []
    ds_ = sorted(seats)
    skip = {"机构专用", "深股通专用", "沪股通专用"}
    for i in range(1, len(ds_)):
        b0 = set(seats[ds_[i-1]][0]["交易营业部名称"]) - skip
        b1 = set(seats[ds_[i]][0]["交易营业部名称"]) - skip
        s1_ = set(seats[ds_[i]][1]["交易营业部名称"])
        relay.append({"前一上榜日": str(ds_[i-1].date()), "后一上榜日": str(ds_[i].date()),
                      "买方新面孔": len(b1 - b0), "买方重复": len(b1 & b0), "前日买方今日卖出": len(b0 & s1_)})
    s5["relay"] = relay
    if lrows:
        kinds = set()
        for x in lrows:
            for k in ("机构", "外资通道", "游资"):
                if k in x["买方构成"]: kinds.add(k)
        s5["verdicts"].append(V("green" if len(kinds) >= 2 else "yellow", "资金是否多路",
                                f"近15日龙虎榜买方出现：{'、'.join(sorted(kinds))}"))
    if relay:
        new = sum(x["买方新面孔"] for x in relay); rep = sum(x["买方重复"] for x in relay); run = sum(x["前日买方今日卖出"] for x in relay)
        s5["verdicts"].append(V("green" if new > rep and run <= len(relay) else "yellow" if new >= rep else "red",
                                "接力 vs 一日游", f"新面孔 {new} / 重复 {rep} / 前日买方次日卖出 {run}"))
    P("融资余额", 88)
    mrows = []
    if not code.startswith(("92", "8", "4")):
        for d in dates[-10:]:
            ds = d.strftime("%Y%m%d")
            fn = ak.stock_margin_detail_sse if code.startswith("6") else ak.stock_margin_detail_szse
            m = ctx.call(f"两融 {ds}", fn, cache_key=f"margin|{'sh' if code.startswith('6') else 'sz'}|{ds}", date=ds)
            if m is None or len(m) == 0: continue
            col = [c for c in m.columns if "代码" in c][0]
            rr = m[m[col].astype(str).str.zfill(6) == code]
            if len(rr):
                mrows.append({"日期": str(d.date()), "融资余额(亿)": f2(float(rr["融资余额"].iloc[0]) / 1e8),
                              "融资买入额(亿)": f2(float(rr["融资买入额"].iloc[0]) / 1e8)})
    if mrows:
        md = pd.DataFrame(mrows); md["变化(亿)"] = md["融资余额(亿)"].diff().round(2)
        s5["margin"] = rows(md)
        ch5 = md["融资余额(亿)"].iloc[-1] - md["融资余额(亿)"].iloc[max(0, len(md) - 6)]
        s5["verdicts"].append(V("green" if ch5 > 0 else "red", "杠杆资金（融资余额5日变化）",
                                f"{ch5:+.2f} 亿，最新 {md['融资余额(亿)'].iloc[-1]} 亿（T+1披露）"))
    tv = stk1y["turnover"].dropna()
    pct = float((tv < tv.iloc[-1]).mean())
    amr = float(stk1y["amount"].iloc[-1] / stk1y["amount"].iloc[-21:-1].mean())
    s5["turnover"] = {"latest": f2(tv.iloc[-1] * 100, 1), "pct1y": f2(pct), "amt": f2(stk1y["amount"].iloc[-1] / 1e8, 1), "amt_ratio": f2(amr, 1)}
    s5["verdicts"].append(V("yellow" if pct > 0.95 else "green" if pct > 0.6 else "gray", "个股量能位置",
                            f"换手 {tv.iloc[-1]*100:.1f}%（近一年 {pct:.0%} 分位），成交额为20日均值 {amr:.1f} 倍"
                            + ("——极端放量，分歧/换手充分，次日承接是关键" if pct > 0.95 else "")))
    R["s5"] = s5

    # ============ 结论 & 观察清单 ============
    P("生成结论", 95)
    allv = [v for k in ("s1", "s2", "s3", "s4", "s5") for v in R[k]["verdicts"]]
    g = sum(v["status"] == "green" for v in allv); rd = sum(v["status"] == "red" for v in allv)
    lastdiv = divs[-1] if divs else None
    if lastdiv and lastdiv["结果"] == "待观察":
        stage = "分歧中（待验证）"
    elif lastdiv and "✅" in lastdiv["结果"] and lastdiv["分歧后天数"] >= 1:
        stage = "分歧转一致"
    elif lastdiv and "❌" in lastdiv["结果"]:
        stage = "分歧后未修复（退潮风险）"
    elif (B["close"].iloc[-1] / B["close"].iloc[-11] - 1) > 0.05:
        stage = "一致上涨"
    else:
        stage = "无明显主线"
    watch = []
    if lastdiv:
        watch.append({"项": f"{main_t} 指数收复分歧日前收", "阈值": f"≥ {lastdiv['收复线']}", "当前": f2(B['close'].iloc[-1])})
        watch.append({"项": "同伴上涨占比", "阈值": "≥ 60%", "当前": f"{f2(upr_s.iloc[-1],0)}%"})
        if lastdiv.get("成交占两市%"):
            watch.append({"项": "板块成交占两市", "阈值": f"≥ {f2(lastdiv['成交占两市%']*0.8)}%（分歧日的80%）", "当前": f"{f2(B['share'].iloc[-1])}%"})
    watch.append({"项": "个股不破最新日低点", "阈值": f"≥ {f2(stk1y['low'].iloc[-1]) if 'low' in stk1y else '-'}", "当前": f2(stk1y['close'].iloc[-1])})
    watch.append({"项": "龙虎榜买方出现新面孔 / 机构", "阈值": "新面孔 > 重复", "当前": "盘后看"})
    watch.append({"项": "融资余额继续增加", "阈值": "> 0", "当前": f"{s5['margin'][-1]['变化(亿)'] if mrows else '-'} 亿"})
    R["conclusion"] = {"stage": stage, "green": g, "red": rd, "total": len(allv), "main": main_t,
                       "watch": watch, "verdicts": allv}
    P("生成买点决策信号", 97)
    pos = _compute_role_and_pos(stk, stk1y, dates, Rt, At, s2.get("ignition"))
    run_divs = [d for d in divs if not s2.get("ignition") or d["日期"] >= str((pd.Timestamp(s2["ignition"]) - pd.Timedelta(days=3)).date())]
    div_dt = pd.Timestamp(lastdiv["日期"]) if lastdiv else None
    div_age = int((dates > div_dt).sum()) if div_dt is not None else None
    div_low = f2(float(stk.loc[div_dt, "low"])) if (div_dt is not None and div_dt in stk.index and "low" in stk.columns) else None
    ew_s = Rt.mean(axis=1) if Rt.shape[1] else pd.Series(dtype=float)
    lhb_bad = bool(relay and sum(x["买方新面孔"] for x in relay) <= sum(x["买方重复"] for x in relay) and sum(x["前日买方今日卖出"] for x in relay) >= len(relay))
    sig_ctx = {
        **pos,
        "market": "A",
        "last_date": R["meta"]["last_date"],
        "last_stk_ret": f2(float(stk["ret"].iloc[-1]) * 100, 2) if pd.notna(stk["ret"].iloc[-1]) else None,
        "turnover_pct1y": s5["turnover"]["pct1y"],
        "corr20": (s4.get("stats") or {}).get("corr20"),
        "peer_up_ratio": f2(float(upr_s.iloc[-1]), 1) if Rt.shape[1] and pd.notna(upr_s.iloc[-1]) else None,
        "peer_lt5": int((Rt.iloc[-1] < -0.05).sum()) if Rt.shape[1] else 0,
        "peer_zt": int((Rt.iloc[-1] > 0.05).sum()) if Rt.shape[1] else 0,
        "gap": f2((float(stk["ret"].iloc[-1]) - float(ew_s.iloc[-1])) * 100, 2) if len(ew_s) and pd.notna(ew_s.iloc[-1]) else None,
        "div_count": len(run_divs),
        "last_div_date": lastdiv["日期"] if lastdiv else None,
        "last_div_age": div_age,
        "div_low": div_low,
        "div_recover_px": lastdiv["收复线"] if lastdiv else None,
        "board_last_px": f2(float(B["close"].iloc[-1]), 2),
        "lhb_one_day_dom": lhb_bad,
        "sentiment": market_sentiment_a(R["meta"]["last_date"].replace("-", "")),
        "intraday": intraday_a_metrics(code, pos["pre_close"], pos["prev_day_amt"], R["meta"]["last_date"]),
    }
    R["signal_ctx"] = sig_ctx
    R["decision"] = compute_buy_signals(sig_ctx)
    R["replay_frames"] = _build_replay_frames("A", stk, stk1y, dates, B, Rt, At, divs, s2.get("ignition"), lhb_bad)
    R["replay"] = evaluate_replay(R["replay_frames"])
    R["log"] = ctx.log
    P("完成", 100)
    return R


# ---------------------------------------------------------------- 港股主分析
def analyze_hk(code, themes, peers=None, end=None, progress=None, refresh=False, resolved_name=None):
    ctx = Ctx(progress, refresh)
    P = ctx.progress
    end = end or dt.date.today().strftime("%Y%m%d")
    start = (pd.Timestamp(end) - pd.Timedelta(days=100)).strftime("%Y%m%d")
    start_1y = (pd.Timestamp(end) - pd.Timedelta(days=380)).strftime("%Y%m%d")
    R = {"meta": {"code": code, "market": "HK", "currency": "HKD", "themes": themes, "end": end,
                  "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}}

    P("港股日线", 5)
    stk1y = daily_hk(ctx, code, start_1y, end)
    if stk1y is None: raise RuntimeError(f"港股 {code} 日线获取失败")
    q_main = None
    if end >= dt.date.today().strftime("%Y%m%d"):
        q_main = hk_quote(code)
        if q_main and q_main.get("date") and q_main.get("price") and q_main["price"] > 0 and q_main.get("vol") and q_main["vol"] > 0:
            q_dt = pd.Timestamp(q_main["date"])
            if q_dt > stk1y.index[-1]:
                row = {"open": q_main["open"] or q_main["price"], "high": q_main["high"] or q_main["price"],
                       "low": q_main["low"] or q_main["price"], "close": q_main["price"],
                       "volume": float(q_main["vol"]), "amount": float(q_main["amount"]),
                       "ret": (q_main["pct"] or 0.0) / 100.0}
                for col in stk1y.columns:
                    if col not in row: row[col] = np.nan
                stk1y.loc[q_dt] = {col: row[col] for col in stk1y.columns}
                stk1y = stk1y.sort_index()
                R["meta"]["live_intraday"] = True
                R["meta"]["live_time"] = f"{q_main['date']} {q_main['time']}"
                ctx.log.append(f"OK    新浪港股实时融合 {code} {q_main['date']} {q_main['time']}")

    stk = stk1y[stk1y.index >= pd.Timestamp(start)]
    dates = stk.index
    R["meta"]["last_date"] = str(dates[-1].date())

    # ============ 1 概念与业务 ============
    P("核验港股业务 / 港股通资格", 12)
    s1 = {"verdicts": []}
    core = hk_core_info(ctx, code) or {}
    prof = hk_company_profile(ctx, code) or {}
    gszl = core.get("gszl") or prof.get("gszl") or {}
    zqzl = prof.get("zqzl") or core.get("zqzl") or {}
    ind, peer_meta = hk_industry_peers(ctx, code, limit=25)
    name = resolved_name or zqzl.get("zqjc") or (q_main and q_main.get("name")) or code
    R["meta"]["name"] = str(name)
    s1["zygc_date"] = (core.get("ywhg") or {}).get("date") or str(dates[-1].date())
    s1["zygc"] = [
        {"项目": "所属行业", "内容": gszl.get("sshy") or ind or "-"},
        {"项目": "上市板块", "内容": zqzl.get("bk") or zqzl.get("ssbk") or "主板"},
        {"项目": "沪港通标的", "内容": zqzl.get("sfhgtbd") or "-"},
        {"项目": "深港通标的", "内容": zqzl.get("sfsgtbd") or "-"},
        {"项目": "每手股数", "内容": zqzl.get("zxjydw") or zqzl.get("jydw") or "-"},
        {"项目": "公司介绍", "内容": re.sub(r"\s+", " ", str(gszl.get("gsjs") or "")).strip()[:240]},
    ]
    s1["hot"] = [{"概念/基准": t, "关联类型": "港股同业/指数基准"} for t in themes]
    irm_rows = []
    for key, label in (("ywhg", "最新业务回顾"), ("ywzw", "业务展望")):
        blk = core.get(key) or {}
        if blk.get("des"):
            irm_rows.append({"提问时间": str(blk.get("date") or "-"), "问题": label,
                             "回答内容": re.sub(r"\s+", " ", str(blk["des"])).strip()[:400]})
    s1["irm"] = irm_rows
    ggt_ok = (zqzl.get("sfhgtbd") == "是") or (zqzl.get("sfsgtbd") == "是")
    s1["verdicts"].append(V("green" if ind else "gray", "港股行业定位", f"东财行业：{gszl.get('sshy') or ind or '-'}"))
    s1["verdicts"].append(V("green" if ggt_ok else "yellow", "港股通资格（南向资金通道）",
                            f"沪港通：{zqzl.get('sfhgtbd', '-')} / 深港通：{zqzl.get('sfsgtbd', '-')}"))
    s1["verdicts"].append(V("gray", "需你人工确认：核心业务占比与业绩兑现",
                            "查看下方业务回顾/展望，确认本次产业变化是否落在核心收入来源上"))
    R["s1"] = s1

    # ============ 2 产业逻辑 / 事件时间线 ============
    P("事件时间线", 20)
    s2 = {"verdicts": []}
    news_items = []
    news_df = ctx.call(f"东财港股新闻 {code}", ak.stock_news_em, symbol=code)
    if news_df is not None and len(news_df):
        for _, row in news_df.iterrows():
            news_items.append({"发布时间": str(row.get("发布时间") or ""), "新闻标题": str(row.get("新闻标题") or ""),
                               "文章来源": str(row.get("文章来源") or "东财"), "新闻链接": row.get("新闻链接")})
    for blk_key, src_lbl in (("gsxw", "公司新闻"), ("gsgg", "公司公告")):
        items = (((core.get(blk_key) or {}).get("data") or {}).get("items")) or []
        for it in items:
            ts = it.get("showDateTime") or it.get("publishDate")
            tstr = dt.datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d %H:%M:%S") if ts else ""
            title = str(it.get("title") or "").strip()
            if not title or not tstr: continue
            link = f"http://finance.eastmoney.com/a/{it['code']}.html" if it.get("code") else None
            news_items.append({"发布时间": tstr, "新闻标题": title, "文章来源": src_lbl, "新闻链接": link})
    if news_items:
        ndf = pd.DataFrame(news_items).drop_duplicates("新闻标题").sort_values("发布时间")
        s2["news"] = rows(ndf.tail(25))
    st = stk.copy()
    st["amt_ma5"] = st["amount"].rolling(5).mean().shift(1)
    ign = st[(st["ret"] >= 0.05) & (st["amount"] > 1.5 * st["amt_ma5"])]
    if len(ign):
        first = ign.index[-1]
        for d in reversed(ign.index[:-1]):
            if (first - d).days <= 7: first = d
            else: break
        s2["ignition"] = str(first.date())
        if news_items:
            nt = pd.to_datetime([x["发布时间"] for x in news_items], errors="coerce")
            before = int((nt < first + pd.Timedelta(hours=9, minutes=30)).sum())
            s2["verdicts"].append(V("yellow" if before == 0 else "green", "事件时间 vs 启动时间",
                                    f"个股本轮启动日 {first.date()}；新闻/公告中有 {before} 条早于启动日开盘。"))
    s2["verdicts"].append(V("gray", "需你人工确认：这次的'产业变化'是什么",
                            "写在右侧笔记里：产品发布/政策/订单变化发生在哪天"))
    R["s2"] = s2

    # ============ 4 先拉同伴日线（用于构建同业指数 & 共振） ============
    P("获取港股同伴日线", 28)
    s4 = {"verdicts": []}
    if peers:
        plist = [p[:5] for p in peers if re.match(r"^\d{5}", p) and p[:5] != code]
        s4["source"] = f"你提供的 {len(plist)} 只港股成分股"
        s4["proxy"] = False
    else:
        plist = [x["代码"] for x in peer_meta]
        s4["peer_table"] = peer_meta
        s4["source"] = f"东财港股同行业（{ind}）市值前 {len(plist)} 只同伴；也可在左侧粘贴自定义成分股。"
        s4["proxy"] = False
    R["meta"]["peers"] = plist

    rets, amts = {}, {}
    def _fetch_peer(c):
        return c, daily_hk(ctx, c, start, end)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (c, d) in enumerate(ex.map(_fetch_peer, plist)):
            P(f"港股同伴 {i+1}/{len(plist)}", 30 + int(38 * i / max(len(plist), 1)))
            if d is not None and len(d) > 5:
                rets[c] = d["ret"]; amts[c] = d["amount"]
    Rt = pd.DataFrame(rets).reindex(dates); At = pd.DataFrame(amts).reindex(dates)

    if R["meta"].get("live_intraday") and q_main and plist:
        P("港股实时行情融合同伴", 70)
        q_dt = pd.Timestamp(q_main["date"])
        q_peers = hk_quotes_batch(plist)
        fused = 0
        for c, qp in q_peers.items():
            if qp.get("date") == q_main["date"] and qp.get("price") and qp["price"] > 0:
                if c not in Rt.columns:
                    Rt[c] = np.nan; At[c] = np.nan
                Rt.loc[q_dt, c] = (qp["pct"] or 0.0) / 100.0
                At.loc[q_dt, c] = qp["amount"]
                fused += 1
        ctx.log.append(f"OK    新浪港股实时融合 同伴 {fused}/{len(plist)}")
        s4["source"] += f"（今日盘中已融合实时行情 {fused} 只）"

    ew = Rt.mean(axis=1) if Rt.shape[1] else pd.Series(np.nan, index=dates)
    upr_s = ((Rt > 0).sum(axis=1) / Rt.notna().sum(axis=1) * 100) if Rt.shape[1] else pd.Series(np.nan, index=dates)
    if Rt.shape[1]:
        breadth = pd.DataFrame({
            "日期": dates.date, "个股涨幅%": (stk["ret"] * 100).round(2).values,
            "同伴等权%": (ew * 100).round(2).values, "同伴上涨占比%": upr_s.round(0).values,
            "涨超5%": (Rt > 0.05).sum(axis=1).values, "涨超10%": (Rt >= 0.10).sum(axis=1).values,
            "跌超5%": (Rt < -0.05).sum(axis=1).values, "同伴成交额(亿港元)": (At.sum(axis=1) / 1e8).round(1).values})
        s4["breadth"] = rows(breadth.tail(20))
        x = stk["ret"]
        c20 = x.tail(20).corr(ew.tail(20))
        up = x > 0.03; dn = x < -0.03
        fu = (ew[up] > 0).mean() if up.sum() else np.nan
        fd = (ew[dn] < 0).mean() if dn.sum() else np.nan
        s4["stats"] = {"n": int(Rt.shape[1]), "corr20": f2(c20), "follow_up": f2(fu), "follow_dn": f2(fd),
                       "up_days": int(up.sum()), "dn_days": int(dn.sum())}
        s4["verdicts"].append(V("green" if c20 > 0.5 else "yellow" if c20 > 0.3 else "red",
                                "个股与同业同伴联动强度", f"20日收益相关系数 {c20:.2f}（>0.5 明显联动）"))
        if dn.sum():
            s4["verdicts"].append(V("green" if fd >= 0.6 else "red", "跟涨也跟跌（排除假联动）",
                                    f"个股大涨日同伴同涨 {fu:.0%}，大跌日同伴同跌 {fd:.0%}"))
        gap = x.iloc[-1] - ew.iloc[-1]
        if abs(gap) > 0.04:
            s4["verdicts"].append(V("yellow", "最新日个股与同伴明显背离",
                                    f"个股 {x.iloc[-1]:+.1%} vs 同伴 {ew.iloc[-1]:+.1%}"))
    R["s4"] = s4

    # ============ 3 港股板块/指数与分歧 ============
    P("港股指数与分歧识别", 76)
    s3 = {"verdicts": []}
    def _idx_df(sym):
        df = ctx.call(f"新浪港股指数 {sym}", ak.stock_hk_index_daily_sina, cache_key=f"hkidx|{sym}|{dt.date.today()}", symbol=sym)
        if df is None or len(df) == 0: return None
        df = df.copy(); df["date"] = pd.to_datetime(df["date"]); df = df.set_index("date").sort_index()
        df["ret"] = df["close"].pct_change()
        df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        return df
    hsi = _idx_df("HSI")
    hstech = _idx_df("HSTECH")
    if R["meta"].get("live_intraday") and q_main:
        q_dt = pd.Timestamp(q_main["date"])
        idx_live = hk_quotes_batch(["HSI", "HSTECH"])
        for sym, df in (("HSI", hsi), ("HSTECH", hstech)):
            qi = idx_live.get(sym)
            if df is not None and qi and qi.get("date") == q_main["date"] and qi.get("price") and q_dt > df.index[-1]:
                df.loc[q_dt] = {"open": qi["open"] or qi["price"], "high": qi["high"] or qi["price"],
                                "low": qi["low"] or qi["price"], "close": qi["price"],
                                "volume": float(qi["vol"] or 0), "amount": float(qi["amount"] or 0),
                                "ret": (qi["pct"] or 0.0) / 100.0}
                df.sort_index(inplace=True)
    hsi_amt = hsi["amount"] if hsi is not None else None

    all_boards = {}
    if Rt.shape[1]:
        ind_name = f"港股同业：{ind}"
        cls = 1000.0 * (1.0 + ew.fillna(0.0)).cumprod()
        ib = pd.DataFrame({"close": cls, "high": cls, "ret": ew, "vol": At.sum(axis=1), "amt": At.sum(axis=1)}, index=dates)
        ib["share"] = (ib["amt"] / hsi_amt.reindex(ib.index) * 100) if hsi_amt is not None else np.nan
        all_boards[ind_name] = ib
    if hstech is not None and len(hstech):
        hstech["vol"] = hstech["volume"]; hstech["amt"] = hstech["amount"]
        hstech["share"] = (hstech["amt"] / hsi_amt.reindex(hstech.index) * 100) if hsi_amt is not None else np.nan
        all_boards["恒生科技"] = hstech
    if hsi is not None and len(hsi):
        hsi["vol"] = hsi["volume"]; hsi["amt"] = hsi["amount"]; hsi["share"] = 100.0
        all_boards["恒生指数"] = hsi

    boards = {t: all_boards[t] for t in themes if t in all_boards} or all_boards
    if not boards: raise RuntimeError("无法构建港股同业或指数基准")
    btab = []
    for t, b in boards.items():
        sh_ = b["share"].dropna()
        is_peer = t.startswith("港股同业")
        u_cnt = int((Rt.iloc[-1] > 0).sum()) if (is_peer and Rt.shape[1]) else None
        d_cnt = int((Rt.iloc[-1] < 0).sum()) if (is_peer and Rt.shape[1]) else None
        btab.append({
            "概念": t,
            "最新涨幅%": f2(b["ret"].iloc[-1] * 100),
            "20日涨幅%": f2((b["close"].iloc[-1] / b["close"].iloc[-21] - 1) * 100, 1) if len(b) > 21 else None,
            "涨跌家数": f"{u_cnt}/{d_cnt}" if u_cnt is not None else "-",
            "成交额(亿港元)": f2(b["amt"].iloc[-1] / 1e8, 1) if "amt" in b else None,
            "成交占恒指%": f2(sh_.iloc[-1]) if len(sh_) else None,
            "5日前占比%": f2(sh_.iloc[-6]) if len(sh_) > 6 else None,
            "与个股20日相关": f2(stk["ret"].tail(20).corr(b["ret"].reindex(stk.index).tail(20))),
        })
    s3["boards"] = btab
    main_t = max(btab, key=lambda r: r["与个股20日相关"] or -1)["概念"]
    s3["main"] = main_t
    B = boards[main_t]
    divs = _build_divergences(B, dates, stk["ret"], upr_s)
    s3["divergences"] = divs
    ser = pd.DataFrame({"stock": stk["close"], "board": B["close"].reindex(dates),
                        "share": B["share"].reindex(dates), "peer_up": upr_s.reindex(dates)}).tail(40)
    s3["series"] = {"dates": [str(d.date()) for d in ser.index],
                    "stock": [f2(v) for v in ser["stock"] / ser["stock"].iloc[0] * 100],
                    "board": [f2(v) for v in ser["board"] / ser["board"].iloc[0] * 100],
                    "share": [f2(v) for v in ser["share"]],
                    "peer_up": [f2(v, 0) for v in ser["peer_up"]],
                    "div_dates": [e["日期"] for e in divs]}
    if divs:
        last = divs[-1]
        s3["verdicts"].append(V("yellow" if last["结果"] == "待观察" else "green" if "✅" in last["结果"] else "red",
                                f"最近一次分歧 {last['日期']}（{last['类型']}）", f"结果：{last['结果']}"))
    else:
        s3["verdicts"].append(V("gray", "近期无符合规则的分歧", "可能尚未启动或仍在趋势中"))
    if Rt.shape[1]:
        u_ = int((Rt.iloc[-1] > 0).sum()); tot_ = int(Rt.iloc[-1].notna().sum())
        if tot_:
            s3["verdicts"].append(V("green" if u_ / tot_ >= 0.6 else "red", "最新日同业同伴共振",
                                    f"{u_}/{tot_ - u_}，上涨占比 {u_ / tot_:.0%}（≥60% 算共振）"))
    R["s3"] = s3

    # ============ 5 资金：南向资金 + 量能 ============
    P("南向资金与量能", 86)
    s5 = {"verdicts": []}
    r_main = next(x for x in btab if x["概念"] == main_t)
    if r_main.get("成交占恒指%") and r_main.get("5日前占比%") and not main_t == "恒生指数":
        up_ = r_main["成交占恒指%"] > r_main["5日前占比%"]
        s5["verdicts"].append(V("green" if up_ else "red", f"板块成交热度（{main_t} 占恒指成交）",
                                f"5日前 {r_main['5日前占比%']}% → 最新 {r_main['成交占恒指%']}%"))
    sb_df = ctx.call(f"东财港股通持股 {code}", ak.stock_hsgt_individual_em, cache_key=f"hkggt|{code}|{end}", symbol=code)
    sb_rows = []
    if sb_df is not None and len(sb_df):
        sb = sb_df.copy()
        sb["持股日期"] = pd.to_datetime(sb["持股日期"])
        sb = sb[sb["持股日期"] <= pd.Timestamp(end)].sort_values("持股日期")
        if len(sb):
            sb["持股变动(万股)"] = (sb["持股数量"].diff() / 1e4).round(1)
            sb["持股市值(亿)"] = (sb["持股市值"] / 1e8).round(2)
            sb["持股(万股)"] = (sb["持股数量"] / 1e4).round(1)
            sb["5日市值变化(亿)"] = (sb["持股市值变化-5日"] / 1e8).round(2)
            sb["日期"] = sb["持股日期"].dt.strftime("%Y-%m-%d")
            tail_sb = sb.tail(15)
            sb_rows = rows(tail_sb[["日期", "当日收盘价", "持股(万股)", "持股变动(万股)", "持股市值(亿)", "持股数量占A股百分比", "5日市值变化(亿)"]].rename(columns={"持股数量占A股百分比": "港股通占比%"}))
            if len(sb) >= 6:
                d5_sh = float(sb["持股数量"].iloc[-1] - sb["持股数量"].iloc[-6]) / 1e4
                d5_mv = float(sb["持股市值变化-5日"].iloc[-1]) / 1e8
                s5["verdicts"].append(V("green" if d5_sh > 0 else "red", "南向资金（近5日持股变化）",
                                        f"持股 {d5_sh:+.1f} 万股（市值变化 {d5_mv:+.2f} 亿港元，T+1披露）"))
    s5["southbound"] = sb_rows
    amt_s = stk1y["amount"].dropna()
    amt_pct = float((amt_s < amt_s.iloc[-1]).mean())
    amr = float(amt_s.iloc[-1] / amt_s.iloc[-21:-1].mean()) if len(amt_s) > 21 else 1.0
    s5["turnover"] = {"latest": None, "pct1y": f2(amt_pct), "amt": f2(amt_s.iloc[-1] / 1e8, 2), "amt_ratio": f2(amr, 1)}
    s5["verdicts"].append(V("yellow" if amt_pct > 0.95 else "green" if amt_pct > 0.6 else "gray", "个股成交额位置",
                            f"成交额 {amt_s.iloc[-1]/1e8:.2f} 亿港元（近一年 {amt_pct:.0%} 分位），为20日均值 {amr:.1f} 倍"))
    R["s5"] = s5

    # ============ 6 结论与观察清单 ============
    P("生成结论", 95)
    allv = [v for k in ("s1", "s2", "s3", "s4", "s5") for v in R[k]["verdicts"]]
    g = sum(v["status"] == "green" for v in allv); rd = sum(v["status"] == "red" for v in allv)
    lastdiv = divs[-1] if divs else None
    if lastdiv and lastdiv["结果"] == "待观察":
        stage = "分歧中（待验证）"
    elif lastdiv and "✅" in lastdiv["结果"] and lastdiv["分歧后天数"] >= 1:
        stage = "分歧转一致"
    elif lastdiv and "❌" in lastdiv["结果"]:
        stage = "分歧后未修复（退潮风险）"
    elif (B["close"].iloc[-1] / B["close"].iloc[-11] - 1) > 0.05:
        stage = "一致上涨"
    else:
        stage = "无明显主线"
    watch = []
    if lastdiv:
        watch.append({"项": f"{main_t} 收复分歧日前收", "阈值": f"≥ {lastdiv['收复线']}", "当前": f2(B['close'].iloc[-1])})
        watch.append({"项": "同伴上涨占比", "阈值": "≥ 60%", "当前": f"{f2(upr_s.iloc[-1], 0)}%"})
    watch.append({"项": "个股不破最新日低点", "阈值": f"≥ {f2(stk1y['low'].iloc[-1])}", "当前": f2(stk1y['close'].iloc[-1])})
    if sb_rows:
        watch.append({"项": "南向资金继续增持", "阈值": "持股变动 > 0", "当前": f"{sb_rows[-1].get('持股变动(万股)')} 万股"})
    R["conclusion"] = {"stage": stage, "green": g, "red": rd, "total": len(allv), "main": main_t,
                       "watch": watch, "verdicts": allv}
    P("生成买点决策信号", 97)
    pos = _compute_role_and_pos(stk, stk1y, dates, Rt, At, s2.get("ignition"))
    run_divs = [d for d in divs if not s2.get("ignition") or d["日期"] >= str((pd.Timestamp(s2["ignition"]) - pd.Timedelta(days=3)).date())]
    div_dt = pd.Timestamp(lastdiv["日期"]) if lastdiv else None
    div_age = int((dates > div_dt).sum()) if div_dt is not None else None
    div_low = f2(float(stk.loc[div_dt, "low"])) if (div_dt is not None and div_dt in stk.index and "low" in stk.columns) else None
    sig_ctx = {
        **pos,
        "market": "HK",
        "last_date": R["meta"]["last_date"],
        "last_stk_ret": f2(float(stk["ret"].iloc[-1]) * 100, 2) if pd.notna(stk["ret"].iloc[-1]) else None,
        "turnover_pct1y": s5["turnover"]["pct1y"],
        "corr20": (s4.get("stats") or {}).get("corr20"),
        "peer_up_ratio": f2(float(upr_s.iloc[-1]), 1) if Rt.shape[1] and pd.notna(upr_s.iloc[-1]) else None,
        "peer_lt5": int((Rt.iloc[-1] < -0.05).sum()) if Rt.shape[1] else 0,
        "peer_zt": int((Rt.iloc[-1] >= 0.08).sum()) if Rt.shape[1] else 0,
        "gap": f2((float(stk["ret"].iloc[-1]) - float(ew.iloc[-1])) * 100, 2) if Rt.shape[1] and pd.notna(ew.iloc[-1]) else None,
        "div_count": len(run_divs),
        "last_div_date": lastdiv["日期"] if lastdiv else None,
        "last_div_age": div_age,
        "div_low": div_low,
        "div_recover_px": lastdiv["收复线"] if lastdiv else None,
        "board_last_px": f2(float(B["close"].iloc[-1]), 2),
        "lhb_one_day_dom": False,
        "sentiment": {
            "hsi_pct": f2(float(hsi["ret"].iloc[-1]) * 100, 2) if hsi is not None and len(hsi) else None,
            "hstech_pct": f2(float(hstech["ret"].iloc[-1]) * 100, 2) if hstech is not None and len(hstech) else None,
        },
        "intraday": None,
    }
    R["signal_ctx"] = sig_ctx
    R["decision"] = compute_buy_signals(sig_ctx)
    R["replay_frames"] = _build_replay_frames("HK", stk, stk1y, dates, B, Rt, At, divs, s2.get("ignition"), False)
    R["replay"] = evaluate_replay(R["replay_frames"])
    R["log"] = ctx.log
    P("完成", 100)
    return R
