"""核心算法单元测试：A股120m/60m/30m合线、绿柱分堆单底背离、快慢线双底背离、零轴状态机与开口资格、反常试金石、16:00调度补跑"""
import os
import sys
import tempfile
import unittest
import datetime as dt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sse_mtf import data_feed, indicators, report_service, rules_engine, scheduler, storage


class TestSSEMultiTimeframe(unittest.TestCase):
    def test_01_a_share_session_resampling(self):
        # 构造 2 个完整交易日的 5m K 线（每天 48 根：早盘 09:35-11:30 24根，午盘 13:05-15:00 24根）
        rows = []
        for day_s in ("2026-12-08", "2026-12-09"):
            times = []
            for hm in list(range(575, 691, 5)) + list(range(785, 901, 5)):
                hh, mm = divmod(hm, 60)
                times.append(f"{hh:02d}:{mm:02d}:00")
            for idx, t in enumerate(times):
                px = 3600.0 + idx * 0.5
                rows.append({
                    "day": f"{day_s} {t}",
                    "open": px, "high": px + 1.0, "low": px - 1.0, "close": px + 0.2,
                    "volume": 1000.0, "amount": 50000.0,
                })
        df_5m = pd.DataFrame(rows)

        df_30m = data_feed.resample_a_share_minutes(df_5m, "30m")
        df_60m = data_feed.resample_a_share_minutes(df_5m, "60m")
        df_120m = data_feed.resample_a_share_minutes(df_5m, "120m")

        # 每天严格：30m=8根，60m=4根，120m=2根
        self.assertEqual(len(df_30m), 16)
        self.assertEqual(len(df_60m), 8)
        self.assertEqual(len(df_120m), 4)
        self.assertEqual(
            df_120m["dt_str"].tolist(),
            ["2026-12-08 11:30", "2026-12-08 15:00", "2026-12-09 11:30", "2026-12-09 15:00"],
        )
        # 校验早盘根的开盘价与收盘价合成准确
        self.assertAlmostEqual(float(df_120m.iloc[0]["open"]), 3600.0)
        self.assertAlmostEqual(float(df_120m.iloc[0]["close"]), 3600.0 + 23 * 0.5 + 0.2)
        self.assertAlmostEqual(float(df_120m.iloc[0]["volume"]), 24000.0)

    def test_02_single_bottom_divergence_heaps(self):
        # 构造两段独立绿柱堆：前堆价格100，绿柱-5；后堆价格98（创低），绿柱-3（比例0.60 < 0.85 -> 强单底背离）
        n = 40
        close = pd.Series([105.0] * 10 + [102.0, 101.0, 100.0, 101.0, 102.0, 103.0] + [101.0, 99.0, 98.0, 98.5] + [101.0] * 20)
        low = close - 0.5
        mid = pd.Series([103.0] * n)
        hist = pd.Series(
            [1.0] * 10
            + [-2.0, -4.0, -5.0, -3.0, -1.0]   # 前堆：5根绿柱，深 -5.0
            + [1.5, 2.0, 1.0]                  # 红柱隔开
            + [-1.0, -2.0, -3.0, -2.5]         # 后堆：4根绿柱，深 -3.0
            + [0.5] * 18
        )
        # 截取前 25 根保证后堆在 10 根内结束
        res = rules_engine.detect_single_bottom_divergence(close.iloc[:24], low.iloc[:24], hist.iloc[:24], mid.iloc[:24])
        self.assertEqual(res["status"], "强单底背离")
        self.assertAlmostEqual(res["ratio"], 0.6, places=2)
        self.assertGreaterEqual(res["consec_count"], 1)

        # 验证弱单底背离 (0.85 <= ratio < 0.98) 与 背离失效 (>= 1.0)
        hist_weak = hist.copy()
        hist_weak.iloc[20] = -4.5  # 4.5 / 5.0 = 0.90
        res_w = rules_engine.detect_single_bottom_divergence(close.iloc[:24], low.iloc[:24], hist_weak.iloc[:24], mid.iloc[:24])
        self.assertEqual(res_w["status"], "弱单底背离")

        hist_fail = hist.copy()
        hist_fail.iloc[20] = -6.0  # 6.0 / 5.0 = 1.20 >= 1.0
        res_f = rules_engine.detect_single_bottom_divergence(close.iloc[:24], low.iloc[:24], hist_fail.iloc[:24], mid.iloc[:24])
        self.assertEqual(res_f["status"], "背离失效")

    def test_03_double_bottom_divergence_pivots(self):
        # 构造两个明显价格谷（100 -> 97）而 DIF/DEA 谷（-12 -> -6）明显抬浅
        n = 36
        low = pd.Series([108.0] * n, dtype=float)
        dif = pd.Series([-2.0] * n, dtype=float)
        dea = pd.Series([-1.5] * n, dtype=float)
        # 谷1 at idx=10
        low.iloc[8:13] = [104.0, 102.0, 100.0, 102.0, 104.0]
        dif.iloc[8:13] = [-8.0, -10.0, -12.0, -10.0, -7.0]
        dea.iloc[8:13] = [-6.0, -8.0, -9.5, -8.5, -7.0]
        # 谷2 at idx=26 (低点更低 97，DIF 更浅 -5.0)
        low.iloc[24:29] = [101.0, 99.0, 97.0, 99.0, 101.0]
        dif.iloc[24:29] = [-3.0, -4.2, -5.0, -4.0, -2.5]
        dea.iloc[24:29] = [-3.5, -4.0, -4.5, -4.0, -3.2]

        res = rules_engine.detect_double_bottom_divergence(low, dif, dea)
        self.assertTrue(res["成立"])
        self.assertIn("双底背离成立", res["label"])

    def test_04_zero_axis_and_boll_coupling_and_chanlun(self):
        # 测试 ATR 归一化零轴分级
        z_high = rules_engine.classify_zero_axis_state(25.0, 20.0, atr=30.0, close=3600.0)
        self.assertEqual(z_high["zero_state"], "水上高位")
        z_near = rules_engine.classify_zero_axis_state(7.0, 2.0, atr=30.0, close=3600.0)
        self.assertEqual(z_near["zero_state"], "水上贴近零轴")
        z_ent = rules_engine.classify_zero_axis_state(2.0, -1.5, atr=30.0, close=3600.0)
        self.assertEqual(z_ent["zero_state"], "零轴缠绕")
        z_bear = rules_engine.classify_zero_axis_state(-15.0, -12.0, atr=30.0, close=3600.0)
        self.assertEqual(z_bear["zero_state"], "水下深度空头")

        # 测试缠论包含处理 + 底分型
        df_cl = pd.DataFrame([
            {"dt_str": "2026-12-01", "open": 105, "high": 106, "low": 103, "close": 104, "volume": 100, "amount": 100},
            {"dt_str": "2026-12-02", "open": 103, "high": 104, "low": 100, "close": 101, "volume": 100, "amount": 100},
            # 包含于 12-02（向下包含后应融合，仍与后续形成底分型）
            {"dt_str": "2026-12-03", "open": 101, "high": 103, "low": 101, "close": 102, "volume": 100, "amount": 100},
            {"dt_str": "2026-12-04", "open": 102, "high": 105, "low": 101.5, "close": 104.5, "volume": 100, "amount": 100},
            {"dt_str": "2026-12-05", "open": 104, "high": 107, "low": 103, "close": 106, "volume": 100, "amount": 100},
        ])
        cl = indicators.detect_chanlun_fractals(df_cl)
        self.assertEqual(cl["merged_len"], 4)
        self.assertTrue(any(f["type"] == "底分型" for f in cl["fractals"]))

    def test_05_offline_full_analysis_and_local_5section_report(self):
        demo = data_feed.generate_offline_demo_data("000001.SH")
        self.assertEqual(len(demo), 8)
        # 检查演示数据严格满足 120m 每日 2 根
        cnts_per_day = demo["120m"]["dt_str"].str.slice(0, 10).value_counts()
        self.assertTrue((cnts_per_day == 2).all())

        # 全量规则分析（以本地规则 + demo 数据跑通 8 周期）
        res = rules_engine.run_full_analysis("000001.SH", refresh=False)
        self.assertEqual(len(res["matrix"]), 8)
        self.assertIn("weekly_switch", res["strategic"])
        self.assertIn("highest_bull_tf", res["strategic"])

        rep_md = report_service.generate_local_rule_report(res)
        for sec in ("1. 【大格局定性】", "2. 【多周期共振与反常扫描】", "3. 【动态支撑与压力（看线不看点）】", "4. 【接下来双剧本推演】", "5. 【交易纪律与风控提醒】"):
            self.assertIn(sec, rep_md)

    def test_06_scheduler_1600_and_catchup_idempotency(self):
        # 用独立临时日期验证 16:00 前跳过、非交易日跳过、16:00 后补跑且幂等不重复生成
        test_day = "2099-01-05"
        tz_bj = dt.timezone(dt.timedelta(hours=8))
        calls = []

        def fake_analyze(symbol="000001.SH", refresh=True):
            calls.append(("analyze", symbol))
            demo = data_feed.generate_offline_demo_data(symbol)
            res = rules_engine.run_full_analysis(symbol, refresh=False)
            res["strategic"]["trade_date"] = test_day
            return res

        # 清理可能残留的 2099-01-05 测试记录
        con = storage._conn()
        try:
            con.execute("DELETE FROM reports WHERE trade_date=?", (test_day,))
            con.commit()
        finally:
            con.close()

        # 1) 非交易日应跳过
        r0 = scheduler.check_and_catchup_daily_report(
            symbol="000001.SH",
            now_dt=dt.datetime(2099, 1, 5, 16, 10, tzinfo=tz_bj),
            is_trading_fn=lambda d: False,
            analyzer_fn=fake_analyze,
        )
        self.assertIsNone(r0)

        # 2) 交易日但未到 16:00（15:30）应跳过
        r1 = scheduler.check_and_catchup_daily_report(
            symbol="000001.SH",
            now_dt=dt.datetime(2099, 1, 5, 15, 30, tzinfo=tz_bj),
            is_trading_fn=lambda d: True,
            analyzer_fn=fake_analyze,
        )
        self.assertIsNone(r1)

        # 3) 交易日且已过 16:00（16:05），应补跑并存入 SQLite
        r2 = scheduler.check_and_catchup_daily_report(
            symbol="000001.SH",
            now_dt=dt.datetime(2099, 1, 5, 16, 5, tzinfo=tz_bj),
            is_trading_fn=lambda d: True,
            analyzer_fn=fake_analyze,
        )
        self.assertIsNotNone(r2)
        self.assertEqual(r2["trade_date"], test_day)
        self.assertTrue(storage.has_daily_report(test_day, "000001.SH"))

        # 4) 再次调用应幂等跳过，不再重复调用 analyzer
        prev_calls = len(calls)
        r3 = scheduler.check_and_catchup_daily_report(
            symbol="000001.SH",
            now_dt=dt.datetime(2099, 1, 5, 18, 0, tzinfo=tz_bj),
            is_trading_fn=lambda d: True,
            analyzer_fn=fake_analyze,
        )
        self.assertIsNone(r3)
        self.assertEqual(len(calls), prev_calls)

        # 清理测试数据
        con = storage._conn()
        try:
            con.execute("DELETE FROM reports WHERE trade_date=?", (test_day,))
            con.commit()
        finally:
            con.close()

    def test_07_ux_bugfixes_and_referee_contract(self):
        # 1) Bug1: 连续横盘贴近下沿只记 1 次，不会刷出第7/12次试探；真正拉离>=1%后再回踩才计第2次
        n = 50
        dts = [f"2026-01-{i+1:02d}" for i in range(n)]
        df_flat = pd.DataFrame({
            "dt_str": dts,
            "open": [100.5] * n,
            "high": [101.0] * n,
            "low": [100.0 if i < 20 else 100.05 for i in range(n)],
            "close": [100.4] * n,
            "volume": [1e6] * n,
            "amount": [1e8] * n,
        })
        boll_flat = {
            "cur_upper": 103.0, "cur_mid": 101.5, "cur_lower": 100.0,
            "mid": pd.Series([101.5] * n), "upper": pd.Series([103.0] * n), "lower": pd.Series([100.0] * n),
        }
        bx1 = rules_engine.detect_box_and_resonance(df_flat, boll_flat, lookback=50, tol_pct=0.3)
        self.assertEqual(bx1["support_tests"], 1)
        self.assertNotIn("7", bx1["support_decay"])

        # 构造两次显著脱离(>=1%)后回踩 (cur_c > cur_mid=101.5 -> main_sup=101.5)
        lows2 = [102.5] * n
        closes2 = [102.8] * n
        highs2 = [103.0] * n
        lows2[20] = 101.52; closes2[20] = 101.8
        for j in range(22, 27):
            lows2[j] = 102.6; closes2[j] = 102.8; highs2[j] = 103.1
        lows2[30] = 101.55; closes2[30] = 101.8
        df_2 = pd.DataFrame({"dt_str": dts, "open": closes2, "high": highs2, "low": lows2, "close": closes2, "volume": [1e6]*n, "amount": [1e8]*n})
        bx2 = rules_engine.detect_box_and_resonance(df_2, boll_flat, lookback=50, tol_pct=0.3)
        self.assertEqual(bx2["support_tests"], 2)
        self.assertIn("第2次试探", bx2["support_decay"])

        # 2) Bug2: 零轴倒计时超过10根过滤“约99根”，<=5根预警防变盘
        s_far = pd.Series([10.0, 9.9, 9.8, 9.7])  # slope=-0.1 -> 97 bars
        self.assertEqual(rules_engine._zero_axis_countdown(s_far, s_far), "远离零轴(暂安全)")
        s_near = pd.Series([1.2, 1.0, 0.8, 0.6])  # slope=-0.2 -> 3 bars
        self.assertIn("防变盘", rules_engine._zero_axis_countdown(s_near, s_near))

        # 3) Bug3: 信号风险优先级去重（M顶优先于临界抵抗窗口）
        row = {
            "tags": [
                {"text": "大级别多头临界抵抗窗口", "color": "yellow"},
                {"text": "高低肩M顶·中轨支撑转压力", "color": "red"},
            ]
        }
        rules_engine._split_row_tags(row)
        self.assertEqual(row["primary_tag"]["text"], "高低肩M顶·中轨支撑转压力")
        self.assertEqual([t["text"] for t in row["secondary_tags"]], ["大级别多头临界抵抗窗口"])

        # 4) 裁判卡与 3 级体温条：无公式术语(DIF/DEA/ATR/BBW)
        res = rules_engine.run_full_analysis("000001.SH", refresh=False)
        ref = res.get("referee") or {}
        thermo = res.get("thermometer") or []
        self.assertIn(ref.get("light"), ("green", "yellow", "orange", "red"))
        self.assertIn("price", ref.get("support_level") or {})
        self.assertIn("price", ref.get("pressure_level") or {})
        self.assertEqual(len(thermo), 3)
        plain_blob = " ".join([
            str(ref.get("conclusion")),
            str(ref.get("support_level")),
            str(ref.get("pressure_level")),
            *(ref.get("dos") or []),
            *(ref.get("donts") or []),
            *(t.get("detail", "") for t in thermo),
        ])
        for jargon in ("DIF", "DEA", "ATR", "BBW"):
            self.assertNotIn(jargon, plain_blob)

    def test_08_reversal_sentiment_and_oscillation_action(self):
        # 1) 顶背离识别（红柱堆高点创新高但红柱萎缩 <0.85）
        n = 40
        highs = pd.Series([100.0] * n)
        closes = pd.Series([99.5] * n)
        hist = pd.Series([-1.0] * n)
        dif = pd.Series([-0.5] * n)
        # 红柱堆1: idx 6..11 max_red=3.0, high=105
        hist.iloc[6:12] = [1.0, 2.0, 3.0, 2.5, 1.5, 0.5]
        highs.iloc[8] = 105.0
        dif.iloc[8] = 2.0
        # 间隔绿柱: 12..19 保持负值
        # 红柱堆2: idx 30..35 max_red=1.6, high=106 (新高但明显萎缩)
        hist.iloc[30:36] = [0.6, 1.2, 1.6, 1.4, 0.8, 0.3]
        highs.iloc[32] = 106.0
        dif.iloc[32] = 1.3
        td = rules_engine.detect_top_divergence(closes, highs, hist, dif)
        self.assertTrue(td["active"])
        self.assertEqual(td["label"], "顶背离")

        # 2) 情绪温度计 5 档全覆盖 + 红灯判定
        m_nuc = rules_engine.build_sentiment_meter({"total_amt_yi": 18000, "prev_total_amt_yi": 20000, "vol_ratio_5d": 0.9, "sentiment": {"zt": 35, "dt": 22, "zb_rate": 32.0, "prev_avg_pct": -1.2, "max_lb": 4}, "relay_feedback": {"akill_rate": 40.0}})
        self.assertEqual(m_nuc["stage"], "nuclear_ebb")
        self.assertTrue(m_nuc["red_alert"])
        self.assertEqual(m_nuc["pos_cap_pct"], 10)

        m_ovh = rules_engine.build_sentiment_meter({"total_amt_yi": 24000, "vol_ratio_5d": 1.4, "sentiment": {"zt": 115, "dt": 2, "zb_rate": 18.0, "prev_avg_pct": 4.2, "max_lb": 6}})
        self.assertEqual(m_ovh["stage"], "overheat")
        self.assertTrue(m_ovh["red_alert"])
        self.assertEqual(m_ovh["pos_cap_pct"], 25)

        m_ice = rules_engine.build_sentiment_meter({"total_amt_yi": 12000, "vol_ratio_5d": 0.8, "sentiment": {"zt": 24, "dt": 3, "zb_rate": 22.0, "prev_avg_pct": -0.1, "max_lb": 2}})
        self.assertEqual(m_ice["stage"], "ice_point")
        self.assertFalse(m_ice["red_alert"])

        m_act = rules_engine.build_sentiment_meter({"total_amt_yi": 19000, "vol_ratio_5d": 1.1, "sentiment": {"zt": 72, "dt": 2, "zb_rate": 20.0, "prev_avg_pct": 2.1, "max_lb": 5}})
        self.assertEqual(m_act["stage"], "active")
        self.assertEqual(m_act["pos_cap_pct"], 80)

        m_rep = rules_engine.build_sentiment_meter({"total_amt_yi": 16000, "vol_ratio_5d": 0.95, "sentiment": {"zt": 45, "dt": 4, "zb_rate": 25.0, "prev_avg_pct": 0.6, "max_lb": 3}})
        self.assertEqual(m_rep["stage"], "repair")

        # 3) 反转预警 1/3 小反弹 vs 3/3 大反转 & 顶部预警
        base_by_tf = {
            "1W": {"empty": False, "above_mid": False, "boll": {"lower_slope": -2.0, "bbw_slope": 0.2}, "macd_stable": {"zero_state": "水下深度空头"}},
            "1D": {"empty": False, "above_mid": False, "single_div": {"status": "强单底背离"}, "double_div": {"成立": False}, "chanlun": {}, "macd_fast": {"zero_state": "水上贴近零轴"}, "volume": {"vol_ratio": 0.95}, "box": {"box_pos_pct": 20.0}, "tags": []},
            "120m": {"empty": False, "above_mid": True, "macd_stable": {"zero_state": "水上高位"}, "pattern": {}, "top_div": {}, "zero_countdown": "远离零轴(暂安全)", "tags": []},
            "60m": {"empty": False, "above_mid": True, "macd_fast": {"zero_state": "水上高位"}, "pattern": {}, "top_div": {}, "tags": []},
        }
        rev1 = rules_engine.build_reversal_alerts(base_by_tf, {"weekly_switch": {"is_down_open": True}}, m_rep)
        self.assertEqual(rev1["bottom"]["score"], 1)
        self.assertEqual(rev1["bottom"]["status"], "small_rebound")

        bull_by_tf = {
            "1W": {"empty": False, "above_mid": True, "boll": {"lower_slope": 0.4, "bbw_slope": -0.1}, "macd_stable": {"zero_state": "水上贴近零轴"}},
            "1D": {"empty": False, "above_mid": True, "single_div": {"status": "强单底背离"}, "double_div": {"成立": True}, "chanlun": {}, "macd_fast": {"zero_state": "水上高位"}, "volume": {"vol_ratio": 1.3}, "box": {"box_pos_pct": 55.0}, "tags": []},
            "120m": {"empty": False, "above_mid": True, "macd_stable": {"zero_state": "水上高位"}, "pattern": {}, "top_div": {}, "zero_countdown": "远离零轴(暂安全)", "tags": []},
            "60m": {"empty": False, "above_mid": True, "macd_fast": {"zero_state": "水上高位"}, "pattern": {}, "top_div": {}, "tags": []},
        }
        rev3 = rules_engine.build_reversal_alerts(bull_by_tf, {"weekly_switch": {"is_down_open": False}}, m_act)
        self.assertEqual(rev3["bottom"]["score"], 3)
        self.assertEqual(rev3["bottom"]["status"], "major_reversal")

        # 4) 震荡市每日买卖卡：下沿可低吸 vs 上沿/过热禁止买 + min(技术, 情绪)
        ref_stub = {"tier": "green_low", "light": "green", "pos_cap_pct": 55, "support_level": {"price": 3500, "stop_line": 3480}, "pressure_level": {"price": 3680}}
        da_low = rules_engine.build_daily_action_card(base_by_tf, {}, ref_stub, rev1, m_act)
        self.assertTrue(da_low["is_oscillation"])
        self.assertEqual(da_low["buy_signal"]["action"], "可低吸")
        self.assertEqual(da_low["final_pos_cap_pct"], 45)

        da_nuc = rules_engine.build_daily_action_card(base_by_tf, {}, ref_stub, rev1, m_nuc)
        self.assertEqual(da_nuc["buy_signal"]["action"], "禁止买入")
        self.assertEqual(da_nuc["sell_signal"]["action"], "破位止损")
        self.assertEqual(da_nuc["final_pos_cap_pct"], 10)  # min(tech=45/10, sent=10)

        # 带 market_macro 跑通 run_full_analysis
        full = rules_engine.run_full_analysis("000001.SH", refresh=False, market_macro={"total_amt_yi": 23000, "vol_ratio_5d": 1.2, "sentiment": {"zt": 88, "dt": 3, "zb_rate": 24.0, "prev_avg_pct": 2.0, "max_lb": 5}})
        self.assertIn("reversal", full)
        self.assertIn("sentiment_meter", full)
        self.assertIn("daily_action", full)
        self.assertTrue(full["sentiment_meter"]["available"])


if __name__ == "__main__":
    unittest.main()
