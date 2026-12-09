"""第二阶段回测与参数校准模块单元测试"""
import os
import sys
import unittest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sse_mtf import config, storage
from sse_mtf.backtest import data_loader, factors, optimizer, report_md, strategy


class TestSSEBacktest(unittest.TestCase):
    def test_01_tdx_and_csv_import_resampling(self):
        # 模拟通达信 5分钟线导出文件（含标题行、分隔日期与HHMM时间、末尾来源行）
        lines = [
            "000001 上证指数 5分钟线 前复权",
            "日期\t时间\t开盘\t最高\t最低\t收盘\t成交量\t成交额",
        ]
        for day_s in ("2026/12/08", "2026/12/09"):
            for hm in list(range(575, 691, 5)) + list(range(785, 901, 5)):
                hh, mm = divmod(hm, 60)
                t_str = f"{hh:02d}{mm:02d}"
                px = 3600.0 + (hm - 575) * 0.05
                lines.append(f"{day_s}\t{t_str}\t{px:.2f}\t{px+1:.2f}\t{px-1:.2f}\t{px+0.3:.2f}\t10000\t36000000")
        lines.append("数据来源:通达信")
        raw = "\n".join(lines).encode("gbk")

        meta = data_loader.import_user_csv(raw, "tdx_000001_5m.txt", target_tf="120m")
        self.assertEqual(meta["tf"], "120m")
        self.assertEqual(meta["bar_count"], 4)

        loaded = data_loader.load_historical_bars(dataset_id=meta["dataset_id"], tf="120m")
        self.assertEqual(len(loaded["df"]), 4)
        self.assertEqual(
            loaded["df"]["dt_str"].tolist(),
            ["2026-12-08 11:30", "2026-12-08 15:00", "2026-12-09 11:30", "2026-12-09 15:00"],
        )

        # 清理测试导入记录（先提交关闭外层连接，再更新索引缓存，避免 SQLite 锁）
        con = storage._conn()
        try:
            con.execute("DELETE FROM kline_cache WHERE symbol LIKE ?", (f"USER_CSV%{meta['dataset_id']}%",))
            con.execute("DELETE FROM kline_cache WHERE symbol='USER_CSV_META' AND tf=?", (meta["dataset_id"],))
            con.commit()
        finally:
            con.close()
        idx_rec = storage.load_kline_cache("USER_CSV_INDEX", "LIST")
        if idx_rec and idx_rec.get("records"):
            cleaned = [x for x in idx_rec["records"] if x.get("dataset_id") != meta["dataset_id"]]
            storage.save_kline_cache("USER_CSV_INDEX", "LIST", cleaned)

    def test_02_all_six_factors_and_strategy_and_grid(self):
        df = data_loader.generate_long_demo_bars("000001.SH", "1D", years=5)
        self.assertGreaterEqual(len(df), 1000)

        cfg = dict(config.DEFAULT_SETTINGS)
        fac = factors.run_all_factors(df, cfg)
        self.assertEqual(len(fac["factors"]), 6)
        for f in fac["factors"]:
            self.assertIn("rows", f)
            self.assertTrue(len(f["rows"]) >= 2)
            for r in f["rows"]:
                self.assertIn("small_sample", r)
                self.assertEqual(r["small_sample"], (r.get("triggers") or 0) < 15)
                if r is f.get("summary_stat") and (r.get("triggers") or 0) < 15:
                    self.assertIn("样本偏少", f["verdict"])

        # 策略回测（默认关闭趋势追涨；验证防踏空对比）
        self.assertFalse(strategy.DEFAULT_STRATEGY_CFG["use_trend_entry"])
        ind = fac["ind_frame"]
        st_cost = strategy.run_swing_strategy(df, cfg, tf="1D", cost_bps=2.0, ind_pre=ind)
        st_zero = strategy.run_swing_strategy(df, cfg, tf="1D", cost_bps=0.0, ind_pre=ind)
        self.assertGreaterEqual(st_zero["strategy_perf"]["total_ret_pct"], st_cost["strategy_perf"]["total_ret_pct"])
        self.assertEqual([x["regime"] for x in st_cost["regime_breakdown"]], ["bull", "bear", "range"])
        diag = st_cost.get("plain_diagnosis") or {}
        self.assertEqual(diag.get("mode"), "defensive")
        self.assertTrue(len(diag.get("headline", "")) > 10)
        self.assertTrue(len(diag.get("bullets", [])) >= 2)
        range_row = next((x for x in st_cost["regime_breakdown"] if x["regime"] == "range"), None)
        if range_row and range_row["strat_ret_pct"] < -5.0:
            joined = diag["headline"] + " ".join(diag["bullets"])
            self.assertNotIn("即可保本", joined)
            self.assertIn("磨损", joined)

        # 3x4 IS/OOS 参数网格 + 高原优选
        grid = optimizer.run_param_grid(df, cfg, tf="1D", cost_bps=2.0)
        self.assertEqual(len(grid["cells"]), 12)
        self.assertIsNotNone(grid["recommended"])
        self.assertTrue(grid["recommended"]["is_recommended"])

        # Markdown 报告导出
        md = report_md.build_markdown_report({
            "meta": {"symbol": "000001.SH", "name": "上证指数", "tf": "1D", "data_source": "offline_demo",
                     "start_date": df["dt_str"].iloc[0], "end_date": df["dt_str"].iloc[-1],
                     "bar_count": len(df), "cost_bps": 2.0},
            "factors_result": fac,
            "strategy_result": st_cost,
            "grid_result": grid,
        })
        for title in ("一、6 个独立技术因子的历史统计检验", "二、波段策略 vs 买入持有基准", "三、分行情工况绩效拆解", "四、双 MACD 参数网格样本内外检验与高原优选"):
            self.assertIn(title, md)


if __name__ == "__main__":
    unittest.main()
