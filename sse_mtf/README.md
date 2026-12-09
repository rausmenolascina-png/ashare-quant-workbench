# 上证指数多周期技术分析系统 (SSE Multi-Timeframe Analyzer)

零侵入挂载于本地工作台第 1 个栏目（`📈 上证多周期`），完整程序化实现「8 周期嵌套 × 双参数 MACD 动量定性 × 布林带开口资格与动态轨位推演 × 缠论分型与量价结构 × 交易日 16:00 自动盘后解构」。

## 目录结构

```text
stock_heat/
├── app.py                        # 注册 sse_bp 蓝图并拉起 16:00 定时/补跑线程
├── start_workbench.sh            # 一键启动脚本
├── static/
│   ├── index.html                # 顶栏新增「📈 上证多周期」作为首个栏目
│   ├── sse_mtf.css               # 深色金融界面专属样式（#viewSse 作用域隔离）
│   └── sse_mtf.js                # 8周期状态矩阵 + ECharts 3联图 + 设置弹窗 + 复盘面板
└── sse_mtf/
    ├── config.py                 # 8周期定义、标的代码映射与默认指标参数
    ├── storage.py                # SQLite 持久化（设置 / K线缓存 / 交易日历 / 16:00 报告）
    ├── data_feed.py              # AkShare 拉取、A股严格分钟合成(30m=8 / 60m=4 / 120m=2)与离线兜底
    ├── indicators.py             # 双参数MACD、BOLL(斜率/120根BBW分位/未来3根推演)、ATR、缠论包含分型、上下午量能比
    ├── rules_engine.py           # 零轴分级、开口资格耦合、绿柱堆单底背离、快慢线双底背离、反常试金石、共振与衰减
    ├── prompts/analyst_prompt.py # 内置《AI 盘面解构分析师 System Prompt》原文
    ├── report_service.py         # OpenAI 兼容大模型调用 + 本地 5 板块规则兜底 + Webhook 推送
    ├── scheduler.py              # Asia/Shanghai 16:00 交易日定时触发与启动自动补跑
    ├── blueprint.py              # /api/sse/* REST API
    └── tests/test_sse_mtf.py     # 核心算法与调度幂等单元测试
```

## 运行测试与启动

```bash
# 1. 运行单元测试
./.venv/bin/python -m unittest sse_mtf/tests/test_sse_mtf.py -v

# 2. 一键启动服务（浏览器打开 http://127.0.0.1:8765）
./start_workbench.sh
```
