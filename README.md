# A-Share Quant Workbench（热度验证与上证多周期工作台）

面向 A 股实盘复盘与交易纪律控制的本地量化分析工作台，打通 **「看大盘定仓位 → 选主线筛核心 → 验买点控风险 → 历史回测校准」** 全链路。

> **免责声明**：本项目仅作个人量化研究、指标验证与技术复盘工具使用，所有信号与回测统计结果均不构成任何投资建议。

---

## 核心功能模块

1. **📈 上证多周期裁判台（SSE Multi-Timeframe Analyzer）**
   - 同步计算 `1M / 1W / 1D / 120m / 60m / 30m / 15m / 5m` 8 个周期的双参数 MACD（稳定版 `12,26,9` × 灵敏版 `6,13,5`）、布林带（含斜率与带宽分位）、绿柱单底背离、快慢线双底背离、顶背离与高低肩 M 顶。
   - **顶部大盘裁判卡 & 反转进度**：区分「超跌小反弹」与「周线大反转」，配合全市场 **5 档情绪温度计**（两市成交额增减、涨跌停、炸板率、昨涨停溢价、最高连板）输出 **箱体震荡每日买卖与仓位上限（`min(技术, 情绪)`）**。
   - **每日 16:00 自动盘后解构**：交易日收盘后自动存档 5 板块技术解构报告（支持 OpenAI 兼容大模型接口或零配置本地规则引擎兜底）。

2. **📡 选股雷达（Theme & Regime Radar）**
   - 融合大盘 7 档宏观状态机与「量化电风扇 / 断板 A 杀反馈」，将市场题材按 **「D1 观察池 → D2/D3 分歧承接 → 👑 已确认主线」** 三层漏斗过滤，定位领涨与容量中军。

3. **🔥 买入决策（Entry Verification Cockpit）**
   - 支持 A 股及港股个股全市场查询、实时分时、多概念热度与分歧买点核验，同步显示大盘多周期双门禁约束。

4. **🔬 历史回测与参数校准（Backtest & Calibration）**
   - 直接复用实时规则引擎对 6 项核心技术因子进行独立历史统计检验（含 `<15` 次小样本警示）、3×4 双 MACD 样本内外参数高原网格，以及牛/熊/震荡三工况净值与回撤拆解。

---

## 界面预览

### 1. 上证多周期裁判台（反转预警 + 情绪温度计 + 每日买卖建议）
![上证多周期裁判台](docs/screenshots/01_sse_referee.png)

### 2. 8 周期全景状态与交互 K 线 / 双参数 MACD
![8周期矩阵与K线双MACD](docs/screenshots/02_sse_kline.png)

### 3. 选股雷达（宏观状态机 + 电风扇识别 + 主线漏斗）
![选股雷达](docs/screenshots/03_radar.png)

### 4. 个股买入决策驾驶舱（A/H 全市场检索 + 分歧买点）
![买入决策](docs/screenshots/04_decision.png)

### 5. 历史量化回测与双 MACD 参数高原校准
![历史回测与参数校准](docs/screenshots/05_backtest.png)

---

## 快速启动

### 1. 准备环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 启动工作台

```bash
./start_workbench.sh
```

启动后在浏览器访问：`http://127.0.0.1:8765`

> 大模型 API Key 与 Webhook 推送配置可在页面「⚙ 参数与 API 设置」中填写，配置保存在本地 `data/sse_mtf.db`（默认已被 `.gitignore` 忽略，不会泄露到仓库）。

---

## 目录结构

```text
.
├── app.py                   # Flask 主服务入口
├── engine.py                # 个股实时行情与概念/买点分析引擎
├── radar.py                 # 大盘状态机、电风扇识别与主线筛选雷达
├── sse_mtf/                 # 上证多周期裁判台、16:00 调度与历史回测模块
│   ├── rules_engine.py      # 8 周期指标诊断、反转进度、情绪温度与震荡决策
│   ├── blueprint.py         # /api/sse/* 路由层
│   ├── scheduler.py         # 交易日 16:00 自动复盘调度与补跑
│   └── backtest/            # 6 因子统计检验、参数高原网格与波段回测
├── static/                  # 前端单页界面与 ECharts 可视化脚本
├── requirements.txt         # Python 依赖清单
└── start_workbench.sh       # 一键启动脚本
```

---

## 运行单元测试

```bash
.venv/bin/python -m unittest sse_mtf.tests.test_sse_mtf sse_mtf.tests.test_backtest -v
```
