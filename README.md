# 量化因子研究管线 (Quantitative Factor Research Pipeline)

基于 AI（大语言模型）驱动的量化因子研究框架，支持因子构建、验证、筛选、策略回测的全流程自动化。

> **注意：** 本项目数据层基于[点宽 AT 量化教学平台](https://www.digquant.com)编写。上层因子计算、验证、策略逻辑均与平台无关；如需接入其他数据源（如 JoinQuant、RiceQuant、Tushare 等），只需重写 `adapter_at.py` 适配层，实现相同接口即可。详见下方[适配其他平台](#适配其他平台)。

## 项目结构

```
量化/
├── factor_builder.py      # 因子构建智能体：LLM 生成因子代码 → 输出 parquet 数据
├── factor_validator.py    # 因子验证：IC/ICIR 分析、分组回测、单调性检验
├── factor_screener.py     # 因子筛选：多维度综合评分，生成筛选报告
├── factor_pipeline.py     # 因子研究主流程：串联构建→验证→筛选
├── factor_lib.py          # 因子计算库：各类因子公式实现
├── strategy.py            # 策略执行层：JSON 配置 → 回测 → 绩效报告
├── ai_scheduler.py        # AI 调度层：自然语言 → 策略配置 → 回测
├── adapter_at.py          # AT 平台数据适配层
├── report_interpreter.py  # 报告解读：LLM 解析回测结果
├── factor_registry.json   # 因子注册表
├── factor_data/           # 因子输出数据 & 报告
└── stock_data/            # 股票行情数据
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> `atrader` 需要从 AT 量化平台单独安装，不在 PyPI 上。

### 2. 配置环境变量

在项目根目录创建 `.env` 文件：

```
API_KEY=your_api_key
BASE_URL=https://api.deepseek.com
MODEL=deepseek-chat
```

### 3. 运行因子研究流程

```bash
# 构建并验证动量因子
python factor_pipeline.py 动量

# 构建波动率因子，设置最低 ICIR 阈值
python factor_pipeline.py 波动率 --min-icir 0.2
```

### 4. AI 调度回测

```python
import ai_scheduler as ais

result = ais.run("选过去3个月涨得最好、波动最小的20只股票")
```

## 核心模块

| 模块 | 功能 |
|------|------|
| `factor_builder` | LLM 驱动生成因子代码，自动提取并执行 |
| `factor_validator` | IC 序列、ICIR、分组收益、单调性检验 |
| `factor_screener` | 多因子综合评分、排序、筛选 |
| `ai_scheduler` | 自然语言 → 策略 JSON → 回测 → AI 诊断报告 |
| `strategy` | 基于因子得分的调仓策略回测 |

## 已注册因子

| 因子 | IC Mean | ICIR | 类型 |
|------|---------|------|------|
| amplitude | 0.0177 | 0.0964 | - |
| momentum_60d | 0.0157 | 0.0697 | - |
| low_volatility | 0.0287 | 0.1283 | 低波动 |

## 适配其他平台

项目采用适配层模式，所有平台相关调用集中在 `adapter_at.py`：

```
上层模块 (factor_lib / strategy / ai_scheduler)
        │
        ▼
  adapter_at.py  ←── 平台 API 唯一入口
        │
        ▼
   atrader (AT 平台 SDK)
```

上层所有模块通过 `adapter_at` 获取行情数据，不直接依赖 `atrader`。要接入其他平台：

1. 参照 `adapter_at.py` 的接口签名，新建 `adapter_xxx.py`
2. 实现相同的数据获取函数（K 线、基本面等），返回统一格式的 DataFrame
3. 替换上层模块中的 `import adapter_at` 即可

核心适配接口：`get_price()`、`get_fundamentals()` 等，详见 `adapter_at.py` 源码。
