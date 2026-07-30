# -*- coding: utf-8 -*-
"""
报告解读智能体 (Report Interpreter)

支持两种解读模式：
  1. 因子验证解读 — FactorReporter: IC/ICIR + 分层回测 → AI 分析报告
  2. 策略回测解读 — BacktestReporter: 回测绩效 JSON → AI 策略诊断报告

用法：
    # 策略回测解读（主要使用场景）
    from report_interpreter import interpret_backtest
    report = interpret_backtest(performance_dict, strategy_config)

    # 因子验证解读
    from report_interpreter import FactorReporter
    reporter = FactorReporter(validator)
    reporter.generate_report()
"""

import os, json, re
from datetime import datetime
from typing import Optional, Dict, List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(ROOT_DIR, "factor_data"), exist_ok=True)


# ================================================================
# 1. LLM 调用
# ================================================================
def _call_llm(system_prompt: str, user_prompt: str,
              model: str = None, temperature: float = 0.5,
              max_tokens: int = 2048, stream: bool = False) -> str:
    model = model or os.environ.get("MODEL", "deepseek-chat")
    api_base = os.environ.get("BASE_URL", "https://api.deepseek.com")
    api_key = os.environ.get("API_KEY")
    if not api_key:
        raise ValueError("未设置 API_KEY")
    client = OpenAI(api_key=api_key, base_url=api_base)
    response = client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=max_tokens, stream=stream,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    if stream:
        full = []
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                full.append(chunk.choices[0].delta.content)
        return "".join(full)
    return response.choices[0].message.content


# ================================================================
# 2. 策略回测报告解读（核心功能）
# ================================================================
BACKTEST_SYSTEM_PROMPT = """你是一位资深量化策略分析师。你会收到一个多因子选股策略的回测绩效数据，需要写一份专业的策略诊断报告。

## 报告格式

### 一、收益概览
- 策略绝对收益（年化收益率、累计收益率）
- 相对基准的超额收益（Alpha）
- 用一句话总结：这个策略赚不赚钱、跑没跑赢大盘

### 二、风险分析
- 最大回撤及回撤区间（结合市场环境解读）
- 夏普比率、Calmar 比率的评价
- Beta 值及其含义（策略相对基准的敏感度）
- 策略波动是否在可接受范围

### 三、交易行为诊断（这是重点）
- 换手率是否过高（>10 意味着过度交易）
- 佣金占总亏损的比例（>30% 说明佣金是主要杀手）
- 胜率和盈亏比分析
- 是否有过度交易的迹象，给出改进建议

### 四、归因分析
- 根据策略配置的因子类型，分析各因子可能的市场环境适应性
- 回测期内 A 股市场风格（2022-2025 熊市+震荡），策略是否适应该环境

### 五、改进建议
- 3 条具体的、可操作的改进方向
- 按优先级排序

### 六、一句话总结
- 用一句话评价这个策略

## 写作要求
- 使用中文，专业但不晦涩
- 引用数据中的具体数字，不要泛泛而谈
- 不要把数字只报一遍，要解释"这意味着什么"
- 诚实客观——亏了就是亏了，不要粉饰，但要分析原因
- 控制在 600-1000 字
"""


def format_backtest_data(perf: Dict, strategy_config: Dict = None) -> str:
    """将回测绩效 JSON 转为 LLM 可读的格式化文本。"""

    def _safe(v, fmt=".4f"):
        if v is None:
            return "N/A"
        try:
            return format(float(v), fmt)
        except (ValueError, TypeError):
            return str(v)

    def _pct(v):
        if v is None:
            return "N/A"
        try:
            return f"{float(v) * 100:.2f}%"
        except (ValueError, TypeError):
            return str(v)

    # 提取日期
    begin = str(perf.get("begin_date", "")).replace("[datetime.datetime(", "").split(",")[0] if perf.get("begin_date") else "N/A"
    end = str(perf.get("end_date", "")).replace("[datetime.datetime(", "").split(",")[0] if perf.get("end_date") else "N/A"

    # 提取月份信息中的月度收益
    month_info = perf.get("month_info_arr", {})
    month_labels = month_info.get("month", "")
    month_returns = month_info.get("net_profit", "")

    lines = []
    lines.append("# 策略回测绩效数据")
    lines.append("")
    lines.append(f"## 策略概要")
    lines.append(f"- 策略名称: {perf.get('strategy_name', 'N/A')}")
    lines.append(f"- 回测区间: {begin} ~ {end}")
    lines.append(f"- 交易天数: {perf.get('trading_days', 'N/A')}")
    lines.append(f"- 初始资金: {perf.get('init_cash', 0):,.0f} 元") if perf.get('init_cash') else None
    lines.append(f"- 期末资产: {perf.get('total_property', 0):,.0f} 元") if perf.get('total_property') else None
    lines.append("")

    lines.append("## 收益指标")
    lines.append(f"- 累计收益率 (策略): {_pct(perf.get('cum_return'))}")
    lines.append(f"- 累计收益率 (基准): {_pct(perf.get('cum_return_bm'))}")
    lines.append(f"- 年化收益率: {_pct(perf.get('annu_return'))}")
    lines.append(f"- Alpha (超额收益): {_pct(perf.get('alpha'))}")
    lines.append(f"- Beta: {_safe(perf.get('beta'))}")
    lines.append(f"- 净利润: {perf.get('net_profit', 0):,.0f} 元") if perf.get('net_profit') else None
    lines.append("")

    lines.append("## 风险指标")
    lines.append(f"- 最大回撤: {_pct(perf.get('max_drawback_rate'))}")
    lines.append(f"- 最大回撤金额: {perf.get('max_drawback', 0):,.0f} 元") if perf.get('max_drawback') else None
    lines.append(f"- 回撤区间: {perf.get('max_drawdown_period', 'N/A')}")
    lines.append(f"- 夏普比率: {_safe(perf.get('sharpe_ratio'))}")
    lines.append(f"- 信息比率: {_safe(perf.get('info_ratio'))}")
    lines.append(f"- Calmar 比率: {_safe(perf.get('calmar_ratio'))}")
    lines.append(f"- Sortino 比率: {_safe(perf.get('sortino_ratio'))}")
    lines.append("")

    lines.append("## 交易行为")
    lines.append(f"- 总交易笔数: {perf.get('total_trade', 'N/A')}")
    lines.append(f"- 盈利笔数 / 亏损笔数: {perf.get('profit_trade', '?')} / {perf.get('loss_trade', '?')}")
    lines.append(f"- 胜率: {_pct(perf.get('odds'))}")
    lines.append(f"- 平均盈利: {perf.get('aver_profit', 0):,.0f} 元 / 平均亏损: {perf.get('aver_loss', 0):,.0f} 元") if perf.get('aver_profit') else None
    lines.append(f"- 盈亏比: {_safe(perf.get('pl_ratio'))}")
    lines.append(f"- 年化换手率: {_safe(perf.get('turnover_rate'), '.1f')} 倍")
    lines.append(f"- 佣金总额: {perf.get('commission_paid', 0):,.0f} 元") if perf.get('commission_paid') else None
    lines.append(f"- 佣金占净利润: {_pct(perf.get('commission2np'))}（负值表示佣金加剧亏损）")
    lines.append(f"- 平均持仓天数: {_safe(perf.get('aver_holding_time'), '.1f')} 天")
    lines.append("")

    # 策略配置（如果有）
    if strategy_config:
        lines.append("## 策略配置")
        lines.append(f"- 策略名称: {strategy_config.get('name', 'N/A')}")
        lines.append(f"- 持仓数量: {strategy_config.get('hold_n', 'N/A')} 只")
        lines.append(f"- 调仓频率: 每 {strategy_config.get('rebalance_freq', 'N/A')} 个交易日")
        lines.append(f"- 指数池: {strategy_config.get('index_code', 'N/A')}")
        factors = strategy_config.get("factors", [])
        if factors:
            lines.append("- 因子配置:")
            for fc in factors:
                w = fc.get("weight", 0)
                name = fc.get("name", fc.get("factor_name", "?"))
                ftype = fc.get("type", "?")
                lines.append(f"  - {name} (类型={ftype}, 权重={w:.2%})" if isinstance(w, float) else f"  - {name} (类型={ftype}, 权重={w})")

    return "\n".join(lines)


class BacktestReporter:
    """策略回测报告解读智能体：回测 JSON → LLM → 诊断报告"""

    def __init__(self, performance: Dict, strategy_config: Dict = None):
        self.perf = performance
        self.config = strategy_config
        self.report: str = ""
        self.report_path: str = ""

    def generate_report(self, model: str = None, verbose: bool = True,
                        output_dir: str = None) -> str:
        if verbose:
            name = self.perf.get("strategy_name", "策略")
            print(f"[BacktestReporter] 正在解读 {name} 的回测结果...")

        summary_text = format_backtest_data(self.perf, self.config)
        user_prompt = f"请根据以下策略回测数据，写一份专业的策略诊断报告：\n\n{summary_text}"

        self.report = _call_llm(BACKTEST_SYSTEM_PROMPT, user_prompt, model=model)

        # 组装报告
        strategy_name = self.perf.get("strategy_name", "策略回测")
        # 清理文件名中的非法字符
        safe_name = re.sub(r'[^\w一-鿿\-]', '_', strategy_name)[:40]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        full_report = f"# {strategy_name} — AI 策略诊断报告\n\n"
        full_report += f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        full_report += f"> 模型: {model or os.environ.get('MODEL', 'deepseek-chat')}\n\n"
        full_report += "---\n\n"
        full_report += self.report
        full_report += "\n\n---\n\n"
        full_report += "<details>\n<summary>原始回测数据（点击展开）</summary>\n\n"
        full_report += "```\n" + summary_text + "\n```\n"
        full_report += "\n</details>\n"

        out_dir = output_dir or os.path.join(ROOT_DIR, "factor_data")
        self.report_path = os.path.join(out_dir, f"{safe_name}_AI诊断报告_{timestamp}.md")
        with open(self.report_path, "w", encoding="utf-8") as f:
            f.write(full_report)

        if verbose:
            print(f"  报告已保存: {self.report_path}")
            print(f"  报告长度: {len(self.report)} 字符")
        return self.report_path

    def preview(self) -> str:
        return self.report if self.report else "(尚未生成报告)"


def interpret_backtest(performance: Dict, strategy_config: Dict = None,
                       model: str = None, verbose: bool = True) -> str:
    """一键解读策略回测结果。"""
    reporter = BacktestReporter(performance, strategy_config)
    return reporter.generate_report(model=model, verbose=verbose)


# ================================================================
# 3. 因子验证报告解读（保留原功能）
# ================================================================
FACTOR_REPORTER_PROMPT = """你是一位资深量化研究分析师。你会收到一个量化因子的验证数据（IC/ICIR + 分层回测），需要写一份专业的因子分析报告。

## 报告格式

### 一、因子概况
- 因子方向和含义

### 二、IC 分析解读
- 各周期 IC 均值和 ICIR 的评价
- IC 方向稳定性判断（多周期是否同向）

### 三、分层回测解读
- 5分组收益是否单调
- 多空收益幅度、各组区分度

### 四、综合评价
- 核心优势 1-2 点、主要风险 1-2 点
- 在多因子模型中的使用建议

### 五、一句话总结

## 写作要求
- 中文，专业但不晦涩，引用具体数据
- 不要只报数字，要给出解读
- 控制在 300-600 字
"""


def format_factor_validation(factor_name: str, ic_result: Dict,
                              gb_result: Dict, monotonicity: Dict = None) -> str:
    lines = [f"# 因子验证数据: {factor_name}", ""]
    lines.append("## IC 分析")
    for key, label in [("ic_1d", "1日"), ("ic_5d", "5日"), ("ic_10d", "10日")]:
        ic = ic_result.get(key, {})
        if ic:
            lines.append(f"- {label}周期: IC均值={ic.get('ic_mean', 0):.4f}, "
                         f"ICIR={ic.get('icir', 0):.4f}, IC>0占比={ic.get('ic_positive_ratio', 0):.2%}")

    lines.append("\n## 分层回测累计收益")
    for key, label in [("group_returns_1d", "1日调仓"), ("group_returns_5d", "5日调仓"),
                       ("group_returns_10d", "10日调仓")]:
        gr = gb_result.get(key)
        if gr is not None and not gr.empty:
            last = (1 + gr).cumprod().iloc[-1]
            vals = ", ".join(f"G{i+1}={v:.2%}" for i, v in enumerate(last.values))
            lines.append(f"- {label}: [{vals}]")

    lines.append(f"\n## 单调性: {json.dumps(monotonicity, ensure_ascii=False) if monotonicity else '未提供'}")
    return "\n".join(lines)


class FactorReporter:
    """因子验证报告解读智能体"""

    def __init__(self, validator=None):
        self.factor_name = getattr(validator, "factor_name", "unknown") if validator else ""
        self.ic_result = getattr(validator, "ic_result", {}) if validator else {}
        self.gb_result = getattr(validator, "gb_result", {}) if validator else {}
        self.monotonicity = getattr(validator, "monotonicity", {}) if validator else {}
        self.report = ""
        self.report_path = ""

    @classmethod
    def from_dict(cls, factor_name: str, data: Dict):
        reporter = cls()
        reporter.factor_name = factor_name
        reporter.ic_result = data.get("ic_result", {})
        reporter.gb_result = data.get("gb_result", {})
        reporter.monotonicity = data.get("monotonicity", {})
        return reporter

    def generate_report(self, model: str = None, verbose: bool = True) -> str:
        if verbose:
            print(f"[FactorReporter] 正在为 {self.factor_name} 生成分析报告...")
        summary = format_factor_validation(
            self.factor_name, self.ic_result, self.gb_result, self.monotonicity)
        self.report = _call_llm(FACTOR_REPORTER_PROMPT,
                                f"请根据以下因子验证数据写一份分析报告：\n\n{summary}",
                                model=model)
        full = (f"# {self.factor_name} AI 分析报告\n\n"
                f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                f"---\n\n{self.report}\n\n---\n\n"
                f"<details>\n<summary>原始数据</summary>\n\n```\n{summary}\n```\n</details>\n")
        out_dir = os.path.join(ROOT_DIR, "factor_data")
        self.report_path = os.path.join(out_dir, f"{self.factor_name}_ai_report.md")
        with open(self.report_path, "w", encoding="utf-8") as f:
            f.write(full)
        if verbose:
            print(f"  报告已保存: {self.report_path}")
        return self.report_path

    def preview(self) -> str:
        return self.report or "(尚未生成报告)"
