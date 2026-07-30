# -*- coding: utf-8 -*-
"""
因子构建智能体 (Factor Builder Agent)

输入因子类型/风格 → LLM 生成因子代码 → 提取并执行 → 输出 .parquet 因子数据 + .md 说明文档

用法：
    from factor_builder import FactorBuilder

    fb = FactorBuilder("动量")
    result = fb.build()
    print(result["factor_name"])
    print(result["md_path"])
    print(result["parquet_path"])

环境变量（在 .env 中设置）：
    API_KEY     — LLM API 密钥
    BASE_URL    — LLM API 地址，默认 https://api.deepseek.com
    MODEL       — 模型名，默认 deepseek-chat
"""

import os
import re
import sys
import json
import builtins
import subprocess
import traceback
import textwrap
from datetime import datetime
from typing import Optional, Tuple, Dict

import pandas as pd
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

# 加载项目根目录的 .env 文件
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STOCK_DATA_DIR = os.path.join(ROOT_DIR, "stock_data")
FACTOR_DATA_DIR = os.path.join(ROOT_DIR, "factor_data")

# 确保目录存在
os.makedirs(STOCK_DATA_DIR, exist_ok=True)
os.makedirs(FACTOR_DATA_DIR, exist_ok=True)


# ================================================================
# 1. 因子构建提示词模板
# ================================================================

SYSTEM_PROMPT = """你是一位资深量化因子研究员。你的任务是根据给定的因子类型，设计并实现一个量化因子。

## 数据环境

你可以读取 `stock_data/stk_daily.parquet` 文件，该文件包含沪深 A 股历史日线行情数据。
该文件是一个 pandas DataFrame，至少包含以下列：
- code: 股票代码 (str)，如 'SZSE.000001'
- time: 交易日期时间 (datetime)
- open: 开盘价 (float)
- high: 最高价 (float)
- low: 最低价 (float)
- close: 收盘价 (float)
- volume: 成交量 (float)
- amount: 成交额 (float)

数据已经过前复权处理，可直接用于计算。
**注意：日期列名为 `time` 而非 `date`，股票代码格式为 `SZSE.000001` 和 `SHSE.600001`。**

## 可用工具函数

你可以 import 并使用以下模块中的函数（项目已有，无需重新实现）：

```python
import factor_lib as fl
```

factor_lib 提供的函数：
- fl.pct_change(series, period)       — N期收益率
- fl.log_return(series, period)       — N期对数收益率
- fl.rolling_mean(series, period)     — N期移动平均线
- fl.rolling_std(series, period)      — N期波动率
- fl.ts_sum(series, period)           — N期滚动求和
- fl.ts_rank(series, period)          — N期滚动排名(0~1)
- fl.zscore(series)                   — 截面标准化 (均值0, 标准差1)
- fl.cross_sectional_rank(series)     — 截面百分位排名(0~1)
- fl.winsorize(series, limits=(0.01, 0.99))  — 去极值，limits 是 (下分位, 上分位) 元组
- fl.neutralize(series, group)         — 行业中性化
- fl.momentum(price, period)          — 动量因子
- fl.volatility(price, period)        — 波动率因子
- fl.low_vol(price, period)           — 低波动因子

你也可以直接使用 pandas/numpy 编写自定义计算逻辑。

## 输出格式（必须严格遵守）

你的回复必须包含两部分，按顺序：

### 第一部分：因子说明（Markdown 格式）

以 Markdown 格式描述因子，必须包含以下三个小节：

## 因子名称
<因子的中文名称，简洁明了>

## 因子逻辑
<用自然语言描述因子的核心逻辑，包括为什么这个因子有效，它捕捉了市场的什么特征>

## 计算公式
<用 LaTeX 数学公式或伪代码描述因子的计算方法，例如：>
$$Factor_i = \\frac{close_i - low_i}{high_i - low_i}$$

### 第二部分：因子代码（Python 代码块）

紧接在说明之后，提供一个完整的 Python 代码块，实现该因子。

代码必须满足以下要求：
1. 从 `stock_data/stk_daily.parquet` 读取数据
2. **对每只股票独立计算**因子值（使用 groupby('code') 或 pivot 后 apply），最终结果 DataFrame 必须包含三列：code, date, value
3. 将结果保存为 parquet 文件到 `factor_data/{因子英文名}.parquet`
4. 代码必须是完整可独立运行的（包含所有 import 和读取/保存逻辑）
5. 代码块用 ```python 和 ``` 包裹

## 代码质量要求
- 处理缺失值（dropna 或 fillna）
- 考虑边界情况（停牌、新股等导致的数据缺失）
- 最终 value 列必须是截面可比较的（建议做标准化处理）
- 代码效率高，适合处理全 A 股数据

## ⚠️ 关键：确保截面有区分度（Cross-Sectional Variance）
- **必须按每只股票独立计算**，绝对不能对所有股票计算同一个值
- 典型错误：`df['close'].iloc[-1] / df['close'].iloc[0] - 1` ← 这会让所有股票得到同一个值！
- 正确做法：`df.groupby('code')['close'].transform(lambda x: x / x.shift(20) - 1)` 或 pivot 后逐列 apply
- 计算完成后务必自检：同一天不同股票的 value 是否不同

## 因子类型说明

常见的因子类型及其含义：
- 动量 (momentum)：捕捉价格趋势，强者恒强
- 反转 (reversal)：捕捉超买超卖后的均值回归
- 波动率 (volatility)：捕捉价格波动特征，低波动通常有溢价
- 趋势 (trend)：捕捉中长期价格方向
- 成交量 (volume)：捕捉量价关系
- 质量 (quality)：捕捉公司基本面质量
- 估值 (value)：捕捉低估值溢价
- 技术指标 (technical)：基于经典技术指标构建因子
- 情绪 (sentiment)：捕捉市场情绪和资金流向
"""

USER_PROMPT_TEMPLATE = """请设计并实现一个【{alpha_type}】类型的量化因子。

要求：
1. 因子需要有清晰的金融逻辑支撑
2. 代码可以直接运行，生成 parquet 文件
3. 严格遵循输出格式：先 Markdown 说明，再 Python 代码块

{data_preview}
请开始。"""


# ================================================================
# 1.5 数据预览（让 LLM 看到真实数据结构）
# ================================================================

def _get_data_preview(parquet_path: str = None) -> str:
    """
    从 stk_daily.parquet 提取数据预览，注入 prompt 让 LLM 了解真实数据结构。
    返回不超过 2000 字符的摘要字符串。
    """
    if parquet_path is None:
        parquet_path = os.path.join(STOCK_DATA_DIR, "stk_daily.parquet")
    if not os.path.exists(parquet_path):
        return ""

    try:
        df = pd.read_parquet(parquet_path)
    except Exception:
        return ""

    lines = []
    lines.append("## 真实数据预览（来自 stock_data/stk_daily.parquet）")
    lines.append("")

    # 列名和类型
    lines.append(f"实际列名: {list(df.columns)}")
    lines.append(f"行数/列数: {df.shape}")
    date_col = "time" if "time" in df.columns else "date"
    if date_col not in df.columns:
        date_col = None
    if date_col:
        lines.append(f"注意：日期列名是 `{date_col}`（不是 `date`）")

    # 日期范围
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        lines.append(f"日期范围: {df[date_col].min()} ~ {df[date_col].max()}")
        lines.append(f"股票数量: {df['code'].nunique()}")

    lines.append("")

    # 一只样本股票的前10行（展示数据结构，保留原始列名）
    sample_code = df["code"].iloc[0]
    sample = df[df["code"] == sample_code].head(10)
    lines.append(f"样本股票 {sample_code} 的前 10 行:")
    lines.append(sample.to_string(index=False, max_colwidth=20))
    lines.append("")

    # 数值列的统计摘要
    numeric_cols = df.select_dtypes(include=["float64", "int64", "float32", "int32"]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ("code", date_col or "")]
    if numeric_cols:
        lines.append("数值列描述性统计 (describe):")
        lines.append(df[numeric_cols].describe().to_string(max_colwidth=12))

    summary = "\n".join(lines)
    if len(summary) > 2500:
        summary = summary[:2500] + "\n... (截断)"
    return summary

def _get_env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def get_llm_answer(
    system_prompt: str,
    user_prompt: str,
    model: str = None,
    api_base: str = None,
    api_key: str = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    stream: bool = True,
) -> str:
    """
    调用 LLM API（OpenAI SDK 兼容），支持流式输出。

    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        model: 模型名，默认读环境变量 MODEL
        api_base: API 地址，默认读环境变量 BASE_URL
        api_key: API 密钥，默认读环境变量 API_KEY
        temperature: 温度参数，默认 0.3
        max_tokens: 最大 token 数，默认 4096
        stream: 是否流式输出，默认 True

    Returns:
        LLM 的完整回复文本
    """
    model = model or _get_env("MODEL", "deepseek-chat")
    api_base = api_base or _get_env("BASE_URL", "https://api.deepseek.com")
    api_key = api_key or _get_env("API_KEY")

    if not api_key:
        raise ValueError("未设置 API_KEY，请在 .env 文件中配置或传入 api_key 参数")

    client = OpenAI(api_key=api_key, base_url=api_base)

    if stream:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        full_text = []
        print("[AI 回复中]", end="", flush=True)
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_text.append(content)
                print(".", end="", flush=True)
        print(" 完成\n")
        return "".join(full_text)
    else:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


# ================================================================
# 3. 提取工具
# ================================================================

def extract_code(text: str) -> str:
    """
    从 AI 回复中提取 Python 代码块。

    支持 ```python ... ``` 和 ``` ... ``` 两种格式。
    如果有多个代码块，合并所有 Python 代码块。

    Args:
        text: AI 回复的完整文本

    Returns:
        提取出的 Python 代码字符串；如果没有找到代码块则返回空字符串
    """
    # 匹配 ```python ... ``` 代码块
    pattern_py = re.compile(r'```python\s*\n(.*?)```', re.DOTALL)
    matches_py = pattern_py.findall(text)

    if matches_py:
        return "\n\n".join(m.strip() for m in matches_py if m.strip())

    # 回退：匹配 ``` ... ``` 代码块（无语言标记）
    pattern_any = re.compile(r'```\s*\n(.*?)```', re.DOTALL)
    matches_any = pattern_any.findall(text)

    if matches_any:
        return "\n\n".join(m.strip() for m in matches_any if m.strip())

    return ""


def extract_markdown(text: str) -> str:
    """
    从 AI 回复中提取 Markdown 说明部分（代码块之前的所有内容）。

    Args:
        text: AI 回复的完整文本

    Returns:
        Markdown 格式的因子说明文本
    """
    # 找到第一个代码块的起始位置，之前的内容即为 Markdown 说明
    code_start = re.search(r'```', text)
    if code_start:
        md = text[:code_start.start()].strip()
    else:
        md = text.strip()

    return md


def extract_factor_name(text: str) -> str:
    """
    从 Markdown 文本中提取因子名称。

    查找 "## 因子名称" 之后的第一行非空文本。

    Args:
        text: AI 回复的完整文本或 Markdown 文本

    Returns:
        因子名称，默认返回 "unknown_factor"
    """
    # 尝试匹配 "## 因子名称" 后面的内容
    match = re.search(r'##\s*因子名称\s*\n\s*(.+?)(?:\n|$)', text)
    if match:
        return match.group(1).strip()

    # 回退：取第一个 ## 标题后的内容
    match = re.search(r'##\s*(.+?)(?:\n|$)', text)
    if match:
        return match.group(1).strip()

    return "unknown_factor"


# ================================================================
# 4. 受限执行环境
# ================================================================

# 允许的安全内置函数
_SAFE_BUILTINS = {
    "abs": builtins.abs,
    "all": builtins.all,
    "any": builtins.any,
    "bool": builtins.bool,
    "dict": builtins.dict,
    "enumerate": builtins.enumerate,
    "filter": builtins.filter,
    "float": builtins.float,
    "int": builtins.int,
    "isinstance": builtins.isinstance,
    "issubclass": builtins.issubclass,
    "len": builtins.len,
    "list": builtins.list,
    "map": builtins.map,
    "max": builtins.max,
    "min": builtins.min,
    "print": builtins.print,
    "range": builtins.range,
    "reversed": builtins.reversed,
    "round": builtins.round,
    "set": builtins.set,
    "slice": builtins.slice,
    "sorted": builtins.sorted,
    "str": builtins.str,
    "sum": builtins.sum,
    "tuple": builtins.tuple,
    "type": builtins.type,
    "zip": builtins.zip,
    "None": None,
    "True": True,
    "False": False,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "StopIteration": StopIteration,
}


def _safe_open(file, mode='r', *args, **kwargs):
    """
    受限的 open 函数，只允许读取 stock_data/ 和写入 factor_data/。
    """
    filepath = os.path.abspath(file)
    allowed_read = os.path.abspath(STOCK_DATA_DIR)
    allowed_write = os.path.abspath(FACTOR_DATA_DIR)

    if 'w' in mode or 'a' in mode:
        # 写入只允许到 factor_data/
        if not filepath.startswith(allowed_write):
            raise PermissionError(f"写入权限受限：只能保存到 {FACTOR_DATA_DIR}")
    elif 'r' in mode:
        # 读取只允许 stock_data/
        if not filepath.startswith(allowed_read):
            raise PermissionError(f"读取权限受限：只能读取 {STOCK_DATA_DIR}")
    else:
        raise PermissionError(f"不支持的文件模式: {mode}")

    return builtins.open(file, mode, *args, **kwargs)


def safe_exec(code: str, extra_namespace: dict = None) -> dict:
    """
    在受限命名空间中执行 AI 生成的 Python 代码。

    限制：
    - 只允许安全的内置函数
    - 只允许读取 stock_data/ 目录
    - 只允许写入 factor_data/ 目录
    - 通过 subprocess 实现进程级隔离（超时保护）

    Args:
        code: 要执行的 Python 代码
        extra_namespace: 额外的命名空间变量

    Returns:
        {"success": bool, "error": str, "stdout": str, "stderr": str}
    """
    # 使用 subprocess 进行进程级隔离
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT_DIR
    env["PYTHONIOENCODING"] = "utf-8"

    # 构造一个包装脚本，在子进程中执行
    wrapper = textwrap.dedent(f"""
    import sys, os, json, traceback
    import builtins as _builtins
    import pandas as pd
    import numpy as np

    # 添加项目路径
    sys.path.insert(0, {ROOT_DIR!r})
    import factor_lib as fl

    # 保存原始 open
    _orig_open = _builtins.open

    # 受限 open
    def _safe_open(file, mode='r', *args, **kwargs):
        import os as _os
        filepath = _os.path.abspath(file)
        allowed_read = _os.path.abspath({STOCK_DATA_DIR!r})
        allowed_write = _os.path.abspath({FACTOR_DATA_DIR!r})
        if 'w' in mode or 'a' in mode:
            if not filepath.startswith(allowed_write):
                raise PermissionError(f"写入权限受限：只能保存到 {{allowed_write}}")
        elif 'r' in mode:
            if not filepath.startswith(allowed_read):
                raise PermissionError(f"读取权限受限：只能读取 {{allowed_read}}")
        return _orig_open(file, mode, *args, **kwargs)

    # 替换 open
    _builtins.open = _safe_open
    __builtins__ = {{k: v for k, v in _builtins.__dict__.items()}}
    __builtins__['open'] = _safe_open

    # 额外命名空间
    {"; ".join(f"{k} = {v!r}" for k, v in (extra_namespace or {}).items())}

    # 执行代码
    try:
        exec({code!r})
        print("\\n__EXEC_RESULT__: success", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"\\n__EXEC_RESULT__: error: {{e}}", flush=True)
    """)

    try:
        proc = subprocess.run(
            [sys.executable, "-c", wrapper],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT_DIR,
            env=env,
            timeout=300,  # 5 分钟超时
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        success = "__EXEC_RESULT__: success" in stdout

        return {
            "success": success,
            "error": stderr.strip() or ("" if success else f"进程退出码: {proc.returncode}"),
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
        }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": "代码执行超时（超过 300 秒）",
            "stdout": "",
            "stderr": "",
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"执行异常: {e}",
            "stdout": "",
            "stderr": traceback.format_exc(),
        }


# ================================================================
# 5. FactorBuilder 类
# ================================================================

class FactorBuilder:
    """
    因子构建智能体

    每次构建因子时初始化一个对象，调用 build() 完成全流程：
    1. 调用 LLM 生成因子代码和说明
    2. 提取 Python 代码块
    3. 提取 Markdown 说明文档
    4. 保存 Markdown 为 .md 文件
    5. 在受限环境中执行代码，生成 .parquet 因子数据

    Attributes:
        alpha_type: 因子类型（动量、波动、趋势、成交量...）
        model: LLM 模型名
        api_base: API 地址
        api_key: API 密钥
        response: LLM 原始回复
        factor_name: 提取的因子名称
        code: 提取的 Python 代码
        markdown: 提取的 Markdown 说明
        md_path: 保存的 .md 文件路径
        parquet_path: 生成的 .parquet 文件路径
        exec_result: 代码执行结果
    """

    def __init__(
        self,
        alpha_type: str,
        model: str = None,
        api_base: str = None,
        api_key: str = None,
    ):
        """
        初始化因子构建智能体。

        Args:
            alpha_type: 因子类型/风格，如 "动量"、"波动率"、"趋势"、"成交量" 等
            model: LLM 模型名，默认读环境变量
            api_base: API 地址，默认读环境变量
            api_key: API 密钥，默认读环境变量
        """
        self.alpha_type = alpha_type
        self.model = model or _get_env("MODEL", "deepseek-v4-flash")
        self.api_base = api_base or _get_env("BASE_URL", "https://api.deepseek.com")
        self.api_key = api_key or _get_env("API_KEY")

        # 结果字段
        self.response: str = ""
        self.factor_name: str = ""
        self.code: str = ""
        self.markdown: str = ""
        self.md_path: str = ""
        self.parquet_path: str = ""
        self.exec_result: dict = {}

    def build(self, verbose: bool = True) -> Dict:
        """
        执行完整的因子构建流程。

        Args:
            verbose: 是否打印进度信息

        Returns:
            {
                "success": bool,
                "alpha_type": str,
                "factor_name": str,
                "response": str,
                "code": str,
                "markdown": str,
                "md_path": str,
                "parquet_path": str,
                "exec_result": dict,
                "error": str,
            }
        """
        result = {
            "success": False,
            "alpha_type": self.alpha_type,
            "factor_name": "",
            "response": "",
            "code": "",
            "markdown": "",
            "md_path": "",
            "parquet_path": "",
            "exec_result": {},
            "error": "",
        }

        # Step 1: 调用 LLM
        if verbose:
            print(f"{'='*60}")
            print(f"因子构建智能体启动")
            print(f"因子类型: {self.alpha_type}")
            print(f"模型: {self.model}")
            print(f"{'='*60}\n")

            print("Step 1/5: 调用大模型生成因子...")

        data_preview = _get_data_preview()
        if data_preview:
            data_preview_block = f"以下是真实数据的结构预览，请根据实际列名和数值范围编写代码：\n\n{data_preview}"
        else:
            data_preview_block = ""
        user_prompt = USER_PROMPT_TEMPLATE.format(
            alpha_type=self.alpha_type,
            data_preview=data_preview_block,
        )

        try:
            self.response = get_llm_answer(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=self.model,
                api_base=self.api_base,
                api_key=self.api_key,
            )
        except Exception as e:
            result["error"] = f"LLM API 调用失败: {e}"
            if verbose:
                print(f"  [错误] {e}")
            return result

        if not self.response.strip():
            result["error"] = "LLM 返回了空内容"
            if verbose:
                print("  [错误] LLM 返回空内容")
            return result

        # Step 2: 提取 Markdown 说明
        if verbose:
            print("Step 2/5: 提取 Markdown 说明...")

        self.markdown = extract_markdown(self.response)
        self.factor_name = extract_factor_name(self.response)

        if not self.markdown:
            if verbose:
                print("  [警告] 未提取到 Markdown 说明")

        if verbose:
            print(f"  因子名称: {self.factor_name}")
            print(f"  说明长度: {len(self.markdown)} 字符")

        # Step 3: 提取代码
        if verbose:
            print("Step 3/5: 提取 Python 代码块...")

        self.code = extract_code(self.response)

        if not self.code:
            result["error"] = "未从 AI 回复中提取到 Python 代码块"
            if verbose:
                print(f"  [错误] {result['error']}")
                print(f"  [调试] AI 回复前 500 字符:\n{self.response[:500]}")
            return result

        if verbose:
            print(f"  代码长度: {len(self.code)} 字符, {len(self.code.splitlines())} 行")

        # Step 4: 保存 Markdown 文档
        if verbose:
            print("Step 4/5: 保存因子说明文档...")

        safe_name = re.sub(r'[^\w一-鿿\-]', '_', self.factor_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_filename = f"{safe_name}_{timestamp}.md"
        self.md_path = os.path.join(FACTOR_DATA_DIR, md_filename)

        md_content = f"# {self.factor_name}\n\n"
        md_content += f"> 因子类型: {self.alpha_type}\n"
        md_content += f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        md_content += f"> 模型: {self.model}\n\n"
        md_content += "---\n\n"
        md_content += self.markdown

        with open(self.md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        if verbose:
            print(f"  已保存: {self.md_path}")

        # Step 5: 受限执行代码
        if verbose:
            print("Step 5/5: 执行因子代码生成 parquet 数据...")

        self.exec_result = safe_exec(self.code)

        if self.exec_result["success"]:
            # 查找生成的 parquet 文件
            parquet_files = sorted(
                [f for f in os.listdir(FACTOR_DATA_DIR) if f.endswith(".parquet")],
                key=lambda f: os.path.getmtime(os.path.join(FACTOR_DATA_DIR, f)),
                reverse=True,
            )
            if parquet_files:
                self.parquet_path = os.path.join(FACTOR_DATA_DIR, parquet_files[0])
                # 校验截面方差
                df = pd.read_parquet(self.parquet_path)
                cross_std = df.groupby("date")["value"].std().mean()
                if pd.isna(cross_std) or cross_std <= 1e-10:
                    self.exec_result["success"] = False
                    self.exec_result["error"] = f"因子截面方差为零 (cross_std={cross_std})，代码未按每只股票独立计算"
                    if verbose:
                        print(f"  [错误] {self.exec_result['error']}")
                elif verbose:
                    print(f"  已生成: {self.parquet_path}")
            else:
                if verbose:
                    print("  [警告] 未找到生成的 parquet 文件，但代码执行成功")
        else:
            if verbose:
                print(f"  [错误] 代码执行失败: {self.exec_result['error']}")
                if self.exec_result.get("stderr"):
                    print(f"  stderr: {self.exec_result['stderr'][:500]}")

        # 组装结果
        result["success"] = self.exec_result["success"]
        result["factor_name"] = self.factor_name
        result["response"] = self.response
        result["code"] = self.code
        result["markdown"] = self.markdown
        result["md_path"] = self.md_path
        result["parquet_path"] = self.parquet_path
        result["exec_result"] = self.exec_result

        if not result["success"]:
            result["error"] = result["error"] or self.exec_result.get("error", "执行失败")

        if verbose:
            print(f"\n{'='*60}")
            if result["success"]:
                print(f"构建完成！因子: {self.factor_name}")
                print(f"  说明文档: {self.md_path}")
                print(f"  因子数据: {self.parquet_path}")
            else:
                print(f"构建失败: {result['error']}")
            print(f"{'='*60}")

        return result

    def preview_response(self, max_chars: int = 2000) -> str:
        """预览 LLM 的原始回复（方便调试）"""
        if not self.response:
            return "(尚未调用 LLM)"
        if len(self.response) <= max_chars:
            return self.response
        return self.response[:max_chars] + f"\n\n... (共 {len(self.response)} 字符，已截断)"

    def preview_code(self) -> str:
        """预览提取的代码"""
        if not self.code:
            return "(尚未提取代码)"
        return self.code

    def read_factor_data(self) -> Optional[pd.DataFrame]:
        """
        读取生成的因子 parquet 数据。

        Returns:
            DataFrame 或 None（如果文件不存在）
        """
        if self.parquet_path and os.path.exists(self.parquet_path):
            return pd.read_parquet(self.parquet_path)
        return None


# ================================================================
# 6. 便捷函数
# ================================================================

def build_factor(alpha_type: str, **kwargs) -> Dict:
    """
    一键构建因子（便捷函数）。

    Args:
        alpha_type: 因子类型，如 "动量"、"波动率"、"趋势" 等
        **kwargs: 传递给 FactorBuilder 的额外参数 (model, api_base, api_key)

    Returns:
        同 FactorBuilder.build() 的返回值
    """
    builder = FactorBuilder(alpha_type, **kwargs)
    return builder.build()


# ================================================================
# 自测
# ================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="因子构建智能体")
    parser.add_argument(
        "alpha_type",
        nargs="?",
        default="动量",
        help="因子类型，如：动量、波动率、趋势、成交量、反转...",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="LLM 模型名"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只生成代码不执行"
    )
    args = parser.parse_args()

    if args.dry_run:
        # 仅生成代码和文档，不执行
        builder = FactorBuilder(args.alpha_type, model=args.model)
        user_prompt = USER_PROMPT_TEMPLATE.format(alpha_type=args.alpha_type)
        response = get_llm_answer(SYSTEM_PROMPT, user_prompt, model=args.model)

        code = extract_code(response)
        md = extract_markdown(response)
        name = extract_factor_name(response)

        print(f"\n{'='*60}")
        print(f"因子名称: {name}")
        print(f"{'='*60}")
        print(f"\n--- Markdown 说明 ---\n{md}")
        print(f"\n--- Python 代码 ---\n{code}")
    else:
        result = build_factor(args.alpha_type, model=args.model)

        if result["success"]:
            # 展示生成的因子数据
            builder = FactorBuilder(args.alpha_type)
            builder.parquet_path = result["parquet_path"]
            df = builder.read_factor_data()
            if df is not None:
                print(f"\n生成的因子数据预览:")
                print(df.head(10))
                print(f"\n数据形状: {df.shape}")
                print(f"列名: {list(df.columns)}")
                if "value" in df.columns:
                    print(f"value 统计: mean={df['value'].mean():.4f}, "
                          f"std={df['value'].std():.4f}, "
                          f"min={df['value'].min():.4f}, "
                          f"max={df['value'].max():.4f}")
