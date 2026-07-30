# -*- coding: utf-8 -*-
"""
AI 调度层 (AI Scheduler)
自然语言 → LLM → 策略配置 JSON → 回测 → 绩效报告

用法：
    import ai_scheduler as ais
    result = ais.run("选过去3个月涨得最好、波动最小的20只股票")

环境变量（在 .env 或系统环境中设置）：
    BASE_URL    — API 地址，如 https://api.deepseek.com
    API_KEY     — API 密钥
    MODEL       — 模型名，默认 deepseek-chat
"""

import os
import sys
import json
import tempfile
import subprocess
from openai import OpenAI
from typing import Optional
from dotenv import load_dotenv

# 加载项目根目录的 .env 文件
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ================================================================
# 因子说明书（System Prompt）
# ================================================================
SYSTEM_PROMPT = """你是一个量化策略配置助手。根据用户的自然语言描述，生成一个 JSON 格式的多因子策略配置。

## 可用因子

### 时间序列因子（基于行情计算，type="ts"）

| func | 参数 | 说明 |
|------|------|------|
| momentum | period: int (默认20) | N期收益率，越大表示近期涨得越多 |
| low_vol | period: int (默认20) | 低波动因子，越大表示波动率越低 |
| volatility | period: int (默认20) | 波动率，越大表示波动越大 |
| pct_change | period: int | 同 momentum，N期涨跌幅 |
| rolling_mean | period: int | N期均价，用于趋势判断 |
| rolling_std | period: int | N期波动率标准差 |
| ts_sum | period: int | N期累计（常用于成交量） |
| ts_rank | period: int | N期滚动排名（0~1） |

示例：{"name": "动量20日", "type": "ts", "func": "momentum", "params": {"period": 20}, "weight": 0.5, "preprocess": ["winsorize", "zscore"]}

### 外部因子（从平台拉取，type="external"）

| factor_name | transform | 说明 |
|-------------|-----------|------|
| pe_ratio_ttm | value_factor | 市盈率（1/PE，越低得分越高） |
| pb_ratio | value_factor | 市净率（1/PB，越低得分越高） |

示例：{"name": "估值", "type": "external", "factor_name": "pe_ratio_ttm", "transform": "value_factor", "weight": 0.3, "preprocess": ["winsorize", "zscore"]}

### 可选预处理步骤（preprocess）
- winsorize：去极值（缩尾到1%/99%分位）
- zscore：标准化（均值0，标准差1）
默认用 ["winsorize", "zscore"]，顺序执行。

### 盘中动态与封板类因子（需分钟线数据）

| func | 参数 | 说明 |
|------|------|------|
| pullback_speed | period_minutes: int | 拉升速度 = (当前高-N分钟前高)/N |
| volume_spurt | 无 | 拉升量比 = 当前量/5日同时段均量 |
| first_limit_time | limit_price: float | 首次封板bar序号，越小越强 |
| limit_order_ratio | float_shares: float | 封单比例 = 封单量/流通股本 |
| blast_count | limit_price: float | 炸板次数，封板后打开的轮回数 |
| sector_strength | 无 | 同板块涨停比例 = 涨停家数/板块总数 |

## 权重规则
- 所有权重之和应为 1.0
- 动量类因子通常权重大（0.3~0.5），低波/估值类偏低（0.2~0.3）
- 只配1个因子则权重为 1.0

## 持仓与调仓
- hold_n：持仓数量，默认 20
- rebalance_freq：调仓频率（天），1=每日，5=每周，20=每月

## 输出格式
只输出 JSON，不要有其他文字。格式如下：

{
  "name": "策略名称",
  "initial_cash": 1000000,
  "hold_n": 20,
  "rebalance_freq": 1,
  "index_code": "hs300",
  "begin_date": "2024-01-01",
  "end_date": "2024-06-01",
  "factors": [...]
}

index_code 可选：hs300（沪深300）、zz500（中证500）、sz50（上证50）。
日期范围根据用户意图推断，默认过去半年。
"""

# ================================================================
# 配置生成
# ================================================================

def _get_env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _parse_json(text: str) -> dict:
    """解析 LLM 返回的 JSON（response_format 保证合法输出）"""
    return json.loads(text.strip())


def _call_llm(system_prompt: str, user_prompt: str,
              model: str = None, api_base: str = None,
              api_key: str = None) -> str:
    """调用 LLM API（OpenAI SDK），返回生成的 JSON 字符串"""
    model = model or _get_env("MODEL", "deepseek-chat")
    api_base = api_base or _get_env("BASE_URL", "https://api.deepseek.com")
    api_key = api_key or _get_env("API_KEY", "your-api-key-here")

    client = OpenAI(api_key=api_key, base_url=api_base)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=2048,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content


def generate_config(
    user_prompt: str,
    model: str = None,
    api_base: str = None,
    api_key: str = None,
) -> dict:
    """
    自然语言 → 策略配置字典

    Args:
        user_prompt: 用户描述，如 "选过去60天动量最强的15只股票"
        model: 模型名，默认读 LLM_MODEL 环境变量
        api_base: API 地址，默认读 LLM_API_BASE 环境变量
        api_key: API 密钥，默认读 LLM_API_KEY 环境变量

    Returns:
        策略配置字典
    """
    raw = _call_llm(SYSTEM_PROMPT, user_prompt, model, api_base, api_key)
    return _parse_json(raw)


# ================================================================
# 配置验证
# ================================================================

def validate_config(config: dict) -> list[str]:
    """验证配置合法性，返回问题列表（空列表 = 合法）"""
    errors = []

    required = ["name", "begin_date", "end_date", "factors"]
    for key in required:
        if key not in config:
            errors.append(f"缺少必填字段: {key}")

    if "factors" in config:
        if not isinstance(config["factors"], list) or len(config["factors"]) == 0:
            errors.append("factors 必须是非空列表")
        else:
            total_w = 0.0
            for i, fc in enumerate(config["factors"]):
                if "type" not in fc:
                    errors.append(f"factor[{i}] 缺少 type")
                elif fc["type"] not in ("ts", "external"):
                    errors.append(f"factor[{i}] type 只能是 ts 或 external，当前: {fc['type']}")

                if fc["type"] == "ts":
                    if "func" not in fc:
                        errors.append(f"factor[{i}] (ts) 缺少 func")
                    if "params" not in fc:
                        errors.append(f"factor[{i}] (ts) 缺少 params")

                if fc["type"] == "external":
                    if "factor_name" not in fc:
                        errors.append(f"factor[{i}] (external) 缺少 factor_name")

                if "weight" in fc:
                    total_w += fc["weight"]
                else:
                    errors.append(f"factor[{i}] 缺少 weight")

            if total_w > 0 and abs(total_w - 1.0) > 0.05:
                errors.append(f"权重之和为 {total_w:.2f}，建议接近 1.0")

    return errors


# ================================================================
# 完整流程
# ================================================================

def run(
    user_prompt: str,
    model: str = None,
    api_base: str = None,
    api_key: str = None,
    dry_run: bool = False,
    timeout: int = 300,
) -> dict:
    """
    完整流水线：自然语言 → LLM生成配置 → 子进程回测 → 解析绩效

    Args:
        user_prompt: 自然语言策略描述
        model / api_base / api_key: LLM 参数，默认读环境变量
        dry_run: True 则只生成配置不跑回测
        timeout: 回测超时秒数，默认 300

    Returns:
        {"success": bool, "config": {...}, "strategy_id": "...", "performance": {...}, "errors": [...]}
    """
    result = {"success": False, "config": None, "strategy_id": None, "performance": None, "errors": []}

    # 1. 生成配置
    try:
        config = generate_config(user_prompt, model, api_base, api_key)
        result["config"] = config
    except json.JSONDecodeError as e:
        result["errors"].append(f"LLM 返回的 JSON 解析失败: {e}")
        return result
    except Exception as e:
        result["errors"].append(f"LLM API 调用失败: {e}")
        return result

    # 2. 验证
    errors = validate_config(config)
    if errors:
        result["errors"] = errors
        return result

    if dry_run:
        result["success"] = True
        return result

    # 3. 写临时配置文件
    try:
        fd, config_path = tempfile.mkstemp(suffix=".json", prefix="strategy_config_")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False)
    except OSError as e:
        result["errors"].append(f"写临时配置文件失败: {e}")
        return result

    # 4. 子进程跑 strategy.py
    strategy_dir = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.copy()
    env["STRATEGY_CONFIG_PATH"] = config_path
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            [sys.executable, "strategy.py"],
            capture_output=True, text=True, encoding="utf-8",
            cwd=strategy_dir, env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        result["errors"].append(f"回测超时（>{timeout}s）")
        os.unlink(config_path)
        return result
    finally:
        try:
            os.unlink(config_path)
        except OSError:
            pass

    if proc.returncode != 0:
        result["errors"].append(f"回测进程异常退出 (code={proc.returncode})")
        # 附 stderr 尾部帮助排查
        tail = proc.stderr.strip().split("\n")[-5:]
        result["errors"].append("stderr: " + "\n".join(tail))
        return result

    # 5. 解析 AI_RESULT
    for line in proc.stdout.split("\n"):
        if line.startswith("AI_RESULT:"):
            try:
                data = json.loads(line[len("AI_RESULT:"):])
                result["strategy_id"] = data.get("strategy_id")
                result["performance"] = data.get("performance")
                result["success"] = True
            except json.JSONDecodeError:
                result["errors"].append("解析回测结果 JSON 失败")
            break
    else:
        result["errors"].append("未在回测输出中找到 AI_RESULT")

    return result


# ================================================================
# 入口
# ================================================================
if __name__ == "__main__":
    dry = "--dry-run" in sys.argv

    if len(sys.argv) >= 2:
        prompt = sys.argv[1]
    else:
        print("=" * 60)
        print("量化策略 AI 助手 — 用自然语言描述你的策略")
        print("=" * 60)
        print("示例: 选过去60天动量最强估值最便宜的20只沪深300")
        print("（输入完成后按两次回车确认）")

        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        prompt = " ".join(lines)

    if not prompt.strip():
        print("未输入内容，退出。")
        sys.exit(0)

    prompt = prompt.strip()
    print(f"\n输入: {prompt}")
    print("=" * 60)

    result = run(prompt, dry_run=dry)

    if result["errors"]:
        print("错误:", result["errors"])

    if result["config"]:
        print("生成的配置:")
        print(json.dumps(result["config"], ensure_ascii=False, indent=2))

    if result["performance"]:
        print("\n绩效报告:")
        perf = result["performance"]
        for k, v in perf.items():
            if isinstance(v, (int, float)):
                print(f"  {k}: {v}")
            elif isinstance(v, dict):
                print(f"  {k}:")
                for kk, vv in v.items():
                    print(f"    {kk}: {vv}")
            else:
                print(f"  {k}: {v}")
