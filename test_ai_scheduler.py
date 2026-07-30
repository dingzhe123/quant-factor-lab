# -*- coding: utf-8 -*-
"""ai_scheduler 端到端测试：模拟 LLM 响应 → 子进程回测 → 绩效"""

import os
import sys
import json
import tempfile
import subprocess

# ── 模拟 LLM 返回的配置 ──
mock_config = {
    "name": "双动量低波策略",
    "initial_cash": 1_000_000,
    "hold_n": 15,
    "rebalance_freq": 5,
    "index_code": "hs300",
    "begin_date": "2024-01-01",
    "end_date": "2024-06-01",
    "factors": [
        {
            "name": "短期动量",
            "type": "ts",
            "func": "momentum",
            "params": {"period": 20},
            "weight": 0.35,
            "preprocess": ["winsorize", "zscore"],
        },
        {
            "name": "中期动量",
            "type": "ts",
            "func": "momentum",
            "params": {"period": 60},
            "weight": 0.40,
            "preprocess": ["winsorize", "zscore"],
        },
        {
            "name": "低波动",
            "type": "ts",
            "func": "low_vol",
            "params": {"period": 60},
            "weight": 0.25,
            "preprocess": ["winsorize", "zscore"],
        },
    ],
    "composite": {"method": "weighted"},
}

# 1. 验证配置
from ai_scheduler import validate_config
print("=== 1. 配置验证 ===")
errors = validate_config(mock_config)
if errors:
    print(f"失败: {errors}")
    sys.exit(1)
print(f"通过 (因子数={len(mock_config['factors'])}, 权重={[f['weight'] for f in mock_config['factors']]})")

# 2. 写临时配置
print("\n=== 2. 写临时配置 ===")
fd, config_path = tempfile.mkstemp(suffix=".json", prefix="test_config_")
with os.fdopen(fd, "w", encoding="utf-8") as f:
    json.dump(mock_config, f, ensure_ascii=False)
print(f"配置路径: {config_path}")

# 3. 子进程跑 strategy.py
print("\n=== 3. 执行回测 ===")
env = os.environ.copy()
env["STRATEGY_CONFIG_PATH"] = config_path
env["PYTHONIOENCODING"] = "utf-8"

proc = subprocess.run(
    [sys.executable, "strategy.py"],
    capture_output=True, text=True, encoding="utf-8",
    cwd=os.path.dirname(os.path.abspath(__file__)),
    env=env, timeout=300,
)

print(f"返回码: {proc.returncode}")

# 4. 解析结果
print("\n=== 4. 解析 AI_RESULT ===")
found = False
for line in proc.stdout.split("\n"):
    if line.startswith("AI_RESULT:"):
        data = json.loads(line[len("AI_RESULT:"):])
        strategy_id = data.get("strategy_id")
        perf = data.get("performance")
        print(f"strategy_id: {strategy_id}")

        # 关键绩效指标
        print(f"\n关键指标:")
        for k in ["annu_return", "cum_return", "max_drawback_rate", "sharpe_ratio",
                   "total_trade", "trading_days", "profit_trade", "loss_trade",
                   "odds", "turnover_rate"]:
            if k in perf:
                print(f"  {k}: {perf[k]}")
        found = True
        break

if not found:
    print("未找到 AI_RESULT!")
    print("stdout 尾部:", proc.stdout[-500:] if len(proc.stdout) > 500 else proc.stdout)
    if proc.stderr:
        print("stderr 尾部:", proc.stderr[-1000:] if len(proc.stderr) > 1000 else proc.stderr)

os.unlink(config_path)
print(f"\n=== {'测试通过' if found else '测试失败'} ===")
