# -*- coding: utf-8 -*-
"""
因子筛选模块 (Factor Screener)

根据因子验证结果（ICIR、分层回测单调性等），自动决策因子的保留或丢弃。
通过筛选的因子自动注册到 factor_registry.json，并被 factor_lib.py 加载使用。

用法：
    from factor_screener import FactorScreener

    screener = FactorScreener("factor_data/momentum.parquet")
    decision = screener.evaluate()
    print(decision["decision"])  # "keep" or "drop"

    # 一键筛选 + 注册
    screener.screen_and_register()

    # 手动传入已完成验证的 FactorValidator
    from factor_validator import FactorValidator
    fv = FactorValidator("factor_data/momentum.parquet").run()
    screener = FactorScreener.from_validator(fv)
"""

import os
import re
import sys
import json
import textwrap
from datetime import datetime
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
FACTOR_DATA_DIR = os.path.join(ROOT_DIR, "factor_data")
REGISTRY_PATH = os.path.join(ROOT_DIR, "factor_registry.json")
DECISIONS_LOG_PATH = os.path.join(FACTOR_DATA_DIR, "decisions_log.jsonl")

os.makedirs(FACTOR_DATA_DIR, exist_ok=True)


# ================================================================
# 1. 筛选标准
# ================================================================

# 默认筛选规则（可自定义）
DEFAULT_RULES = {
    "min_abs_icir": 0.10,          # ICIR 绝对值下限（信号强度）
    "require_monotonic": True,      # 是否要求分层回测单调
    "min_ic_positive_ratio": None,  # IC 正值比例下限（None=不检查）
    "primary_period": "5d",         # 主要决策周期: "1d", "5d", "10d"
    "secondary_periods": ["1d", "10d"],  # 辅助验证周期
}


def _check_monotonicity(cumulative_returns: pd.Series) -> Tuple[bool, str]:
    """
    检查分层回测累计收益是否单调。

    Args:
        cumulative_returns: G1..G5 的累计收益 Series

    Returns:
        (is_monotonic, direction)  — direction 为 "increasing", "decreasing", 或 "none"
    """
    vals = cumulative_returns.values
    increasing = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    decreasing = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))

    if increasing:
        return True, "increasing"
    elif decreasing:
        return True, "decreasing"
    else:
        return False, "none"


# ================================================================
# 2. 因子注册表管理
# ================================================================

def load_registry() -> Dict:
    """加载因子注册表。"""
    if os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"version": "1.0", "factors": {}}


def save_registry(registry: Dict) -> None:
    """保存因子注册表。"""
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def register_factor(
    factor_name: str,
    parquet_path: str,
    metadata: Dict,
) -> str:
    """
    将因子注册到 factor_registry.json。

    Args:
        factor_name: 因子名称
        parquet_path: 因子 parquet 文件路径
        metadata: 因子元数据（alpha_type, icir, ic_mean, 等）

    Returns:
        注册表文件路径
    """
    registry = load_registry()

    entry = {
        "factor_name": factor_name,
        "parquet_path": os.path.relpath(parquet_path, ROOT_DIR).replace("\\", "/"),
        "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **metadata,
    }

    # 同名覆盖（更新）
    registry["factors"][factor_name] = entry
    registry["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    save_registry(registry)
    return REGISTRY_PATH


def unregister_factor(factor_name: str) -> bool:
    """从注册表中移除因子。"""
    registry = load_registry()
    if factor_name in registry["factors"]:
        del registry["factors"][factor_name]
        registry["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_registry(registry)
        return True
    return False


# ================================================================
# 3. 决策记录
# ================================================================

def log_decision(decision: Dict) -> str:
    """
    将决策记录追加到 decisions_log.jsonl。

    Args:
        decision: 决策记录 dict

    Returns:
        日志文件路径
    """
    # 转换 numpy 类型为 Python 原生类型
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    record = _convert(decision)
    with open(DECISIONS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return DECISIONS_LOG_PATH


def load_decisions() -> List[Dict]:
    """加载所有历史决策记录。"""
    if not os.path.exists(DECISIONS_LOG_PATH):
        return []
    decisions = []
    with open(DECISIONS_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    decisions.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return decisions


# ================================================================
# 4. FactorScreener 类
# ================================================================

class FactorScreener:
    """
    因子筛选智能体

    根据 ICIR、分层回测单调性等指标，对因子进行保留/丢弃决策。
    通过筛选的因子自动注册，供后续策略使用。

    Attributes:
        factor_path: 因子文件路径
        factor_name: 因子名称
        validator: FactorValidator 实例
        rules: 筛选规则 dict
        decision: 决策结果 dict
    """

    def __init__(
        self,
        factor_path: str = None,
        stock_path: str = None,
        rules: Dict = None,
        alpha_type: str = "",
    ):
        """
        Args:
            factor_path: 因子 .parquet 文件路径
            stock_path: 行情数据路径（首次验证时需要）
            rules: 自定义筛选规则（部分或全部），默认使用 DEFAULT_RULES
            alpha_type: 因子类型标签（如 "动量"、"波动率"）
        """
        self.factor_path = factor_path
        self.stock_path = stock_path
        self.alpha_type = alpha_type

        # 合并筛选规则
        self.rules = {**DEFAULT_RULES}
        if rules:
            self.rules.update(rules)

        # 状态
        self.factor_name: str = ""
        self.validator = None  # FactorValidator 实例
        self.ic_result: Dict = {}
        self.gb_result: Dict = {}
        self.decision: Dict = {}

        # 如果提供了 factor_path，提取因子名称
        if factor_path and os.path.exists(factor_path):
            self.factor_name = os.path.splitext(os.path.basename(factor_path))[0]

    @classmethod
    def from_validator(cls, validator, rules: Dict = None, alpha_type: str = ""):
        """
        从已完成的 FactorValidator 实例构造筛选器。

        Args:
            validator: 已完成 run() 的 FactorValidator 实例
            rules: 自定义筛选规则
            alpha_type: 因子类型标签
        """
        screener = cls(
            factor_path=validator.factor_path,
            stock_path=validator.stock_path,
            rules=rules,
            alpha_type=alpha_type,
        )
        screener.validator = validator
        screener.factor_name = validator.factor_name
        screener.ic_result = validator.ic_result
        screener.gb_result = validator.gb_result
        return screener

    def _ensure_validated(self) -> None:
        """确保已完成因子验证（延迟加载）。"""
        if self.validator is not None:
            return

        if not self.factor_path or not os.path.exists(self.factor_path):
            raise FileNotFoundError(f"因子文件不存在: {self.factor_path}")

        # 延迟导入，避免循环依赖
        from factor_validator import FactorValidator

        self.validator = FactorValidator(self.factor_path, self.stock_path)
        self.validator.run(verbose=False)
        self.ic_result = self.validator.ic_result
        self.gb_result = self.validator.gb_result
        self.factor_name = self.validator.factor_name

    def evaluate(self, verbose: bool = True) -> Dict:
        """
        执行因子筛选决策。

        Returns:
            {
                "factor_name": str,
                "factor_path": str,
                "decision": "keep" | "drop",
                "reason": str,
                "score": float,          # 综合评分 0~1
                "ic_analysis": {...},    # ICIR 等关键指标
                "monotonicity": {...},   # 单调性检查结果
                "rules_applied": {...},  # 应用的规则
                "evaluated_at": str,
            }
        """
        self._ensure_validated()

        primary = self.rules["primary_period"]
        ic_key = f"ic_{primary}"
        gb_key = f"group_returns_{primary}"

        # ---- 提取指标 ----
        ic_data = self.ic_result.get(ic_key, {})
        ic_mean = ic_data.get("ic_mean", np.nan)
        ic_std = ic_data.get("ic_std", np.nan)
        icir = ic_data.get("icir", np.nan)
        ic_positive_ratio = ic_data.get("ic_positive_ratio", np.nan)

        gb_data = self.gb_result.get(gb_key, pd.DataFrame())

        # ---- 单调性检查 ----
        is_mono = False
        mono_dir = "none"
        mono_details = {}
        if not gb_data.empty:
            cum_ret = (1 + gb_data).cumprod().dropna(how="all")
            if len(cum_ret) > 0:
                last = cum_ret.iloc[-1]
                is_mono, mono_dir = _check_monotonicity(last)
                mono_details = {
                    "is_monotonic": is_mono,
                    "direction": mono_dir,
                    "cumulative_returns": {f"G{i+1}": round(v, 4) for i, v in enumerate(last.values)},
                }

        # ---- 辅助周期验证 ----
        secondary_checks = {}
        for sp in self.rules.get("secondary_periods", []):
            s_ic = self.ic_result.get(f"ic_{sp}", {})
            s_gb = self.gb_result.get(f"group_returns_{sp}", pd.DataFrame())
            s_mono, s_dir = _check_monotonicity(
                (1 + s_gb).cumprod().dropna(how="all").iloc[-1]
                if not s_gb.empty and len((1 + s_gb).cumprod().dropna(how="all")) > 0
                else pd.Series([0, 0, 0, 0, 0])
            )
            secondary_checks[sp] = {
                "icir": s_ic.get("icir", np.nan),
                "ic_mean": s_ic.get("ic_mean", np.nan),
                "monotonic": s_mono,
                "direction": s_dir,
            }

        # ---- 打分 ----
        score = 0.0
        checks = []

        # 1. ICIR 强度 (权重 50%)
        min_abs_icir = self.rules["min_abs_icir"]
        abs_icir = abs(icir) if not np.isnan(icir) else 0

        if abs_icir >= min_abs_icir * 2:     # 优秀
            score += 0.50
            checks.append(f"ICIR={icir:.4f} (|ICIR|={abs_icir:.4f} >= {min_abs_icir*2:.2f}, 优秀)")
        elif abs_icir >= min_abs_icir:        # 合格
            score += 0.30
            checks.append(f"ICIR={icir:.4f} (|ICIR|={abs_icir:.4f} >= {min_abs_icir:.2f}, 合格)")
        else:                                 # 不达标
            score += 0.05
            checks.append(f"ICIR={icir:.4f} (|ICIR|={abs_icir:.4f} < {min_abs_icir:.2f}, 不达标)")

        # 2. 单调性 (权重 30%)
        if self.rules["require_monotonic"]:
            if is_mono:
                score += 0.30
                checks.append(f"分层回测单调{mono_dir}, 通过")
            else:
                score += 0.0
                checks.append("分层回测非单调, 不通过")
        else:
            score += 0.15  # 不要求单调时给基础分

        # 3. IC 一致性 (权重 20%)
        if self.rules["min_ic_positive_ratio"] is not None:
            if not np.isnan(ic_positive_ratio) and ic_positive_ratio >= self.rules["min_ic_positive_ratio"]:
                score += 0.20
                checks.append(f"IC正值占比={ic_positive_ratio:.2%} >= {self.rules['min_ic_positive_ratio']:.0%}, 通过")
            else:
                score += 0.05
                checks.append(f"IC正值占比={ic_positive_ratio:.2%} < {self.rules['min_ic_positive_ratio']:.0%}, 不通过")
        else:
            score += 0.10  # 不检查时给基础分

        # 4. 辅助周期：对偶验证（增加或扣减）
        aux_consistent = 0
        for sp, sc in secondary_checks.items():
            if not np.isnan(sc["icir"]):
                if abs(sc["icir"]) >= self.rules["min_abs_icir"]:
                    aux_consistent += 1
                elif sc["monotonic"]:
                    aux_consistent += 1
        if aux_consistent >= len(secondary_checks):
            checks.append(f"辅助周期全部验证通过 (+0.05)")
            score += 0.05
        elif aux_consistent >= 1:
            checks.append(f"辅助周期部分验证通过 (无加分)")
        else:
            checks.append(f"辅助周期均未通过 (-0.05)")
            score -= 0.05

        score = max(0.0, min(1.0, score))

        # ---- 综合决策 ----
        # 必须满足: |ICIR| >= min_abs_icir AND (单调 或 不要求单调)
        pass_icir = abs_icir >= min_abs_icir
        pass_mono = is_mono if self.rules["require_monotonic"] else True

        if pass_icir and pass_mono:
            decision = "keep"
            reason = f"通过筛选: |ICIR|={abs_icir:.4f}>={min_abs_icir}"
            if self.rules["require_monotonic"]:
                reason += f", 分层回测单调{mono_dir}"
        elif pass_icir and not pass_mono:
            decision = "drop"
            reason = f"分层回测非单调, 即使 |ICIR|={abs_icir:.4f}>={min_abs_icir} 仍丢弃"
        elif not pass_icir and pass_mono:
            decision = "drop"
            reason = f"|ICIR|={abs_icir:.4f}<{min_abs_icir}, 信号太弱"
        else:
            decision = "drop"
            reason = f"|ICIR|={abs_icir:.4f}<{min_abs_icir} 且分层回测非单调"

        # ---- 组装结果 ----
        self.decision = {
            "factor_name": self.factor_name,
            "factor_path": os.path.relpath(self.factor_path, ROOT_DIR).replace("\\", "/") if self.factor_path else "",
            "alpha_type": self.alpha_type,
            "decision": decision,
            "reason": reason,
            "score": round(score, 4),
            "ic_analysis": {
                "primary_period": primary,
                "ic_mean": round(ic_mean, 6) if not np.isnan(ic_mean) else None,
                "ic_std": round(ic_std, 6) if not np.isnan(ic_std) else None,
                "icir": round(icir, 6) if not np.isnan(icir) else None,
                "ic_positive_ratio": round(ic_positive_ratio, 6) if not np.isnan(ic_positive_ratio) else None,
            },
            "monotonicity": mono_details,
            "secondary_checks": secondary_checks,
            "rules_applied": {
                "min_abs_icir": self.rules["min_abs_icir"],
                "require_monotonic": self.rules["require_monotonic"],
                "min_ic_positive_ratio": self.rules["min_ic_positive_ratio"],
                "primary_period": primary,
            },
            "checks": checks,
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        # 记录决策日志
        log_decision(self.decision)

        if verbose:
            self._print_result()

        return self.decision

    def _print_result(self) -> None:
        """打印筛选结果。"""
        d = self.decision
        symbol = "[KEEP]" if d["decision"] == "keep" else "[DROP]"
        print(f"\n{'='*60}")
        print(f"因子筛选结果: {self.factor_name}")
        print(f"{'='*60}")
        print(f"  决策: {symbol} {d['decision'].upper()}")
        print(f"  评分: {d['score']:.2%}")
        print(f"  原因: {d['reason']}")
        print(f"  ICIR ({d['rules_applied']['primary_period']}): {d['ic_analysis']['icir']}")
        if d.get("monotonicity"):
            m = d["monotonicity"]
            print(f"  单调性: {'单调' + m.get('direction', '') if m.get('is_monotonic') else '非单调'}")
        if d.get("checks"):
            print(f"  逐项检查:")
            for c in d["checks"]:
                print(f"    - {c}")
        print(f"{'='*60}")

    def screen_and_register(self, verbose: bool = True) -> Dict:
        """
        一键筛选 + 注册（如果通过）。

        Returns:
            决策记录，包含 registration 状态
        """
        decision = self.evaluate(verbose=verbose)

        if decision["decision"] == "keep":
            # 构建注册元数据
            ic = decision["ic_analysis"]
            metadata = {
                "alpha_type": self.alpha_type,
                "icir": ic["icir"],
                "ic_mean": ic["ic_mean"],
                "ic_positive_ratio": ic.get("ic_positive_ratio"),
                "score": decision["score"],
            }
            if decision.get("monotonicity"):
                metadata["monotonicity"] = decision["monotonicity"]["direction"]

            reg_path = register_factor(
                self.factor_name,
                self.factor_path,
                metadata,
            )
            decision["registered"] = True
            decision["registry_path"] = reg_path
            if verbose:
                print(f"  => 已注册到: {reg_path}")
        else:
            decision["registered"] = False
            if verbose:
                print(f"  => 未注册（决策为 {decision['decision']}）")

        return decision

    def summary(self) -> str:
        """生成筛选摘要（纯文本）。"""
        if not self.decision:
            return "(尚未执行筛选)"

        d = self.decision
        lines = [
            f"因子筛选报告: {d['factor_name']}",
            "=" * 40,
            f"决策: {d['decision'].upper()} (评分: {d['score']:.2%})",
            f"原因: {d['reason']}",
            "",
            "【IC 分析】",
        ]
        ic = d["ic_analysis"]
        lines.append(f"  主周期 ({d['rules_applied']['primary_period']}):")
        lines.append(f"    ICIR:     {ic['icir']}")
        lines.append(f"    IC 均值:  {ic['ic_mean']}")
        lines.append(f"    IC>0 占比: {ic['ic_positive_ratio']}")

        if d.get("monotonicity"):
            m = d["monotonicity"]
            lines.append(f"\n【单调性】")
            lines.append(f"  单调: {m['is_monotonic']}, 方向: {m['direction']}")
            lines.append(f"  累计收益: {m['cumulative_returns']}")

        lines.append(f"\n【规则】")
        lines.append(f"  min_abs_icir: {d['rules_applied']['min_abs_icir']}")
        lines.append(f"  require_monotonic: {d['rules_applied']['require_monotonic']}")
        lines.append(f"  evaluated_at: {d['evaluated_at']}")

        return "\n".join(lines)

    def save_report(self, path: str = None) -> str:
        """保存筛选报告为 .md 文件。"""
        path = path or os.path.join(FACTOR_DATA_DIR, f"{self.factor_name}_screening.md")
        content = f"# {self.factor_name} 因子筛选报告\n\n"
        content += f"> 评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        content += self.summary()
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path


# ================================================================
# 5. 便捷函数 & 批量筛选
# ================================================================

def screen_factor(factor_path: str, **kwargs) -> Dict:
    """一键筛选因子。"""
    screener = FactorScreener(factor_path, **kwargs)
    return screener.screen_and_register()


def screen_all_factors(
    rules: Dict = None,
    stock_path: str = None,
    verbose: bool = True,
) -> List[Dict]:
    """
    批量筛选 factor_data/ 下所有 .parquet 因子。

    Args:
        rules: 自定义筛选规则
        stock_path: 行情数据路径
        verbose: 是否打印进度

    Returns:
        所有因子的决策记录列表
    """
    parquets = [
        f for f in os.listdir(FACTOR_DATA_DIR)
        if f.endswith(".parquet")
    ]

    if not parquets:
        print("未找到因子 parquet 文件")
        return []

    kept = []
    dropped = []
    all_decisions = []

    for i, pq in enumerate(parquets):
        path = os.path.join(FACTOR_DATA_DIR, pq)
        if verbose:
            print(f"\n[{i+1}/{len(parquets)}] 筛选: {pq}")

        try:
            screener = FactorScreener(path, stock_path=stock_path, rules=rules)
            decision = screener.screen_and_register(verbose=verbose)
            all_decisions.append(decision)

            if decision["decision"] == "keep":
                kept.append(pq)
            else:
                dropped.append(pq)
        except Exception as e:
            print(f"  [错误] {e}")
            all_decisions.append({"factor_path": pq, "decision": "error", "reason": str(e)})

    if verbose:
        print(f"\n{'='*60}")
        print(f"批量筛选完成: {len(parquets)} 个因子")
        print(f"  保留: {len(kept)} — {kept}")
        print(f"  丢弃: {len(dropped)} — {dropped}")
        print(f"  注册表: {REGISTRY_PATH}")
        print(f"{'='*60}")

    return all_decisions


# ================================================================
# 6. 注入 factor_lib.py（注册表加载函数）
# ================================================================

def inject_registry_loader() -> str:
    """
    向 factor_lib.py 文件末尾追加注册表加载函数。
    如果已存在则跳过。

    Returns:
        factor_lib.py 路径
    """
    lib_path = os.path.join(ROOT_DIR, "factor_lib.py")

    with open(lib_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 检查是否已经注入
    if "load_registered_factor" in content:
        return lib_path

    inject_code = textwrap.dedent("""

    # ================================================================
    # 因子注册表支持（由 factor_screener 自动注入）
    # ================================================================

    import json
    import os as _os

    _REGISTRY_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "factor_registry.json")

    def _load_registry():
        if _os.path.exists(_REGISTRY_PATH):
            with open(_REGISTRY_PATH, "r", encoding="utf-8") as _f:
                return json.load(_f)
        return {"factors": {}}

    def list_registered_factors() -> list:
        \"\"\"列出所有已注册的因子名称。\"\"\"
        return list(_load_registry()["factors"].keys())

    def load_registered_factor(factor_name: str) -> pd.DataFrame:
        \"\"\"
        加载已注册因子的 parquet 数据。

        Args:
            factor_name: 因子名称（注册表中的 key）

        Returns:
            DataFrame，列：code, date, value
        \"\"\"
        reg = _load_registry()
        entry = reg["factors"].get(factor_name)
        if entry is None:
            raise KeyError(f"因子 {factor_name!r} 未注册。已注册: {list(reg['factors'].keys())}")
        parquet_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), entry["parquet_path"])
        return pd.read_parquet(parquet_path)

    def get_factor_info(factor_name: str) -> dict:
        \"\"\"获取已注册因子的元数据。\"\"\"
        reg = _load_registry()
        entry = reg["factors"].get(factor_name)
        if entry is None:
            raise KeyError(f"因子 {factor_name!r} 未注册。")
        return entry
    """)

    with open(lib_path, "a", encoding="utf-8") as f:
        f.write(inject_code)

    return lib_path


# ================================================================
# 自测
# ================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="因子筛选智能体")
    parser.add_argument(
        "factor_path",
        nargs="?",
        default=None,
        help="因子 .parquet 文件路径（不传则批量筛选所有）",
    )
    parser.add_argument(
        "--min-icir", type=float, default=None,
        help=f"ICIR 绝对值下限（默认 {DEFAULT_RULES['min_abs_icir']}）"
    )
    parser.add_argument(
        "--no-monotonic", action="store_true",
        help="不要求分层回测单调性"
    )
    parser.add_argument(
        "--register", action="store_true", default=True,
        help="通过筛选后自动注册（默认开启）"
    )
    parser.add_argument(
        "--inject", action="store_true",
        help="向 factor_lib.py 注入注册表加载函数"
    )
    args = parser.parse_args()

    # 注入注册表加载器
    if args.inject:
        path = inject_registry_loader()
        print(f"已向 {path} 注入注册表加载函数")
        sys.exit(0)

    # 构建规则
    rules = {}
    if args.min_icir is not None:
        rules["min_abs_icir"] = args.min_icir
    if args.no_monotonic:
        rules["require_monotonic"] = False

    # 注入注册表加载器（首次运行自动注入）
    inject_registry_loader()

    if args.factor_path is None:
        # 批量筛选
        screen_all_factors(rules=rules)
    else:
        # 单个因子
        if not os.path.exists(args.factor_path):
            print(f"文件不存在: {args.factor_path}")
            print("用法: python factor_screener.py factor_data/xxx.parquet")
            sys.exit(1)

        screener = FactorScreener(args.factor_path, rules=rules)
        if args.register:
            decision = screener.screen_and_register()
        else:
            decision = screener.evaluate()

        # 保存报告
        report_path = screener.save_report()
        print(f"\n筛选报告已保存: {report_path}")
