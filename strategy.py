# -*- coding: utf-8 -*-
"""
策略执行层 (Strategy Executor)
通过 JSON/字典 配置因子，自动生成 on_data 调仓逻辑

连接 adapter_at（数据）← 行情/基本面
     factor_lib（计算）← 因子值 → 合成得分
     order_target_value（执行）← 按目标市值调仓

用法：
  1. 直接修改 STRATEGY_CONFIG 字典，运行本文件回测
  2. 设环境变量 STRATEGY_CONFIG_PATH=配置.json，由 AI 调度器自动注入
"""

import json as _json
import os as _os
import numpy as np
import pandas as pd
import factor_lib as fl
import adapter_at as at

# 因子注册表路径（兼容 AT 平台编译/运行时 __file__ 不存在的情况）
def _get_root_dir() -> str:
    """获取项目根目录，兼容 AT 平台 __file__ 不存在"""
    try:
        return _os.path.dirname(_os.path.abspath(__file__))
    except NameError:
        return _os.getcwd()

_ROOT_DIR = _get_root_dir()
_REGISTRY_PATH = _os.path.join(_ROOT_DIR, "factor_registry.json")


def _normalize_code(code: str) -> str:
    """统一股票代码格式：兼容 AT 平台 (000001.SZSE) 和 parquet (SZSE.000001) 两种格式
    最终统一为 SHSE.600001 / SZSE.000001"""
    code = str(code).strip()
    parts = code.split(".")
    if len(parts) == 2:
        left, right = parts
        # 判断哪边是交易所：左边是数字 → AT 格式 (000001.SZSE)；左边是字母 → parquet 格式 (SZSE.000001)
        if left.isdigit():
            num_part, ex_part = left, right.upper()
        else:
            ex_part, num_part = left.upper(), right
        # 统一交易所前缀
        if ex_part == "SSE":
            ex_part = "SHSE"
        code = f"{ex_part}.{num_part.zfill(6)}"
    return code


def _load_registered_factors() -> dict:
    """加载因子注册表中所有已注册的因子 parquet 数据，返回 {factor_name: DataFrame}"""
    cache = {}
    if not _os.path.exists(_REGISTRY_PATH):
        return cache
    with open(_REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = _json.load(f)
    root = _ROOT_DIR
    for name, entry in registry.get("factors", {}).items():
        pq_path = _os.path.join(root, entry["parquet_path"])
        if _os.path.exists(pq_path):
            df = pd.read_parquet(pq_path)
            # 统一代码格式
            df["code"] = df["code"].apply(_normalize_code)
            # 统一 date 列
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            elif "time" in df.columns:
                df = df.rename(columns={"time": "date"})
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            cache[name] = df
    return cache


# ================================================================
# 策略配置解析器
# ================================================================
class StrategyConfig:
    """读取字典配置，驱动因子计算管线"""

    def __init__(self, config: dict):
        self.name = config.get("name", "多因子策略")
        self.initial_cash = config.get("initial_cash", 1_000_000)
        self.hold_n = config.get("hold_n", 20)
        self.rebalance_freq = config.get("rebalance_freq", 1)
        self.index_code = config.get("index_code", "hs300")
        self.begin_date = config["begin_date"]
        self.end_date = config["end_date"]
        self.factors: list = config["factors"]
        self.composite_cfg = config.get("composite", {"method": "weighted"})

        self._validate()

    def _validate(self):
        if not self.factors:
            raise ValueError("factors 列表不能为空")
        for fc in self.factors:
            if fc["type"] not in ("ts", "external", "registered"):
                raise ValueError(f"不支持的因子类型: {fc['type']}，可选 ts / external / registered")

    # ── 窗口计算 ──
    @property
    def max_window(self) -> int:
        """时间序列因子所需的最大回溯窗口（+10 余量）"""
        w = 0
        for fc in self.factors:
            if fc["type"] == "ts":
                w = max(w, fc.get("params", {}).get("period", 0))
        return max(60, w + 10) if w > 0 else 60

    # ── 权重 ──
    @property
    def weights(self) -> list:
        return [fc["weight"] for fc in self.factors]

    # ── 核心：计算单个因子 ──
    def compute_factor(self, fc: dict, price_df: pd.DataFrame,
                       codes: list, date_str: str,
                       registered_cache: dict = None) -> pd.Series:
        """按单条因子配置计算截面因子值"""
        if fc["type"] == "ts":
            raw = self._calc_ts_factor(fc, price_df)
        elif fc["type"] == "registered":
            raw = self._calc_registered_factor(fc, date_str, registered_cache or {})
        else:
            raw = self._calc_external_factor(fc, codes, date_str)

        raw = raw.dropna()
        steps = fc.get("preprocess", ["winsorize", "zscore"])
        return self._apply_pipeline(raw, steps)

    def _calc_ts_factor(self, fc: dict, price_df: pd.DataFrame) -> pd.Series:
        """时间序列因子：对每列 apply，取最后一行截面"""
        func = getattr(fl, fc["func"])
        params = fc.get("params", {})
        result = price_df.apply(lambda col: func(col, **params))
        return result.iloc[-1]

    def _calc_external_factor(self, fc: dict, codes: list, date_str: str) -> pd.Series:
        """外部因子：从 AT 平台拉取，可叠加 transform"""
        factor_df = at.get_factor_data(codes, fc["factor_name"], date_str)
        raw = factor_df.iloc[:, 0]
        if fc.get("transform"):
            raw = getattr(fl, fc["transform"])(raw)
        return raw

    def _calc_registered_factor(self, fc: dict, date_str: str,
                                registered_cache: dict) -> pd.Series:
        """从注册表加载因子值：按日期取截面"""
        factor_name = fc["factor_name"]
        df = registered_cache.get(factor_name)
        if df is None:
            return pd.Series(dtype=float)

        # 将 date_str 转为 normalized datetime
        target_date = pd.Timestamp(date_str).normalize()

        # 取该日期的截面数据
        cross = df[df["date"] == target_date]
        if cross.empty:
            return pd.Series(dtype=float)

        return cross.set_index("code")["value"]

    def _apply_pipeline(self, series: pd.Series, steps: list) -> pd.Series:
        """按顺序执行预处理步骤"""
        for step in steps:
            series = getattr(fl, step)(series)
        return series

    # ── 合成 → 最终得分 ──
    def compute_score(self, factor_values: list, weights: list) -> pd.Series:
        """合成因子 → 截面排名 → 最终得分 [0, 1]"""
        common = factor_values[0].index
        for fv in factor_values[1:]:
            common = common.intersection(fv.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        aligned = [fv.loc[common] for fv in factor_values]
        total_w = sum(weights)
        norm_weights = [w / total_w for w in weights]
        raw = fl.composite(aligned, norm_weights)
        return fl.cross_sectional_rank(raw)

    # ── 调仓信号 → 目标权重 ──
    def generate_orders(self, score: pd.Series, hold_list: list,
                        codes: list) -> dict:
        """返回 {code: target_percent}，不在信号中的 code 不调仓"""
        signals = fl.generate_signal(score, hold_list, self.hold_n)
        weight = 1.0 / self.hold_n
        orders = {}
        for code, action in signals.items():
            if action == "buy":
                orders[code] = weight
            elif action == "sell":
                orders[code] = 0.0
        return orders


# ================================================================
# ▼▼▼ 因子配置（JSON）—— 修改此字典即可切换策略 ▼▼▼
# ================================================================
STRATEGY_CONFIG = {
    "name": "多因子_AI智能体生成",
    "initial_cash": 10_000_000,
    "hold_n": 20,
    "rebalance_freq": 20,         # 月频调仓
    "index_code": "hs300",
    "begin_date": "2022-01-01",
    "end_date": "2025-12-31",

    "factors": [
        # 以下为示例：AI 智能体生成并通过筛选的因子
        # 实际运行时，请确保 factor_registry.json 中有对应名称的因子
        # {
        #     "name": "动量因子",
        #     "type": "registered",
        #     "factor_name": "二十日动量",   # 必须与注册表中的名称一致
        #     "weight": 0.40,
        #     "preprocess": ["winsorize", "zscore"],
        # },
        # {
        #     "name": "反转因子",
        #     "type": "registered",
        #     "factor_name": "短期反转因子",
        #     "weight": 0.30,
        #     "preprocess": ["winsorize", "zscore"],
        # },
        # {
        #     "name": "波动率因子",
        #     "type": "registered",
        #     "factor_name": "历史波动率",
        #     "weight": 0.30,
        #     "preprocess": ["winsorize", "zscore"],
        # },

        # ↓ 兜底：内置因子（当注册表为空时使用）
        {
            "name": "动量",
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
            "weight": 0.30,
            "preprocess": ["winsorize", "zscore"],
        },
        {
            "name": "反转",
            "type": "ts",
            "func": "low_vol",           # 低波替代，实际应为负动量
            "params": {"period": 20},
            "weight": 0.30,
            "preprocess": ["winsorize", "zscore"],
        },
    ],

    "composite": {
        "method": "weighted",       # "weighted" 固定权重 / "icir" 动态 ICIR
    },
}
# ▲▲▲ 配置结束 ▲▲▲

# AI 调度器注入：若设置环境变量则覆盖默认配置
_config_path = _os.environ.get("STRATEGY_CONFIG_PATH", "")
if _config_path and _os.path.exists(_config_path):
    with open(_config_path, "r", encoding="utf-8") as _f:
        STRATEGY_CONFIG = _json.load(_f)


# ================================================================
# 自动构建注册表因子配置
# ================================================================

def build_registered_factor_config(equal_weight: bool = True) -> list:
    """
    从 factor_registry.json 自动构建注册表因子配置列表。
    每个注册因子占等权 or ICIR 评分为权重。

    Args:
        equal_weight: True=等权, False=按 ICIR 评分分配权重

    Returns:
        因子配置列表，可直接放入 STRATEGY_CONFIG["factors"]
    """
    if not _os.path.exists(_REGISTRY_PATH):
        return []

    with open(_REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = _json.load(f)

    factors = registry.get("factors", {})
    if not factors:
        return []

    factor_configs = []
    for name, entry in factors.items():
        factor_configs.append({
            "name": entry.get("alpha_type", name),
            "type": "registered",
            "factor_name": name,
            "weight": 1.0,  # 后面统一算
            "preprocess": ["winsorize", "zscore"],
        })

    if equal_weight:
        w = 1.0 / len(factor_configs) if factor_configs else 0
        for fc in factor_configs:
            fc["weight"] = round(w, 4)
    else:
        # 按 |ICIR| 的 softmax 分配权重
        icirs = []
        for name, entry in factors.items():
            icir = abs(entry.get("icir", 0))
            icirs.append(icir)
        total = sum(icirs) or 1.0
        for fc, val in zip(factor_configs, icirs):
            fc["weight"] = round(val / total, 4)

    return factor_configs


# ================================================================
# 策略入口（AT 平台回调）
# ================================================================

# 自动加载注册表因子：如果注册表非空，优先使用注册表因子
_registered_factors = build_registered_factor_config()
if _registered_factors:
    STRATEGY_CONFIG["factors"] = _registered_factors
    STRATEGY_CONFIG["name"] = f"多因子_AI智能体生成_{len(_registered_factors)}因子"
    print(f"[config] 从注册表加载了 {len(_registered_factors)} 个因子: "
          f"{[f['factor_name'] for f in _registered_factors]}")

_cfg = StrategyConfig(STRATEGY_CONFIG)


def init(context):
    at.setup_backtest(_cfg.initial_cash)
    context.win = _cfg.max_window
    context.day_count = 0
    # 预加载注册表因子数据
    context.registered_cache = _load_registered_factors()
    if context.registered_cache:
        names = list(context.registered_cache.keys())
        print(f"[init] 已加载 {len(names)} 个注册因子: {names}")
    # 构建代码映射：AT 平台格式 (000001.SZSE) ↔ 标准化格式 (SZSE.000001)
    context._at_to_norm = {c: _normalize_code(c) for c in context.target_list}
    context._norm_to_at = {v: k for k, v in context._at_to_norm.items()}
    context._norm_codes = list(context._norm_to_at.keys())


def on_data(context):
    # ── 0. 调仓频率控制 ──
    context.day_count += 1
    if context.day_count % _cfg.rebalance_freq != 0:
        return

    # ── 1. 获取行情 ──
    price_df = at.get_reg_price(context, length=context.win, fill_up=False)
    if price_df.isna().all(axis=None):
        return

    # 将 AT 平台代码格式转为标准化格式
    price_df.columns = [_normalize_code(c) for c in price_df.columns]
    norm_codes = context._norm_codes
    date_str = str(price_df.index[-1].date())   # 当前 bar 日期

    # ── 2. 计算因子 ──
    factor_values = []
    factor_weights = []
    for fc in _cfg.factors:
        try:
            fv = _cfg.compute_factor(fc, price_df, norm_codes, date_str,
                                     registered_cache=context.registered_cache)
            if not fv.empty:
                factor_values.append(fv)
                factor_weights.append(fc["weight"])
        except Exception:
            continue

    if not factor_values:
        return

    # ── 3. 合成得分 ──
    score = _cfg.compute_score(factor_values, factor_weights)
    if score.empty:
        return

    # ── 4. 获取当前持仓（转为标准化代码）──
    hold_list_at = at.get_hold_list(context)
    hold_list = [context._at_to_norm.get(c, c) for c in hold_list_at]

    # ── 5. 生成调仓指令 ──
    orders = _cfg.generate_orders(score, hold_list, norm_codes)

    # ── 6. 执行下单（转回 AT 平台代码格式）──
    total_asset = at.get_total_asset(context)
    for code, target_pct in orders.items():
        at_code = context._norm_to_at.get(code, code)
        at.order_value(context, at_code, target_pct * total_asset)


# ================================================================
# 执行
# ================================================================
if __name__ == "__main__":
    stock_list = at.get_stock_list(_cfg.index_code, _cfg.begin_date)

    strategy_id = at.run_strategy_backtest(None, {
        "strategy_name": _cfg.name,
        "target_list": stock_list,
        "begin_date": _cfg.begin_date,
        "end_date": _cfg.end_date,
    })

    if strategy_id:
        perf = at.get_performance_report(strategy_id)
        result = {
            "strategy_id": strategy_id,
            "performance": perf,
            "config": STRATEGY_CONFIG,
        }
        # ai_scheduler 通过解析此行获取结果
        print("AI_RESULT:" + _json.dumps(result, ensure_ascii=False, default=str))
