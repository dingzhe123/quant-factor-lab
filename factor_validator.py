# -*- coding: utf-8 -*-
"""
因子验证模块 (Factor Validator)

对生成的因子数据进行有效性测试：
 - IC（信息系数）分析：每期截面因子值与未来收益的相关性
 - ICIR（信息比率）：IC均值/IC标准差，衡量因子稳定性
 - 分层回测：按因子值分5组，检验每组收益的单调性

用法：
    from factor_validator import FactorValidator

    fv = FactorValidator("factor_data/momentum.parquet")
    result = fv.run()
    print(result.summary())

环境依赖：matplotlib（用于绘图）、pandas、numpy
"""

import os
import re
import sys
import warnings
from datetime import datetime
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd

# matplotlib 延迟导入（绘图时才需要）
try:
    import matplotlib
    matplotlib.use("Agg")  # 非交互后端，适合脚本/服务器
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STOCK_DATA_DIR = os.path.join(ROOT_DIR, "stock_data")
FACTOR_DATA_DIR = os.path.join(ROOT_DIR, "factor_data")


# ================================================================
# 1. 数据准备
# ================================================================

def _normalize_code(code: str) -> str:
    """统一股票代码格式：SSE.xxx → SHSE.xxx，SZSE.xxx 保持不变"""
    code = str(code).strip()
    # SSE → SHSE（上海交易所统一前缀）
    if code.startswith("SSE."):
        code = code.replace("SSE.", "SHSE.", 1)
    # 补零到6位（如 SHSE.1 → SHSE.000001）
    parts = code.split(".")
    if len(parts) == 2 and parts[1].isdigit():
        parts[1] = parts[1].zfill(6)
        code = f"{parts[0]}.{parts[1]}"
    return code


def _normalize_date(ds) -> pd.Timestamp:
    """将日期统一为 pandas Timestamp（去除时分秒）"""
    ts = pd.Timestamp(ds)
    return ts.normalize()  # 归零到 00:00:00


def load_stock_data(path: str = None) -> pd.DataFrame:
    """
    加载原始行情数据。

    Returns:
        DataFrame，列：code, date, close, open, high, low, volume, amount
    """
    path = path or os.path.join(STOCK_DATA_DIR, "stk_daily.parquet")
    df = pd.read_parquet(path)

    # 统一列名
    df = df.rename(columns={"time": "date"})

    # 统一日期格式（去掉时分秒）
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # 统一代码格式
    df["code"] = df["code"].apply(_normalize_code)

    # 按代码+日期排序
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    return df


def load_factor_data(path: str) -> pd.DataFrame:
    """
    加载因子数据并标准化格式。

    Returns:
        DataFrame，列：code, date, value
    """
    df = pd.read_parquet(path)

    # 统一列名：date/time → date
    df = df.rename(columns={"time": "date"})

    # 统一日期格式
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    # 统一代码格式
    df["code"] = df["code"].apply(_normalize_code)

    # 去重、去空
    df = df.dropna(subset=["code", "date", "value"])
    df = df.drop_duplicates(subset=["code", "date"], keep="last")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    return df


def prepare_data(
    factor_path: str,
    stock_path: str = None,
) -> Tuple[pd.DataFrame, str]:
    """
    加载并合并因子数据与行情数据，计算未来收益率。

    Args:
        factor_path: 因子 .parquet 文件路径
        stock_path: 行情数据路径，默认 stock_data/stk_daily.parquet

    Returns:
        (merged_df, factor_name)
        merged_df 列：code, date, value, close, fwd_ret_1d, fwd_ret_5d, fwd_ret_10d
    """
    # 加载
    stock = load_stock_data(stock_path)
    factor = load_factor_data(factor_path)

    # 提取因子名称
    factor_name = os.path.splitext(os.path.basename(factor_path))[0]

    # 合并：stock 左连接 factor（保留有行情但无因子的日期为 NaN）
    merged = stock.merge(
        factor[["code", "date", "value"]],
        on=["code", "date"],
        how="left",
    )

    # 计算未来收益率（按每只股票分组）
    merged = merged.sort_values(["code", "date"])

    for period, col in [(1, "fwd_ret_1d"), (5, "fwd_ret_5d"), (10, "fwd_ret_10d")]:
        merged[col] = merged.groupby("code")["close"].transform(
            lambda x: x.shift(-period) / x - 1
        )

    # 只保留有因子值的行
    merged = merged.dropna(subset=["value"]).reset_index(drop=True)

    return merged, factor_name


# ================================================================
# 2. IC 分析
# ================================================================

def run_ic_analysis(
    df: pd.DataFrame,
    periods: List[int] = None,
) -> Dict:
    """
    对每个未来收益周期计算 IC 和 ICIR。

    IC_t = corr(factor_value_t, forward_return_t)  每期截面
    ICIR = mean(IC) / std(IC)

    Args:
        df: prepare_data 返回的 DataFrame
        periods: 收益率周期列表，默认 [1, 5, 10]

    Returns:
        {
            "ic_1d": {"ic_series": Series, "ic_mean": float, "ic_std": float, "icir": float, "ic_positive_ratio": float},
            "ic_5d": {...},
            "ic_10d": {...},
        }
    """
    periods = periods or [1, 5, 10]
    result = {}

    for p in periods:
        col = f"fwd_ret_{p}d"
        if col not in df.columns:
            continue

        # 计算每期截面 IC：corr(value, forward_return)
        ic_series = df.groupby("date").apply(
            lambda g: g["value"].corr(g[col]) if len(g) >= 10 else np.nan
        ).dropna()

        if len(ic_series) == 0:
            result[f"ic_{p}d"] = {
                "ic_series": ic_series,
                "ic_mean": np.nan,
                "ic_std": np.nan,
                "icir": np.nan,
                "ic_positive_ratio": np.nan,
            }
            continue

        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        icir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_positive_ratio = (ic_series > 0).mean()

        result[f"ic_{p}d"] = {
            "ic_series": ic_series,
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": icir,
            "ic_positive_ratio": ic_positive_ratio,
        }

    return result


# ================================================================
# 3. 分层回测
# ================================================================

def run_grouped_backtest(
    df: pd.DataFrame,
    n_groups: int = 5,
    periods: List[int] = None,
) -> Dict:
    """
    按因子值分 N 组，计算各组等权未来收益。

    Args:
        df: prepare_data 返回的 DataFrame
        n_groups: 分组数，默认 5
        periods: 收益率周期列表，默认 [1, 5, 10]

    Returns:
        {
            "group_returns_1d": DataFrame(index=date, columns=group1..groupN),
            "group_returns_5d": ...,
            "group_returns_10d": ...,
        }
    """
    periods = periods or [1, 5, 10]
    result = {}

    for p in periods:
        col = f"fwd_ret_{p}d"
        if col not in df.columns:
            continue

        # 每期按 value 分 n_groups 组
        def _group_mean(g):
            if len(g) < n_groups:
                return pd.Series({f"G{i+1}": np.nan for i in range(n_groups)})
            g = g.copy()
            g["group"] = pd.qcut(g["value"], n_groups, labels=False, duplicates="drop") + 1
            return g.groupby("group")[col].mean()

        group_returns = df.groupby("date").apply(_group_mean)

        # 重命名整数列名为 G1, G2, ...
        rename_map = {}
        for c in group_returns.columns:
            try:
                g_num = int(c)
                if 1 <= g_num <= n_groups:
                    rename_map[c] = f"G{g_num}"
            except (ValueError, TypeError):
                pass
        if rename_map:
            group_returns = group_returns.rename(columns=rename_map)

        # 确保所有 G1..GN 列都存在
        for i in range(1, n_groups + 1):
            if f"G{i}" not in group_returns.columns:
                group_returns[f"G{i}"] = np.nan
        group_returns = group_returns[[f"G{i}" for i in range(1, n_groups + 1)]]

        result[f"group_returns_{p}d"] = group_returns

    return result


# ================================================================
# 4. 可视化
# ================================================================

def plot_ic_series(
    ic_result: Dict,
    factor_name: str,
    save_path: str = None,
) -> Optional[str]:
    """
    绘制 IC 序列图。

    Args:
        ic_result: run_ic_analysis 返回的结果
        factor_name: 因子名称
        save_path: 保存路径，默认 factor_data/{factor_name}_ic.png

    Returns:
        保存的文件路径，失败返回 None
    """
    if not _HAS_MPL:
        print("[警告] matplotlib 未安装，跳过绘图")
        return None

    save_path = save_path or os.path.join(
        FACTOR_DATA_DIR, f"{factor_name}_ic.png"
    )

    periods = []
    for key in sorted(ic_result.keys()):
        ic = ic_result[key]
        if len(ic.get("ic_series", [])) > 0:
            periods.append((key, ic))

    if not periods:
        return None

    fig, axes = plt.subplots(len(periods), 1, figsize=(14, 4 * len(periods)))
    if len(periods) == 1:
        axes = [axes]

    for ax, (label, ic) in zip(axes, periods):
        series = ic["ic_series"]
        ax.plot(series.index, series.values, color="#2c7fb8", linewidth=0.6, alpha=0.8)
        ax.axhline(y=ic["ic_mean"], color="#d7191c", linestyle="--", linewidth=1.2,
                   label=f"Mean IC={ic['ic_mean']:.4f}")
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

        # 滚动均值
        rolling_mean = series.rolling(20, min_periods=5).mean()
        ax.plot(rolling_mean.index, rolling_mean.values, color="#fdae61", linewidth=1.5,
                label=f"20-period Rolling Mean | ICIR={ic['icir']:.4f}")

        ax.set_title(f"{factor_name} — {label.replace('ic_', 'IC ').replace('d', '-Day')}", fontsize=12)
        ax.set_ylabel("IC", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    ax.set_xlabel("Date", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_grouped_backtest(
    gb_result: Dict,
    factor_name: str,
    save_path: str = None,
) -> Optional[str]:
    """
    绘制分层回测累计收益图。

    Args:
        gb_result: run_grouped_backtest 返回的结果
        factor_name: 因子名称
        save_path: 保存路径，默认 factor_data/{factor_name}_grouped.png

    Returns:
        保存的文件路径，失败返回 None
    """
    if not _HAS_MPL:
        print("[警告] matplotlib 未安装，跳过绘图")
        return None

    save_path = save_path or os.path.join(
        FACTOR_DATA_DIR, f"{factor_name}_grouped.png"
    )

    periods = []
    for key in sorted(gb_result.keys()):
        gr = gb_result[key]
        if not gr.empty and gr.dropna(how="all").shape[0] > 0:
            periods.append((key, gr))

    if not periods:
        return None

    colors = ["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"]
    n_groups = periods[0][1].shape[1] if periods else 5

    fig, axes = plt.subplots(len(periods), 1, figsize=(14, 5 * len(periods)))
    if len(periods) == 1:
        axes = [axes]

    for ax, (label, gr) in zip(axes, periods):
        cum_ret = (1 + gr).cumprod()
        for i in range(min(n_groups, len(colors))):
            col = f"G{i+1}"
            if col in cum_ret.columns:
                ax.plot(cum_ret.index, cum_ret[col].values,
                        color=colors[i], linewidth=1.2,
                        label=f"{col} (Low → High)" if i == 0 or i == n_groups - 1 else col,
                        alpha=0.6 if 1 <= i <= n_groups - 2 else 1.0)

        # 多空组合
        if f"G{n_groups}" in gr.columns and "G1" in gr.columns:
            long_short = (1 + (gr[f"G{n_groups}"] - gr["G1"])).cumprod()
            ax.plot(long_short.index, long_short.values, color="black", linewidth=1.8,
                    linestyle="--", label=f"Long-Short (G{n_groups}-G1)")

        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f'{y:.2f}x'))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())

        ax.set_title(f"{factor_name} — {label.replace('group_returns_', 'Grouped ').replace('d', '-Day')} (Log Scale)",
                     fontsize=12)
        ax.set_ylabel("Cumulative Return", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.3, which='both')
        ax.axhline(y=1.0, color='gray', linewidth=0.5, linestyle=':', alpha=0.5)

    ax.set_xlabel("Date", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return save_path


# ================================================================
# 5. FactorValidator 类
# ================================================================

class FactorValidator:
    """
    因子验证智能体

    加载因子数据，执行 IC 分析 + 分层回测，生成可视化图表。

    Attributes:
        factor_path: 因子 .parquet 文件路径
        factor_name: 因子名称
        data: 合并后的 DataFrame
        ic_result: IC 分析结果
        gb_result: 分层回测结果
        ic_plot: IC 序列图路径
        gb_plot: 分层回测图路径
    """

    def __init__(self, factor_path: str, stock_path: str = None):
        """
        Args:
            factor_path: 因子 .parquet 文件路径
            stock_path: 行情数据路径，默认 stock_data/stk_daily.parquet
        """
        self.factor_path = factor_path
        self.stock_path = stock_path or os.path.join(STOCK_DATA_DIR, "stk_daily.parquet")

        if not os.path.exists(self.factor_path):
            raise FileNotFoundError(f"因子文件不存在: {self.factor_path}")
        if not os.path.exists(self.stock_path):
            raise FileNotFoundError(f"行情数据不存在: {self.stock_path}")

        self.factor_name = os.path.splitext(os.path.basename(factor_path))[0]
        self.data: Optional[pd.DataFrame] = None
        self.ic_result: Dict = {}
        self.gb_result: Dict = {}
        self.ic_plot: Optional[str] = None
        self.gb_plot: Optional[str] = None

    def run(self, periods: List[int] = None, n_groups: int = 5, verbose: bool = True) -> "FactorValidator":
        """
        执行完整的因子验证流程。

        Args:
            periods: 收益率周期，默认 [1, 5, 10]
            n_groups: 分层回测分组数，默认 5
            verbose: 是否打印进度

        Returns:
            self（链式调用）
        """
        periods = periods or [1, 5, 10]

        if verbose:
            print(f"{'='*60}")
            print(f"因子验证智能体启动")
            print(f"因子文件: {self.factor_path}")
            print(f"因子名称: {self.factor_name}")
            print(f"{'='*60}\n")

        # Step 1: 数据准备
        if verbose:
            print("Step 1/4: 加载并合并数据...")
        self.data, _ = prepare_data(self.factor_path, self.stock_path)
        if verbose:
            print(f"  合并后数据: {self.data.shape[0]} 行, {self.data['code'].nunique()} 只股票")
            print(f"  日期范围: {self.data['date'].min().date()} ~ {self.data['date'].max().date()}")

        # Step 2: IC 分析
        if verbose:
            print("Step 2/4: 执行 IC 分析...")
        self.ic_result = run_ic_analysis(self.data, periods)
        if verbose:
            for key, ic in sorted(self.ic_result.items()):
                print(f"  {key}: IC_mean={ic['ic_mean']:.4f}, ICIR={ic['icir']:.4f}, "
                      f"PositiveRatio={ic['ic_positive_ratio']:.2%}")

        # Step 3: 分层回测
        if verbose:
            print("Step 3/4: 执行分层回测...")
        self.gb_result = run_grouped_backtest(self.data, n_groups, periods)
        if verbose:
            for key, gr in sorted(self.gb_result.items()):
                if not gr.empty:
                    cum_ret = (1 + gr).cumprod().dropna(how="all")
                    if len(cum_ret) > 0:
                        last = cum_ret.iloc[-1]
                        increasing = all(last.iloc[i] <= last.iloc[i+1] for i in range(len(last)-1))
                        decreasing = all(last.iloc[i] >= last.iloc[i+1] for i in range(len(last)-1))
                        if increasing:
                            mono = "单调递增"
                        elif decreasing:
                            mono = "单调递减"
                        else:
                            mono = "非单调"
                        print(f"  {key}: 累计收益 { (last.values * 100).round(2).tolist() }%, {mono}")

        # Step 4: 可视化
        if verbose:
            print("Step 4/4: 生成图表...")
        self.ic_plot = plot_ic_series(self.ic_result, self.factor_name)
        self.gb_plot = plot_grouped_backtest(self.gb_result, self.factor_name)

        if verbose:
            print(f"\n{'='*60}")
            print("验证完成")
            if self.ic_plot:
                print(f"  IC 序列图: {self.ic_plot}")
            if self.gb_plot:
                print(f"  分层回测图: {self.gb_plot}")
            summary = self.summary()
            print()
            print(summary)
            print(f"{'='*60}")

        return self

    def summary(self) -> str:
        """生成因子验证摘要（纯文本）。"""
        lines = [f"因子验证报告: {self.factor_name}", "=" * 40, ""]

        # IC 分析
        lines.append("【IC 分析】")
        for key, ic in sorted(self.ic_result.items()):
            label = key.replace("ic_", "IC ").replace("d", "-Day")
            lines.append(f"  {label}:")
            lines.append(f"    IC 均值:  {ic['ic_mean']:.4f}")
            lines.append(f"    IC 标准差: {ic['ic_std']:.4f}")
            lines.append(f"    ICIR:     {ic['icir']:.4f}")
            lines.append(f"    IC>0 占比: {ic['ic_positive_ratio']:.2%}")
            lines.append("")

        # 分层回测
        lines.append("【分层回测累计收益】")
        for key, gr in sorted(self.gb_result.items()):
            label = key.replace("group_returns_", "").replace("d", "-Day")
            if gr.empty:
                lines.append(f"  {label}: 无数据")
                continue
            cum_ret = (1 + gr).cumprod().dropna(how="all")
            if len(cum_ret) > 0:
                last = cum_ret.iloc[-1]
                vals = ", ".join([f"{v:.2%}" for v in last.values])
                lines.append(f"  {label}: [{vals}]")
                if last.iloc[-1] > last.iloc[0]:
                    lines.append(f"    多头超额: {last.iloc[-1] - last.iloc[0]:.2%}")

        return "\n".join(lines)

    def save_report(self, path: str = None) -> str:
        """保存验证报告为 .md 文件。"""
        path = path or os.path.join(
            FACTOR_DATA_DIR, f"{self.factor_name}_validation.md"
        )
        content = f"# {self.factor_name} 因子验证报告\n\n"
        content += f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        content += self.summary()
        content += "\n\n## 图表\n\n"
        if self.ic_plot:
            content += f"![IC序列]({os.path.basename(self.ic_plot)})\n\n"
        if self.gb_plot:
            content += f"![分层回测]({os.path.basename(self.gb_plot)})\n\n"

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

        return path


# ================================================================
# 6. 便捷函数
# ================================================================

def validate_factor(factor_path: str, **kwargs) -> FactorValidator:
    """一键验证因子（便捷函数）。"""
    fv = FactorValidator(factor_path, **kwargs)
    return fv.run()


# ================================================================
# 自测
# ================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="因子验证智能体")
    parser.add_argument(
        "factor_path",
        nargs="?",
        default=None,
        help="因子 .parquet 文件路径",
    )
    parser.add_argument(
        "--periods", type=int, nargs="+", default=[1, 5, 10],
        help="收益率周期（天），默认 1 5 10"
    )
    parser.add_argument(
        "--groups", type=int, default=5,
        help="分层回测分组数，默认 5"
    )
    args = parser.parse_args()

    # 自动查找最新的 factor parquet 文件
    if args.factor_path is None:
        parquets = sorted(
            [f for f in os.listdir(FACTOR_DATA_DIR) if f.endswith(".parquet")],
            key=lambda f: os.path.getmtime(os.path.join(FACTOR_DATA_DIR, f)),
            reverse=True,
        )
        if not parquets:
            print("未找到因子 parquet 文件，请手动指定路径。")
            print("用法: python factor_validator.py factor_data/xxx.parquet")
            sys.exit(1)
        args.factor_path = os.path.join(FACTOR_DATA_DIR, parquets[0])
        print(f"自动选择最新因子文件: {args.factor_path}\n")

    fv = FactorValidator(args.factor_path)
    fv.run(periods=args.periods, n_groups=args.groups)

    # 保存报告
    report_path = fv.save_report()
    print(f"\n验证报告已保存: {report_path}")
