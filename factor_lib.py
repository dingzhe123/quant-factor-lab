# -*- coding: utf-8 -*-
"""
原子因子库
每个函数只做一件事：输入 Series/DataFrame，输出 Series。
这些函数可以被自由组合形成任意复杂因子。
"""
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import json
import os as _os



# ================================================================
# 第一类：时间序列计算（单只股票，沿时间轴）
# ================================================================

def pct_change(price: pd.Series, period: int) -> pd.Series:
    """N 期收益率（动量）: price / price.shift(period) - 1"""
    return price / price.shift(period) - 1


def log_return(price: pd.Series, period: int) -> pd.Series:
    """N 期对数收益率: log(price / price.shift(period))，时间序列分析更稳定"""
    return np.log(price / price.shift(period))


def rolling_mean(price: pd.Series, period: int) -> pd.Series:
    """N 期移动平均线"""
    return price.rolling(period).mean()


def rolling_std(price: pd.Series, period: int) -> pd.Series:
    """N 期波动率: 日收益率的标准差"""
    return price.pct_change().rolling(period).std()


def ts_sum(price: pd.Series, period: int) -> pd.Series:
    """N 期滚动求和，常用于成交量累计"""
    return price.rolling(period).sum()


def ts_rank(price: pd.Series, period: int) -> pd.Series:
    """N 期滚动排名（百分位），反映当前值在近期中的相对位置"""
    return price.rolling(period).apply(
        lambda x: x.rank(pct=True).iloc[-1], raw=False
    )


# ================================================================
# 第二类：截面处理（多只股票同一时点的比较）
# ================================================================

def zscore(series: pd.Series) -> pd.Series:
    """截面标准化: (x - mean) / std，输出均值=0，标准差=1"""
    return (series - series.mean()) / series.std(ddof=0)


def cross_sectional_rank(series: pd.Series) -> pd.Series:
    """截面百分位排名: 0~1 之间，值越大排名越靠前"""
    return series.rank(pct=True)


def winsorize(series: pd.Series, limits: Tuple[float, float] = (0.01, 0.99)) -> pd.Series:
    """去极值: 将上下尾拉到分位数边界，去除异常值提高稳健性"""
    lo = series.quantile(limits[0])
    hi = series.quantile(limits[1])
    return series.clip(lo, hi)


def neutralize(series: pd.Series, group: pd.Series) -> pd.Series:
    """行业中性化: 因子值减去行业均值，消除行业偏差"""
    return series - series.groupby(group).transform('mean')


# ================================================================
# 第三类：因子合成（多因子组合）
# ================================================================

def composite(factors: List[pd.Series], weights: List[float]) -> pd.Series:
    """
    按权重合成因子: sum(w_i * f_i)
    返回长度与各因子相同的 Series
    """
    result = pd.Series(0.0, index=factors[0].index)
    for f, w in zip(factors, weights):
        result += w * f
    return result


def icir_weight(
    factors: List[pd.Series],
    returns: pd.Series,
    lookback: int,
) -> List[float]:
    """
    动态权重: 按每个因子的 ICIR（信息系数信息比）分配权重

    IC = corr(factor, forward_return)，ICIR = mean(IC) / std(IC)
    对负 ICIR 取绝对值后归一化

    Args:
        factors: 每期截面因子值列表
        returns: 每期截面收益率
        lookback: IC 回溯期数

    Returns:
        归一化后的权重列表
    """
    scores = []
    for f in factors:
        # 对齐 index
        common = f.index.intersection(returns.index)
        if len(common) < lookback:
            scores.append(0.0)
            continue
        f_aligned = f.loc[common]
        r_aligned = returns.loc[common]
        # 滚动 IC
        ic = f_aligned.rolling(lookback).corr(r_aligned)
        icir = ic.mean() / ic.std() if ic.std() > 0 else 0.0
        scores.append(abs(icir))

    total = sum(scores)
    if total == 0:
        return [1.0 / len(factors)] * len(factors)
    return [s / total for s in scores]


# ================================================================
# 第四类：常用因子模板（直接组合好的，方便调用）
# ================================================================

def momentum(price: pd.Series, period: int) -> pd.Series:
    """动量因子 = N 期收益率"""
    return pct_change(price, period)


def volatility(price: pd.Series, period: int) -> pd.Series:
    """波动率因子"""
    return rolling_std(price, period)


def low_vol(price: pd.Series, period: int) -> pd.Series:
    """低波动因子: 波动率越小得分越高"""
    return -rolling_std(price, period)


def value_factor(pe: pd.Series) -> pd.Series:
    """估值因子: 1/PE，PE越低得分越高"""
    return 1 / pe.replace(0, np.nan)


def quality_factor(roe: pd.Series, gross_margin: pd.Series) -> pd.Series:
    """质量因子: zscore(ROE) + zscore(毛利率)"""
    return zscore(roe) + zscore(gross_margin)



# 第五类：盘前竞价类因子（Pre-market Auction）—— 待确认数据接口后启用

# def bidding_ret(open_price: pd.Series, pre_close: pd.Series) -> pd.Series:
#     """竞价涨幅: (开盘价 - 昨收) / 昨收，正值表示高开"""
#     return (open_price - pre_close) / pre_close
#
# def bidding_volume_ratio(bid_volume: pd.Series, volume_ma_5: pd.Series) -> pd.Series:
#     """竞价未匹配量比: 集合竞价量 / 5日均量，衡量隔夜排单强度"""
#     return bid_volume / volume_ma_5.replace(0, np.nan)
#
# def bidding_slope(bid_price_series: pd.Series, minutes: int = 5) -> float:
#     """竞价抢筹斜率: 对竞价最后 N 分钟的价格做线性回归，斜率越大抢筹意愿越强"""
#     x = np.arange(len(bid_price_series))
#     slope, _ = np.polyfit(x, bid_price_series.values.astype(float), 1)
#     return float(slope)


# ================================================================
# 第六类：盘中动态与封板类因子（Intraday & Limit-up）


def pullback_speed(high: pd.Series, period_minutes: int) -> pd.Series:
    """拉升速度: (当前最高价 - N分钟前最高价) / N，衡量盘中拉抬力度"""
    return (high - high.shift(period_minutes)) / period_minutes


def volume_spurt(volume: pd.Series, volume_ma_5: pd.Series) -> pd.Series:
    """拉升量比: 当前分钟量 / 过去5日同时段均量，判断是否带量"""
    return volume / volume_ma_5.replace(0, np.nan)


def first_limit_time(price: pd.Series, limit_price: float) -> int:
    """首次封板时间: 返回距离开盘的 bar 序号，越早越强；-1 = 未封板"""
    hit = price >= limit_price
    if not hit.any():
        return -1
    return int(hit.argmax())


def limit_order_ratio(buy_volume: float, float_shares: float) -> float:
    """封单比例: 封板买单量 / 流通股本，衡量封板力度"""
    if float_shares == 0:
        return 0.0
    return buy_volume / float_shares


def blast_count(price: pd.Series, limit_price: float) -> int:
    """炸板次数: 封板后被砸开的轮回次数（price >= limit → price < limit 记为一次）"""
    at_limit = (price >= limit_price).astype(int)
    return int((at_limit.diff() == -1).sum())


def sector_strength(limit_flags: pd.Series) -> float:
    """板块跟风强度: 同板块涨停家数 / 板块总家数，1=全涨停"""
    if len(limit_flags) == 0:
        return 0.0
    return float(limit_flags.mean())


# ================================================================
# 额外工具：策略辅助


def select_top_n(score: pd.Series, n: int) -> list:
    """按综合得分取前 N 名，返回 index 列表"""
    return score.sort_values(ascending=False).head(n).index.tolist()


def generate_signal(
    score: pd.Series,
    hold_list: list,
    top_n: int,
) -> dict:
    """
    生成调仓信号: {code: 'buy' | 'sell' | 'hold'}
    新入选 → buy，被淘汰 → sell，保留 → hold
    """
    new_pool = set(select_top_n(score, top_n))
    old_pool = set(hold_list)
    signals = {}
    for code in new_pool - old_pool:
        signals[code] = 'buy'
    for code in old_pool - new_pool:
        signals[code] = 'sell'
    for code in old_pool & new_pool:
        signals[code] = 'hold'
    return signals


# ================================================================
# 自测
# ================================================================
if __name__ == '__main__':
    # 模拟数据：5只股票，100个交易日
    dates = pd.date_range('2024-01-01', periods=100)
    codes = ['A', 'B', 'C', 'D', 'E']
    np.random.seed(42)
    price_df = pd.DataFrame(
        np.cumprod(1 + np.random.randn(100, 5) * 0.01, axis=0),
        index=dates,
        columns=codes,
    )

    print('=== 第一类：时间序列 ===')
    mom = pct_change(price_df['A'], 20)
    assert mom.shape[0] == 100, f'pct_change shape fail: {mom.shape}'
    assert mom.iloc[:20].isna().all(), '前20期应为 NaN'
    print(f'  pct_change: shape={mom.shape}, last={mom.iloc[-1]:.4f}')

    lr = log_return(price_df['A'], 5)
    print(f'  log_return: shape={lr.shape}, last={lr.iloc[-1]:.4f}')

    ma = rolling_mean(price_df['A'], 10)
    print(f'  rolling_mean: shape={ma.shape}, last={ma.iloc[-1]:.4f}')

    vol = rolling_std(price_df['A'], 20)
    assert vol.iloc[:20].isna().all(), '前20期应为 NaN'
    assert vol.iloc[21:].notna().all(), '20期后不应全为 NaN'
    print(f'  rolling_std: shape={vol.shape}, last={vol.iloc[-1]:.4f}')

    s = ts_sum(price_df['A'], 5)
    print(f'  ts_sum: shape={s.shape}, last={s.iloc[-1]:.4f}')

    rk = ts_rank(price_df['A'], 20)
    assert rk.dropna().between(0, 1).all(), 'ts_rank 应在 [0,1] 范围'
    print(f'  ts_rank: shape={rk.shape}, last={rk.iloc[-1]:.4f}')

    print('\n=== 第二类：截面处理 ===')
    last_prices = price_df.iloc[-1]  # 最新一天截面
    z = zscore(last_prices)
    assert abs(z.mean()) < 1e-10, f'zscore 均值应为0，实际: {z.mean()}'
    assert abs(z.std(ddof=0) - 1.0) < 1e-10, f'zscore 标准差应为1，实际: {z.std(ddof=0)}'
    print(f'  zscore: mean={z.mean():.2e}, std={z.std(ddof=0):.4f}, vals={z.round(3).tolist()}')

    csr = cross_sectional_rank(last_prices)
    assert csr.between(0, 1).all(), 'cross_sectional_rank 应在 [0,1]'
    print(f'  cross_sectional_rank: {csr.round(4).tolist()}')

    w = winsorize(last_prices, (0.2, 0.8))
    assert w.min() >= last_prices.quantile(0.2), '缩尾下界不对'
    assert w.max() <= last_prices.quantile(0.8), '缩尾上界不对'
    print(f'  winsorize: {w.round(4).tolist()}')

    # 行业中性化
    industry = pd.Series(['金融', '科技', '金融', '消费', '科技'], index=codes)
    n = neutralize(last_prices, industry)
    print(f'  neutralize: {n.round(4).tolist()}')

    print('\n=== 第三类：因子合成 ===')
    f1 = pct_change(price_df['A'], 20).fillna(0)
    f2 = -rolling_std(price_df['A'], 20).fillna(0)
    comp = composite([f1, f2], [0.5, 0.5])
    assert comp.shape[0] == 100, f'composite shape fail: {comp.shape}'
    print(f'  composite: shape={comp.shape}, last={comp.iloc[-1]:.4f}')

    # ICIR 权重
    ret = pct_change(price_df['A'], 1).shift(-1).fillna(0)
    w_icir = icir_weight([f1, f2], ret, 20)
    assert len(w_icir) == 2 and abs(sum(w_icir) - 1.0) < 1e-10
    print(f'  icir_weight: {[round(x, 4) for x in w_icir]}')

    print('\n=== 第四类：因子模板 ===')
    m = momentum(price_df['A'], 20)
    print(f'  momentum: shape={m.shape}')

    v = volatility(price_df['A'], 20)
    print(f'  volatility: shape={v.shape}')

    lv = low_vol(price_df['A'], 20)
    print(f'  low_vol: shape={lv.shape}')

    pe = pd.Series([15.0, 25.0, 8.0, 30.0, 12.0], index=codes)
    vf = value_factor(pe)
    print(f'  value_factor: {vf.round(4).tolist()}')

    roe = pd.Series([0.15, 0.08, 0.22, 0.05, 0.12], index=codes)
    gm = pd.Series([0.40, 0.25, 0.60, 0.18, 0.35], index=codes)
    qf = quality_factor(roe, gm)
    print(f'  quality_factor: {qf.round(4).tolist()}')

    print('\n=== 辅助工具 ===')
    top2 = select_top_n(last_prices, 2)
    print(f'  select_top_n(2): {top2}')

    sig = generate_signal(last_prices, ['A', 'C'], 2)
    print(f'  generate_signal: {sig}')

    # 第五类：盘前竞价 — 待确认数据接口后启用
    # print('\n=== 第五类：盘前竞价 ===')
    # ...

    print('\n=== 第六类：盘中动态与封板 ===')
    highs = pd.Series([10.0, 10.1, 10.3, 10.5, 10.8, 11.0, 11.2, 11.5, 11.8, 12.0])
    ps = pullback_speed(highs, period_minutes=3)
    assert ps.iloc[:3].isna().all(), '前3期应为NaN'
    assert (ps.dropna() >= 0).all(), '拉升速度非负'
    print(f'  pullback_speed: last 3 = {ps.dropna().round(4).tolist()[-3:]}')

    vol_min = pd.Series([100, 120, 150, 200, 180, 160, 140, 130, 170, 190])
    vol_ma5 = pd.Series([80, 100, 130, 180, 160, 150, 130, 120, 160, 170])
    vs = volume_spurt(vol_min, vol_ma5)
    print(f'  volume_spurt: {vs.round(4).tolist()[:5]}...')

    fl = first_limit_time(highs, limit_price=10.9)
    assert fl == 5, f'首次封板应为第5bar，实际: {fl}'
    print(f'  first_limit_time(limit=10.9): bar={fl} (0-indexed)')

    lr = limit_order_ratio(5e6, 1e8)
    assert lr == 0.05
    print(f'  limit_order_ratio: {lr:.4f}')

    # 走势: 10.05封→10.0开→10.05再封→10.0再开→10.05再封→10.0再开  = 3次炸板
    bc_series = pd.Series([10.0, 10.05, 10.05, 10.0, 10.05, 10.0, 10.05, 10.05, 10.0])
    bc = blast_count(bc_series, limit_price=10.05)
    assert bc == 3, f'炸板次数应为3，实际: {bc}'
    print(f'  blast_count: {bc} (封→开轮回)')

    ss = sector_strength(pd.Series([1, 0, 1, 1, 0, 1, 1, 1, 0, 1]))
    assert abs(ss - 0.7) < 1e-10
    print(f'  sector_strength: {ss:.2f} (10只中7只涨停)')

    print('\n全部测试通过。')


# ================================================================
# 因子注册表支持（由 factor_screener 自动注入）

_REGISTRY_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "factor_registry.json")

def _load_registry():
    if _os.path.exists(_REGISTRY_PATH):
        with open(_REGISTRY_PATH, "r", encoding="utf-8") as _f:
            return json.load(_f)
    return {"factors": {}}

def list_registered_factors() -> list:
    """列出所有已注册的因子名称。"""
    return list(_load_registry()["factors"].keys())

def load_registered_factor(factor_name: str) -> pd.DataFrame:
    """
    加载已注册因子的 parquet 数据。

    Args:
        factor_name: 因子名称（注册表中的 key）

    Returns:
        DataFrame，列：code, date, value
    """
    reg = _load_registry()
    entry = reg["factors"].get(factor_name)
    if entry is None:
        raise KeyError(f"因子 {factor_name!r} 未注册。已注册: {list(reg['factors'].keys())}")
    parquet_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), entry["parquet_path"])
    return pd.read_parquet(parquet_path)

def get_factor_info(factor_name: str) -> dict:
    """获取已注册因子的元数据。"""
    reg = _load_registry()
    entry = reg["factors"].get(factor_name)
    if entry is None:
        raise KeyError(f"因子 {factor_name!r} 未注册。")
    return entry
