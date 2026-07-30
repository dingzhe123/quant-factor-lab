# -*- coding: utf-8 -*-
"""
AT 平台适配层 (Platform Adapter)

把 AT 平台 (atrader) 的接口封装成统一函数，上层代码不直接依赖 atrader。
换平台时只需重写本文件的 5 个函数，上层策略代码无需改动。
"""
from typing import Optional, Union
import pandas as pd
import numpy as np

# ── 所有 atrader 依赖集中在此 import ──
from atrader import *  # noqa: F403


# ================================================================
# 1. 获取指数成分股列表
# ================================================================

def get_stock_list(index_code: str, date: str) -> list[str]:
    """
    获取指数成分股代码列表

    Args:
        index_code: 指数代码，如 'hs300', 'zz500', 'sz50'
        date: 日期，格式 'YYYY-MM-DD'

    Returns:
        股票代码列表 list[str]
    """
    df = get_code_list(index_code, date=date)
    return df['code'].tolist()


# ================================================================
# 2. 获取多只股票的日线行情
# ================================================================

def get_price_data(
    codes: list[str],
    start: str,
    end: str,
    frequency: str = 'day',
    fre_num: int = 1,
    fq: int = 1,
) -> pd.DataFrame:
    """
    获取多只股票的日线行情，返回标准 pivot 格式

    Args:
        codes: 股票代码列表
        start: 开始日期 'YYYY-MM-DD'
        end: 结束日期 'YYYY-MM-DD'
        frequency: K线频率 'day' / 'min' / 'week' / 'month'
        fre_num: 频率倍数，日线周线月线只支持 1
        fq: 复权类型，1=前复权，0=不复权

    Returns:
        pivot DataFrame:
            index=time (datetime64), columns=code (str), values=close (float)
    """
    raw = get_kdata(
        target_list=codes,
        frequency=frequency,
        fre_num=fre_num,
        begin_date=start,
        end_date=end,
        fq=fq,
        df=True,          # 返回单一 DataFrame
        fill_up=False,
        sort_by_date=True,
    )
    return _to_pivot(raw, values='close')


def _to_pivot(raw: pd.DataFrame, values: str = 'close') -> pd.DataFrame:
    """将 atrader K 线 DataFrame 转为 pivot 格式：index=time, columns=code, values=指定列"""
    return raw.pivot(index='time', columns='code', values=values)


# ================================================================
# 3. 获取因子数据
# ================================================================

def get_factor_data(
    codes: list[str],
    factor_name: Union[str, list[str]],
    date: str,
) -> pd.DataFrame:
    """
    获取某一天因子的数据

    Args:
        codes: 股票代码列表
        factor_name: 因子名称 (str) 或多个因子名 (list[str])
        date: 日期 'YYYY-MM-DD'

    Returns:
        DataFrame: index=code (str), columns=因子名, values=因子值
    """
    if isinstance(factor_name, str):
        factor_list = [factor_name]
    else:
        factor_list = factor_name

    raw = get_factor_by_day(factor_list, codes, date)
    # raw 格式: columns = ['code', factor1, factor2, ...]
    # 统一 code 为小写（get_factor_by_day 返回大写，与 get_code_list / get_kdata 不一致）
    raw['code'] = raw['code'].str.lower()
    return raw.set_index('code')


# ================================================================
# 4. 运行策略回测
# ================================================================

def run_strategy_backtest(
    strategy_func,
    params: dict,
) -> Optional[str]:
    """
    运行策略回测

    Args:
        strategy_func: 策略模块（包含 init 和 on_data 函数的模块）
                       在 __main__ 中调用时可传 None
        params: 回测参数字典，支持的键：
            - strategy_name (str): 策略名称
            - target_list (list[str]): 标的列表
            - begin_date (str): 回测开始日期 'YYYY-MM-DD'
            - end_date (str): 回测结束日期 'YYYY-MM-DD'
            - frequency (str): 策略频率，默认 'day'
            - fre_num (int): 频率倍数，默认 1
            - fq (int): 复权类型，默认 1
            - file_path (str): 策略文件路径，默认 '.' (当前工作目录)

    Returns:
        strategy_id 或 None
    """
    file_path = params.get('file_path', '.')
    strategy_name = params['strategy_name']
    target_list = params['target_list']
    begin_date = params['begin_date']
    end_date = params['end_date']

    frequency = params.get('frequency', 'day')
    fre_num = params.get('fre_num', 1)
    fq = params.get('fq', 1)

    return run_backtest(
        strategy_name=strategy_name,
        file_path=file_path,
        target_list=target_list,
        frequency=frequency,
        fre_num=fre_num,
        begin_date=begin_date,
        end_date=end_date,
        fq=fq,
    )


# ================================================================
# 5. 获取绩效报告
# ================================================================

def get_performance_report(strategy_id: str, max_retries: int = 30, wait_sec: float = 1.0) -> dict:
    """
    获取策略回测绩效报告（自动重试直到回测完成）

    Args:
        strategy_id: 回测返回的策略 ID
        max_retries: 最大重试次数，默认 30
        wait_sec: 每次重试等待秒数，默认 1.0

    Returns:
        绩效数据字典，包含年化收益、夏普比率、最大回撤等指标
    """
    import time
    for i in range(max_retries):
        result = get_performance(strategy_id)
        if isinstance(result, pd.DataFrame):
            return result.to_dict()
        if isinstance(result, dict):
            return result
        time.sleep(wait_sec)

    result = get_performance(strategy_id)
    if isinstance(result, pd.DataFrame):
        return result.to_dict()
    if isinstance(result, dict):
        return result
    return {'raw': result}


# ================================================================
# 6. 策略生命周期（init / on_data 内直接调用的 AT 函数）
# ================================================================

def setup_backtest(initial_cash: float):
    """初始化回测设置（set_backtest + reg_kdata），在 init 中调用"""
    set_backtest(initial_cash=initial_cash)
    reg_kdata('day', 1)


def get_hold_list(context) -> list:
    """获取当前持仓的股票代码列表，在 on_data 中调用"""
    codes = context.target_list
    pos = context.account().positions['volume_long']
    return [codes[i] for i in range(len(codes)) if pos[i] > 0]


def get_total_asset(context) -> float:
    """获取当前账户总资产"""
    return float(context.account().cash['total_asset'].iloc[0])


def order_value(context, code: str, target_value: float):
    """按目标市值下单，自动查找 code 对应的 target_idx"""
    codes = context.target_list
    for i, c in enumerate(codes):
        if c == code:
            order_target_value(0, i, target_value, side=1, order_type=2)
            return


# ================================================================
# 便捷工具: on_data 内获取行情 (封装 get_reg_kdata)
# ================================================================

def get_reg_price(context, length: int, fill_up: bool = False) -> pd.DataFrame:
    """
    在 on_data 中获取已注册的 K 线数据，返回收盘价 pivot 格式

    Args:
        context: 策略上下文对象
        length: 回溯的 bar 数量
        fill_up: 是否补齐缺失数据

    Returns:
        pivot DataFrame: index=time, columns=code, values=close
    """
    raw = get_reg_kdata(
        reg_idx=context.reg_kdata[0],
        length=length,
        fill_up=fill_up,
        df=True,
    )
    codes = context.target_list
    n_codes = len(codes)
    close_2d = raw['close'].values.reshape(n_codes, length).T
    time_1d = raw['time'].values[:length]
    return pd.DataFrame(close_2d, index=time_1d, columns=codes)


# ================================================================
# 自测
# ================================================================
if __name__ == '__main__':
    print('=== adapter_at 自测 ===')

    # 1. 成分股
    codes = get_stock_list('hs300', '2024-01-01')
    print(f'1. get_stock_list: {len(codes)} 只, 前3: {codes[:3]}')

    # 2. 行情
    price = get_price_data(codes[:3], '2024-01-01', '2024-02-01')
    print(f'2. get_price_data: shape={price.shape}, '
          f'dates=[{price.index[0]}, {price.index[-1]}], '
          f'cols={list(price.columns)}')

    # 3. 因子
    pe = get_factor_data(codes[:3], 'pe_ratio_ttm', '2024-01-02')
    print(f'3. get_factor_data: shape={pe.shape}, vals=\n{pe}')

    print('\n适配层自测通过。')
