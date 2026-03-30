"""Vectorized backtesting engine with fee/slippage modeling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    total_return_pct: float
    sharpe: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    num_trades: int
    leverage: int


def run_backtest(
    df: pd.DataFrame,
    positions: np.ndarray,
    leverage: int = 1,
    fee_rate: float = 0.0004,
    slippage: float = 0.0001,
    initial_capital: float = 10_000,
) -> BacktestResult:
    """Run vectorized backtest. Positions: +1=long, -1=short, 0=flat."""
    pos = pd.Series(positions, index=df.index, dtype=np.float64)
    price_ret = df["close"].pct_change().fillna(0)

    # Position changes for cost calculation (covers long→short = 2 units)
    pos_changes = pos.diff().fillna(0).abs()

    # Returns: position * price_return * leverage
    strat_ret = pos.shift(1).fillna(0) * price_ret * leverage

    # Costs on each position change
    costs = pos_changes * (fee_rate + slippage) * leverage
    net_ret = strat_ret - costs

    equity = (1 + net_ret).cumprod() * initial_capital

    trades = _extract_trades(df, pos, leverage, fee_rate, slippage)

    total_return_pct = (equity.iloc[-1] / initial_capital - 1) * 100
    sharpe = _sharpe(net_ret, periods_per_year=_periods_per_year(df))
    max_dd = _max_drawdown(equity)

    if len(trades) > 0:
        win_rate = (trades["net_return_pct"] > 0).mean() * 100
        gross_profit = trades.loc[trades["net_return_pct"] > 0, "net_return_pct"].sum()
        gross_loss = trades.loc[trades["net_return_pct"] < 0, "net_return_pct"].abs().sum()
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return BacktestResult(
        equity=equity,
        returns=net_ret,
        trades=trades,
        total_return_pct=total_return_pct,
        sharpe=sharpe,
        max_drawdown_pct=max_dd,
        win_rate=win_rate,
        profit_factor=profit_factor,
        num_trades=len(trades),
        leverage=leverage,
    )


def run_dual_backtest(
    df: pd.DataFrame,
    long_pos: np.ndarray,
    short_pos: np.ndarray,
    leverage: int = 1,
    fee_rate: float = 0.0004,
    slippage: float = 0.0001,
    initial_capital: float = 10_000,
) -> BacktestResult:
    """Run long and short as independent streams, combine returns."""
    price_ret = df["close"].pct_change().fillna(0)
    cost_per_change = (fee_rate + slippage) * leverage

    # Long stream (full allocation)
    lpos = pd.Series(long_pos, index=df.index, dtype=np.float64)
    l_ret = lpos.shift(1).fillna(0) * price_ret * leverage
    l_cost = lpos.diff().fillna(0).abs() * cost_per_change

    # Short stream (full allocation)
    spos = pd.Series(short_pos, index=df.index, dtype=np.float64)
    s_ret = spos.shift(1).fillna(0) * price_ret * leverage
    s_cost = spos.diff().fillna(0).abs() * cost_per_change

    # Combined: average of both streams (each gets 50% of capital)
    net_ret = 0.5 * (l_ret - l_cost) + 0.5 * (s_ret - s_cost)

    equity = (1 + net_ret).cumprod() * initial_capital

    # Combine position arrays for trade extraction
    combined_pos = lpos.copy()
    combined_pos[spos != 0] = spos[spos != 0]
    trades = _extract_trades(df, combined_pos, leverage, fee_rate, slippage)

    total_return_pct = (equity.iloc[-1] / initial_capital - 1) * 100
    sharpe = _sharpe(net_ret, periods_per_year=_periods_per_year(df))
    max_dd = _max_drawdown(equity)

    if len(trades) > 0:
        win_rate = (trades["net_return_pct"] > 0).mean() * 100
        gross_profit = trades.loc[trades["net_return_pct"] > 0, "net_return_pct"].sum()
        gross_loss = trades.loc[trades["net_return_pct"] < 0, "net_return_pct"].abs().sum()
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return BacktestResult(
        equity=equity, returns=net_ret, trades=trades,
        total_return_pct=total_return_pct, sharpe=sharpe,
        max_drawdown_pct=max_dd, win_rate=win_rate,
        profit_factor=profit_factor, num_trades=len(trades),
        leverage=leverage,
    )


def _extract_trades(
    df: pd.DataFrame,
    pos: pd.Series,
    leverage: int = 1,
    fee_rate: float = 0.0004,
    slippage: float = 0.0001,
) -> pd.DataFrame:
    """Extract long and short trades with fee-adjusted returns."""
    bar_delta = df.index.to_series().diff().median()
    bar_secs = bar_delta.total_seconds()
    round_trip_cost_pct = 2 * (fee_rate + slippage) * leverage * 100

    all_trades = []

    for direction, label in [(1, "long"), (-1, "short")]:
        entries = (pos == direction) & (pos.shift(1).fillna(0) != direction)
        exits = (pos != direction) & (pos.shift(1).fillna(0) == direction)

        entry_idx = df.index[entries]
        exit_idx = df.index[exits]

        n = min(len(entry_idx), len(exit_idx))
        if n == 0:
            continue

        entry_idx = entry_idx[:n]
        exit_idx = exit_idx[:n]

        entry_prices = df.loc[entry_idx, "close"].values
        exit_prices = df.loc[exit_idx, "close"].values

        raw_ret = (exit_prices / entry_prices - 1) * direction * 100
        net_ret = raw_ret * leverage - round_trip_cost_pct

        durations = np.array([
            (exit_idx[i] - entry_idx[i]).total_seconds() / bar_secs
            for i in range(n)
        ], dtype=np.int64)

        for i in range(n):
            all_trades.append({
                "entry_time": entry_idx[i],
                "exit_time": exit_idx[i],
                "side": label,
                "entry_price": entry_prices[i],
                "exit_price": exit_prices[i],
                "raw_return_pct": raw_ret[i],
                "net_return_pct": net_ret[i],
                "duration_bars": durations[i],
            })

    if not all_trades:
        return pd.DataFrame(columns=[
            "entry_time", "exit_time", "side", "entry_price", "exit_price",
            "raw_return_pct", "net_return_pct", "duration_bars",
        ])

    return pd.DataFrame(all_trades).sort_values("entry_time").reset_index(drop=True)


def _sharpe(returns: pd.Series, periods_per_year: int, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / periods_per_year
    if excess.std() < 1e-12:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min() * 100)


def _periods_per_year(df: pd.DataFrame) -> int:
    median_delta = df.index.to_series().diff().median()
    seconds = median_delta.total_seconds()
    return int(365.25 * 24 * 3600 / seconds)


def yearly_breakdown(result: BacktestResult) -> pd.DataFrame:
    rows = []
    for year, grp in result.returns.groupby(result.returns.index.year):
        eq = (1 + grp).cumprod()
        ret = (eq.iloc[-1] - 1) * 100
        sharpe = _sharpe(grp, _guess_periods(grp))
        max_dd = _max_drawdown(eq)
        year_trades = result.trades[
            (result.trades["entry_time"].dt.year == year)
        ] if len(result.trades) > 0 else pd.DataFrame()
        wr = (year_trades["net_return_pct"] > 0).mean() * 100 if len(year_trades) > 0 else 0
        n_long = (year_trades["side"] == "long").sum() if len(year_trades) > 0 else 0
        n_short = (year_trades["side"] == "short").sum() if len(year_trades) > 0 else 0
        rows.append({
            "year": year,
            "return_pct": ret,
            "sharpe": sharpe,
            "max_dd_pct": max_dd,
            "trades": len(year_trades),
            "long": n_long,
            "short": n_short,
            "win_rate": wr,
        })
    return pd.DataFrame(rows)


def _guess_periods(returns: pd.Series) -> int:
    if len(returns) < 2:
        return 1
    delta = returns.index.to_series().diff().median()
    return max(1, int(365.25 * 24 * 3600 / delta.total_seconds()))
