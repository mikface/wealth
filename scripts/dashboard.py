#!/usr/bin/env python3
"""Dashboard: Compare Safe (all years+) vs Aggressive (beats HODL 2x)."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.data.downloader import load_ohlcv
from src.strategy.scalp_v2 import ScalpV2, ScalpV2Params, build_positions
from src.strategy.multi_signal import build_mtf_momentum_score
from src.indicators.technical import ema, rsi
from src.backtest.engine import run_backtest, yearly_breakdown, _sharpe
from src.strategy.regime import train_regime_on_4h, align_regime_to_entry_tf


LONG_PARAMS = ScalpV2Params(ema_pullback=63, rsi_period=28, rsi_threshold=30, ema_fast=63, ema_slow=300, confluence_threshold=6)
SHORT_PARAMS = ScalpV2Params(ema_pullback=100, rsi_period=32, rsi_threshold=25, ema_fast=20, ema_slow=100, confluence_threshold=8)


def build_strategies(df_5m, df_4h, funding_df):
    """Build both strategies and return equity curves."""

    # ── Shared: 4h EMAs aligned to 5m ──
    df_4h_c = df_4h.copy()
    df_4h_c["ema50"] = ema(df_4h_c["close"], 50)
    df_4h_c["ema200"] = ema(df_4h_c["close"], 200)
    df_4h_c["macro_bull"] = (df_4h_c["close"] > df_4h_c["ema200"]).astype(float)
    df_4h_c["rvol"] = df_4h_c["close"].pct_change().rolling(50).std() * np.sqrt(6 * 365.25)
    df_4h_c["trend_bull"] = (df_4h_c["ema50"] > df_4h_c["ema200"]).astype(float)
    df_4h_c["ema20"] = ema(df_4h_c["close"], 20)
    df_4h_c["trend_fast"] = (df_4h_c["ema20"] > df_4h_c["ema50"]).astype(float)

    def align(col):
        s = df_4h_c[col].copy()
        s.index = s.index + pd.Timedelta(hours=4)
        if df_5m.index.dtype != s.index.dtype:
            s.index = s.index.as_unit(df_5m.index.unit)
        return pd.merge_asof(df_5m[["close"]], s.rename("v"),
                             left_index=True, right_index=True, direction="backward")["v"].ffill().values

    macro_bull = align("macro_bull")
    rvol = align("rvol")
    trend_bull = align("trend_bull")
    trend_fast = align("trend_fast")

    # HMM regime detection on 4h: 0=quiet, 1=normal, 2=crisis
    _, regime_4h = train_regime_on_4h(df_4h, n_regimes=3, vol_window=24)
    regime_5m = align_regime_to_entry_tf(regime_4h, df_5m)
    regime = regime_5m.values

    # Daily 200-day SMA for macro short signal
    df_daily = df_4h.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df_daily["sma200"] = df_daily["close"].rolling(200).mean()
    df_daily["below_200"] = (df_daily["close"] < df_daily["sma200"]).astype(float)
    b200_s = df_daily["below_200"].copy()
    b200_s.index = b200_s.index + pd.Timedelta(days=1)  # no lookahead
    if df_5m.index.dtype != b200_s.index.dtype:
        b200_s.index = b200_s.index.as_unit(df_5m.index.unit)
    below_200 = np.nan_to_num(
        pd.merge_asof(df_5m[["close"]], b200_s.rename("v"),
                      left_index=True, right_index=True, direction="backward")["v"].ffill().values,
        nan=0.0)

    # SMA gap: how far price is from 200 SMA (for proximity dampener)
    df_daily["sma_gap"] = ((df_daily["close"] - df_daily["sma200"]) / df_daily["sma200"]).clip(-1, 1)
    gap_s = df_daily["sma_gap"].copy()
    gap_s.index = gap_s.index + pd.Timedelta(days=1)
    if df_5m.index.dtype != gap_s.index.dtype:
        gap_s.index = gap_s.index.as_unit(df_5m.index.unit)
    sma_gap = np.nan_to_num(
        pd.merge_asof(df_5m[["close"]], gap_s.rename("v"),
                      left_index=True, right_index=True, direction="backward")["v"].ffill().values,
        nan=0.0)

    # Confidence score for adaptive leverage
    conf_s = ((df_4h_c["ema20"] - df_4h_c["ema50"]) / df_4h_c["ema50"]).clip(-0.05, 0.05) / 0.05
    df_4h_c["confidence"] = conf_s
    confidence = align("confidence")

    n = len(df_5m)
    ppy = int(365.25 * 24 * 3600 / df_5m.index.to_series().diff().median().total_seconds())
    pr = df_5m["close"].pct_change().fillna(0).values
    years = df_5m.index.year.values
    months = df_5m.index.month.values
    fb = funding_df["rate"].reindex(df_5m.index, method="ffill").fillna(0).values / 96.0

    # ═══════════════════════════════════════════════════════════════
    # STRATEGY A: SAFE (30% MTF-gated ScalpV2 + 70% Funding)
    # ═══════════════════════════════════════════════════════════════
    ls = ScalpV2(params=LONG_PARAMS)
    dl = ls.prepare_data(df_5m, df_4h)
    el, xl, _, _ = ls.generate_signals(dl)
    ss = ScalpV2(params=SHORT_PARAMS)
    ds = ss.prepare_data(df_5m, df_4h)
    _, _, es, xs = ss.generate_signals(ds)
    valid = dl["adx_4h"].notna() & dl["rsi"].notna() & ds["rsi"].notna()

    # Need to handle valid mask - build on full df_5m range
    lp = np.zeros(n, dtype=np.float64)
    sp_arr = np.zeros(n, dtype=np.float64)
    v_idx = np.where(valid.values)[0]
    el_v, xl_v = el[valid].values, xl[valid].values
    es_v, xs_v = es[valid].values, xs[valid].values
    lp_v = build_positions(el_v, xl_v, np.zeros(len(v_idx), dtype=bool), np.zeros(len(v_idx), dtype=bool))
    sp_v = build_positions(np.zeros(len(v_idx), dtype=bool), np.zeros(len(v_idx), dtype=bool), es_v, xs_v)
    for j, idx in enumerate(v_idx):
        lp[idx] = lp_v[j]
        sp_arr[idx] = sp_v[j]
    scalp = np.where(lp != 0, lp, sp_arr)

    mtf = np.zeros(n)
    mtf_v = build_mtf_momentum_score(dl[valid], df_4h, 12, 26)
    for j, idx in enumerate(v_idx):
        mtf[idx] = mtf_v[j]
    # Forward fill MTF for non-valid bars
    for i in range(1, n):
        if mtf[i] == 0 and i not in v_idx:
            mtf[i] = mtf[i-1]

    # MTF-gated ScalpV2 + momentum baseline
    gate, bl, bs, vt_target = 0.1, 0.4, 0.2, 0.2
    gated = scalp.copy()
    gated[(scalp > 0) & (mtf < gate)] = 0
    gated[(scalp < 0) & (mtf > -gate)] = 0
    flat = gated == 0
    baseline = np.where(mtf > 0, np.clip(mtf, 0, 1) * bl, np.clip(mtf, -1, 0) * bs)
    safe_dir = gated.astype(np.float64)
    safe_dir[flat] = baseline[flat]
    safe_dir *= np.clip(vt_target / np.maximum(rvol, 0.01), 0.05, 1.5)
    safe_dir = np.nan_to_num(safe_dir, nan=0.0)  # rvol warmup NaN → flat

    # Ramp
    cy, sm = years[0], months[0]
    for i in range(n):
        if years[i] != cy: cy, sm = years[i], months[i]
        mi = months[i] - sm
        if mi < 0: mi += 12
        if mi < 1: safe_dir[i] *= 0.25 + 0.75 * mi

    # Crisis regime: zero directional exposure
    safe_dir[regime == 2] = 0

    safe_dr = np.roll(safe_dir, 1) * pr; safe_dr[0] = 0
    safe_dc = np.abs(np.diff(safe_dir, prepend=0)) * 0.0005
    safe_dn = safe_dr - safe_dc

    # Combined: 30% dir + 70% funding + regime filter + AB 5%
    safe_comb = np.zeros(n)
    ae, cy2, blown = 1.0, years[0], False
    for i in range(n):
        if i > 0 and years[i] != cy2: cy2, ae, blown = years[i], 1.0, False
        if blown:
            if macro_bull[i] > 0.5 and regime[i] != 2: blown = False; safe_comb[i] = 0.30 * safe_dn[i] + 0.70 * fb[i]
            else: safe_comb[i] = fb[i]
        elif regime[i] == 2:
            safe_comb[i] = fb[i]  # crisis: 100% funding
        else:
            safe_comb[i] = 0.30 * safe_dn[i] + 0.70 * fb[i]
        if i > 0:
            ae *= (1 + safe_comb[i])
            if not blown and (1 - ae) >= 0.05: blown = True

    safe_eq = pd.Series((1 + safe_comb).cumprod() * 10000, index=df_5m.index)

    # ═══════════════════════════════════════════════════════════════
    # STRATEGY B: AGGRESSIVE — Donchian(20) breakout + EMA gate + sub-signal boost
    # Entry: 4h Donchian(20) breakout, gated by EMA(40>160) trend confirmation
    # Sizing: additive sub-signal EMA(5/15) — boosts +25% when confirmed, never reduces
    # Leverage: up to 3.0x when Donchian + sub confirm, 2.0x base
    # Short: 200-day SMA during gate + 15% dampener short when >20% below SMA
    # ═══════════════════════════════════════════════════════════════

    # ── Macro EMAs + Donchian channel on 4h ──
    df_4h_c["ema15"] = ema(df_4h_c["close"], 15)
    df_4h_c["ema40"] = ema(df_4h_c["close"], 40)
    df_4h_c["ema160"] = ema(df_4h_c["close"], 160)
    df_4h_c["trend_bull2"] = (df_4h_c["ema40"] > df_4h_c["ema160"]).astype(float)
    df_4h_c["trend_fast2"] = (df_4h_c["ema15"] > df_4h_c["ema40"]).astype(float)
    df_4h_c["confidence2"] = ((df_4h_c["ema15"] - df_4h_c["ema40"]) / df_4h_c["ema40"]).clip(-0.05, 0.05) / 0.05
    df_4h_c["ema5"] = ema(df_4h_c["close"], 5)
    df_4h_c["sub_bull"] = (df_4h_c["ema5"] > df_4h_c["ema15"]).astype(float)
    # Donchian(20) breakout
    don_hi = df_4h_c["high"].rolling(20).max()
    don_lo = df_4h_c["low"].rolling(20).min()
    don_raw = pd.Series(np.nan, index=df_4h_c.index)
    don_raw[df_4h_c["close"] > don_hi.shift(1)] = 1.0
    don_raw[df_4h_c["close"] < don_lo.shift(1)] = 0.0
    df_4h_c["don_bull"] = don_raw.ffill().fillna(0)

    trend_bull2 = align("trend_bull2")
    trend_fast2 = align("trend_fast2")
    confidence2 = align("confidence2")
    sub_bull = align("sub_bull")
    don_bull = align("don_bull")

    # ── Long signal: Donchian breakout + EMA gate + additive sub-signal ──
    both_bull = (trend_fast2 > 0.5) & (trend_bull2 > 0.5)
    long_sig = np.zeros(n)
    long_sig[(don_bull > 0.5) & both_bull & (sub_bull > 0.5)] = 1.25  # breakout + sub: BOOSTED
    long_sig[(don_bull > 0.5) & both_bull & (sub_bull <= 0.5)] = 1.0  # breakout only: FULL (never reduce)
    long_sig[(don_bull <= 0.5) & both_bull] = 0.15                    # no breakout: small
    long_sig[(trend_fast2 <= 0.5) & (trend_bull2 > 0.5)] = 0.10      # early warning
    long_sig[regime == 2] = 0.0

    # Leverage: boosted when Donchian + sub confirm
    lev_long = np.ones(n)
    don_conf = (don_bull > 0.5) & both_bull & (confidence2 > 0)
    lev_long[don_conf & (sub_bull > 0.5)] = 1.0 + 2.0 * confidence2[don_conf & (sub_bull > 0.5)]  # up to 3.0x
    lev_long[don_conf & (sub_bull <= 0.5)] = 1.0 + 1.0 * confidence2[don_conf & (sub_bull <= 0.5)]  # up to 2.0x

    long_sig_lev = long_sig * lev_long
    long_ret = np.roll(long_sig_lev, 1) * pr; long_ret[0] = 0
    long_dc = np.abs(np.diff(long_sig_lev, prepend=0)) * 0.0005
    long_mc = np.maximum(0, np.roll(long_sig_lev, 1) - 1.0) * (0.08 / ppy)
    long_net = long_ret - long_dc - long_mc

    # ── Short signal: below daily 200-day SMA (sticky, no whipsaw) ──
    short_sig = np.where(below_200 > 0.5, -1.0, 0.0)
    short_sig[regime == 2] = 0.0
    short_ret = np.roll(short_sig, 1) * pr; short_ret[0] = 0
    short_dc = np.abs(np.diff(short_sig, prepend=0)) * 0.0005
    short_net = short_ret - short_dc

    # ── Combined: gate + ramp + dampener ──
    GATE_THRESH, DD_THRESH, LONG_BASE, SHORT_BASE = 0.035, 0.05, 0.70, 0.30
    RAMP_DAYS, RAMP_FLOOR = 90, 0.25
    DAMP_SHORT = 0.15  # short allocation when dampener blocks longs

    aggr_comb = np.zeros(n)
    ae, cy3 = 1.0, years[0]
    gate_active = False
    year_bar = 0
    for i in range(n):
        if i > 0 and years[i] != cy3:
            cy3, ae = years[i], 1.0; gate_active = False; year_bar = i
        ytd_dd = max(0, 1 - ae)
        if not gate_active and ytd_dd >= GATE_THRESH: gate_active = True
        if gate_active and below_200[i] <= 0.5 and trend_fast2[i] > 0.5 and trend_bull2[i] > 0.5:
            gate_active = False
        if regime[i] == 2:
            aggr_comb[i] = fb[i]
        else:
            ls = max(0, 1 - ytd_dd / DD_THRESH)
            if gate_active and below_200[i] > 0.5:
                lw = 0; sw = SHORT_BASE
            else:
                lw = LONG_BASE * ls; sw = 0
                if RAMP_DAYS > 0 and not gate_active:
                    bars_into_year = i - year_bar
                    ramp_bars = RAMP_DAYS * 288
                    if bars_into_year < ramp_bars:
                        lw *= (RAMP_FLOOR + (1 - RAMP_FLOOR) * bars_into_year / ramp_bars)
                if not gate_active and sma_gap[i] < -0.20:
                    lw = 0
                    if trend_bull2[i] <= 0.5 and below_200[i] > 0.5:
                        sw = DAMP_SHORT
            fw = max(0, 1.0 - lw - sw)
            aggr_comb[i] = lw * long_net[i] + sw * short_net[i] + fw * fb[i]
        if i > 0:
            ae *= (1 + aggr_comb[i])

    aggr_eq = pd.Series((1 + aggr_comb).cumprod() * 10000, index=df_5m.index)

    # ── HODL + Funding-only + S&P 500 ──
    hodl_eq = df_5m["close"] / df_5m["close"].iloc[0] * 10000
    fund_eq = pd.Series((1 + fb).cumprod() * 10000, index=df_5m.index)

    # S&P 500 benchmark
    sp_path = Path(__file__).resolve().parents[1] / "data" / "SP500_daily.parquet"
    if sp_path.exists():
        sp_df = pd.read_parquet(sp_path)
        sp_close = sp_df["Close"].squeeze() if hasattr(sp_df["Close"], "squeeze") else sp_df["Close"]
        sp_close.index = pd.to_datetime(sp_close.index).tz_localize("UTC")
        sp_aligned = sp_close.reindex(df_5m.index, method="ffill").ffill().bfill()
        sp_eq = sp_aligned / sp_aligned.iloc[0] * 10000
    else:
        sp_eq = pd.Series(10000, index=df_5m.index)

    # ── Trade counts ──
    # Safe: scalp position flips (long/short/flat)
    safe_pos = np.sign(safe_dir)
    safe_trades = (np.diff(safe_pos, prepend=0) != 0).astype(int)

    # Aggressive: count significant position adjustments (>5% change in effective position)
    # Effective position = long allocation weight * leveraged signal (or short/funding)
    aggr_eff_pos = np.zeros(n)
    ae_t, cy_t = 1.0, years[0]
    ga_t = False; yb_t = 0
    for i in range(n):
        if i > 0 and years[i] != cy_t: cy_t, ae_t = years[i], 1.0; ga_t = False; yb_t = i
        yd_t = max(0, 1 - ae_t)
        if not ga_t and yd_t >= GATE_THRESH: ga_t = True
        if ga_t and below_200[i] <= 0.5 and trend_fast2[i] > 0.5 and trend_bull2[i] > 0.5: ga_t = False
        if regime[i] == 2:
            aggr_eff_pos[i] = 0
        else:
            ls_t = max(0, 1 - yd_t / DD_THRESH)
            if ga_t and below_200[i] > 0.5:
                aggr_eff_pos[i] = -SHORT_BASE
            else:
                lw_t = LONG_BASE * ls_t
                if RAMP_DAYS > 0 and not ga_t:
                    biy_t = i - yb_t; rb_t = RAMP_DAYS * 288
                    if biy_t < rb_t: lw_t *= (RAMP_FLOOR + (1 - RAMP_FLOOR) * biy_t / rb_t)
                aggr_eff_pos[i] = lw_t * long_sig_lev[i]
        ae_t *= (1 + aggr_comb[i]) if i > 0 else 1.0
    aggr_trades = (np.abs(np.diff(aggr_eff_pos, prepend=0)) > 0.03).astype(int)

    # ── Extract trade list from effective position ──
    # A trade = period between significant position changes (direction or size >30%)
    FEE_RATE = 0.0005  # 5bps per side
    aggr_trade_list = []
    entry_bar = 0
    entry_price = 0.0
    entry_pos = 0.0
    in_trade = False

    for i in range(1, n):
        pos = aggr_eff_pos[i]
        prev = aggr_eff_pos[i - 1]

        # Detect significant position change (matches 3% trade counter threshold)
        pos_delta = abs(pos - prev)
        dir_change = (pos > 0.02) != (prev > 0.02) or (pos < -0.02) != (prev < -0.02)
        size_change = pos_delta > 0.03

        if dir_change or size_change:
            # Close previous trade
            if in_trade and i > entry_bar:
                exit_price = df_5m["close"].iloc[i]
                direction = 1 if entry_pos > 0 else -1
                raw_pct = (exit_price / entry_price - 1) * direction * 100
                avg_pos = abs(entry_pos)
                fee_pct = 2 * FEE_RATE * avg_pos * 100
                net_pct = raw_pct * avg_pos - fee_pct
                dur_hours = (df_5m.index[i] - df_5m.index[entry_bar]).total_seconds() / 3600
                if dur_hours > 0.5:  # skip micro-trades < 30min
                    aggr_trade_list.append({
                        "entry": df_5m.index[entry_bar].strftime("%Y-%m-%d %H:%M"),
                        "exit": df_5m.index[i].strftime("%Y-%m-%d %H:%M"),
                        "side": "LONG" if entry_pos > 0 else "SHORT",
                        "entry_price": round(entry_price, 1),
                        "exit_price": round(exit_price, 1),
                        "size": round(avg_pos, 2),
                        "raw_pct": round(raw_pct, 2),
                        "net_pct": round(net_pct, 2),
                        "dur_h": round(dur_hours, 1),
                    })
            # Open new trade if position is non-zero
            if abs(pos) > 0.02:
                entry_bar = i
                entry_price = df_5m["close"].iloc[i]
                entry_pos = pos
                in_trade = True
            else:
                in_trade = False

    return df_5m, safe_eq, aggr_eq, hodl_eq, fund_eq, sp_eq, safe_comb, aggr_comb, fb, pr, safe_trades, aggr_trades, aggr_trade_list


def downsample(s, pts=2000):
    if len(s) <= pts: return s
    return s.iloc[::len(s)//pts]

def to_chart(s):
    return [[int(t.timestamp()*1000), round(float(v),2)] for t,v in zip(s.index,s.values) if not np.isnan(v)]


def main():
    print("Loading data...")
    df_5m = load_ohlcv("BTC/USDT", "5m")
    df_4h = load_ohlcv("BTC/USDT", "4h")
    funding = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "BTCUSDT_funding.parquet")

    print("Building strategies...")
    df, safe_eq, aggr_eq, hodl_eq, fund_eq, sp_eq, safe_ret, aggr_ret, fb, pr, safe_trades, aggr_trades, aggr_trade_list = \
        build_strategies(df_5m, df_4h, funding)
    print(f"  Aggressive trades extracted: {len(aggr_trade_list)}")

    n = len(df)
    years = sorted(df.index.year.unique())
    ppy = int(365.25 * 24 * 3600 / df.index.to_series().diff().median().total_seconds())
    yrs_n = (df.index[-1] - df.index[0]).total_seconds() / (365.25*24*3600)

    def stats(eq, ret, trades_arr, label):
        total = (eq.iloc[-1]/10000-1)*100
        ann = ((eq.iloc[-1]/10000)**(1/yrs_n)-1)*100
        sh = _sharpe(pd.Series(ret, index=df.index), ppy)
        dd = float(((eq - eq.cummax())/eq.cummax()).min()*100)
        yl, ytrades = {}, {}
        for y in years:
            m = df.index.year == int(y)
            yl[int(y)] = round(((1+ret[m]).cumprod()[-1]-1)*100, 1)
            ytrades[int(y)] = int(trades_arr[m].sum())
        worst = min(yl.values())
        total_trades = int(trades_arr.sum())
        return {"name": label, "total": total, "ann": ann, "sh": sh, "dd": dd,
                "yl": yl, "worst": worst, "ytrades": ytrades, "total_trades": total_trades}

    s_safe = stats(safe_eq, safe_ret, safe_trades, "Safe: 30% Dir + 70% Fund + Regime")
    s_aggr = stats(aggr_eq, aggr_ret, aggr_trades, "Aggressive: Donchian(20) + EMA + Sub")
    h_total = (hodl_eq.iloc[-1]/10000-1)*100
    h_log = np.log(df["close"]/df["close"].shift(1)).dropna()
    h_sh = float(h_log.mean()/h_log.std()*np.sqrt(ppy))
    h_dd = float(((df["close"]-df["close"].cummax())/df["close"].cummax()).min()*100)
    h_yl = {}
    sp_yl = {}
    for y in years:
        yr = df[df.index.year==int(y)]
        h_yl[int(y)] = round((yr["close"].iloc[-1]/yr["close"].iloc[0]-1)*100, 1)
        sp_yr = sp_eq[sp_eq.index.year==int(y)]
        sp_yl[int(y)] = round((sp_yr.iloc[-1]/sp_yr.iloc[0]-1)*100, 1) if len(sp_yr) > 1 else 0.0
    sp_total = (sp_eq.iloc[-1]/10000-1)*100

    # Chart data
    c_eq = {
        "safe": to_chart(downsample(safe_eq)),
        "aggr": to_chart(downsample(aggr_eq)),
        "hodl": to_chart(downsample(hodl_eq)),
        "fund": to_chart(downsample(fund_eq)),
        "sp500": to_chart(downsample(sp_eq)),
    }
    dd_safe = (safe_eq - safe_eq.cummax())/safe_eq.cummax()*100
    dd_aggr = (aggr_eq - aggr_eq.cummax())/aggr_eq.cummax()*100
    dd_hodl = (hodl_eq - hodl_eq.cummax())/hodl_eq.cummax()*100
    c_dd = {
        "safe": to_chart(downsample(dd_safe)),
        "aggr": to_chart(downsample(dd_aggr)),
        "hodl": to_chart(downsample(dd_hodl)),
    }
    yd = {"years": [int(y) for y in years],
          "safe": [s_safe["yl"][int(y)] for y in years],
          "aggr": [s_aggr["yl"][int(y)] for y in years],
          "hodl": [h_yl[int(y)] for y in years],
          "sp500": [sp_yl[int(y)] for y in years],
          "safe_t": [s_safe["ytrades"][int(y)] for y in years],
          "aggr_t": [s_aggr["ytrades"][int(y)] for y in years]}

    html = f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Wealth V3 — Strategy Comparison</title>
<script src="https://cdn.jsdelivr.net/npm/apexcharts"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0e17;color:#e1e5eb}}
.ctr{{max-width:1440px;margin:0 auto;padding:20px}}
h1{{font-size:1.8rem;font-weight:600;color:#fff;margin-bottom:4px}} h1 span{{color:#00e396}}
.sub{{color:#7a8599;font-size:.9rem;margin-bottom:24px}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:24px}}
.card{{background:#131a2b;border-radius:12px;padding:20px;border:1px solid #1e293b;position:relative;overflow:hidden}}
.card.best::after{{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#00e396,#008ffb)}}
.card h3{{font-size:.7rem;text-transform:uppercase;letter-spacing:.5px;color:#7a8599;margin-bottom:10px}}
.card .val{{font-size:1.4rem;font-weight:700}}
.card .row{{display:flex;justify-content:space-between;padding:5px 0;font-size:.82rem;border-bottom:1px solid #1e293b}}
.card .row:last-child{{border-bottom:none}}
.card .lbl{{color:#7a8599}}
.g{{color:#00e396}}.r{{color:#ff4560}}.b{{color:#008ffb}}.y{{color:#feb019}}.p{{color:#9b59b6}}
.ch{{background:#131a2b;border-radius:12px;padding:20px;border:1px solid #1e293b;margin-bottom:24px}}
.ch h2{{font-size:1rem;color:#fff;margin-bottom:12px}}
.split{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:24px}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}}
th{{text-align:left;padding:8px 12px;color:#7a8599;font-weight:500;border-bottom:2px solid #1e293b;font-size:.7rem;text-transform:uppercase}}
td{{padding:8px 12px;border-bottom:1px solid #1e293b}}
tr:hover{{background:#1a2236}}
.tag{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:.7rem;font-weight:600}}
.tg{{background:rgba(0,227,150,.15);color:#00e396}}
.tb{{background:rgba(0,143,251,.15);color:#008ffb}}
.tr{{background:rgba(255,69,96,.15);color:#ff4560}}
.note{{background:#131a2b;border-radius:12px;padding:16px 20px;border:1px solid #1e293b;margin-bottom:20px;font-size:.8rem;color:#7a8599;line-height:1.6}}
.note strong{{color:#fff}}
.tl-wrap{{max-height:600px;overflow-y:auto;border-radius:8px}}
.tl-wrap table{{font-size:.78rem}}
.tl-wrap th{{position:sticky;top:0;background:#131a2b;z-index:1}}
.tl-wrap td{{white-space:nowrap}}
.tl-stats{{display:flex;gap:20px;margin-bottom:12px;font-size:.85rem}}
.tl-stats span{{color:#7a8599}}
.tl-stats strong{{color:#fff}}
.flt{{display:flex;gap:8px;margin-bottom:10px}}
.flt select,.flt input{{background:#1a2236;border:1px solid #1e293b;color:#e1e5eb;padding:4px 8px;border-radius:4px;font-size:.78rem}}
</style></head><body>
<div class="ctr">
<h1>Wealth V3 <span>Strategy Comparison</span></h1>
<p class="sub">BTC/USDT — {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')} — Two approaches, one truth</p>

<div class="cards">
  <div class="card best">
    <h3><span class="tag tg">Safe</span> {s_safe['name']}</h3>
    <div class="val g">+{s_safe['total']:,.1f}%</div>
    <div class="row"><span class="lbl">Annual</span><span class="g">+{s_safe['ann']:.1f}%</span></div>
    <div class="row"><span class="lbl">Sharpe</span><span>{s_safe['sh']:.2f}</span></div>
    <div class="row"><span class="lbl">Max DD</span><span>{s_safe['dd']:.1f}%</span></div>
    <div class="row"><span class="lbl">Worst Year</span><span class="{'g' if s_safe['worst']>0 else 'r'}">{s_safe['worst']:+.1f}%</span></div>
    <div class="row"><span class="lbl">All Years+</span><span class="g">{'YES' if s_safe['worst']>0 else 'No'}</span></div>
    <div class="row"><span class="lbl">Trades</span><span>{s_safe['total_trades']:,}</span></div>
  </div>
  <div class="card best">
    <h3><span class="tag tb">Aggressive</span> {s_aggr['name']}</h3>
    <div class="val b">+{s_aggr['total']:,.1f}%</div>
    <div class="row"><span class="lbl">Annual</span><span class="b">+{s_aggr['ann']:.1f}%</span></div>
    <div class="row"><span class="lbl">Sharpe</span><span>{s_aggr['sh']:.2f}</span></div>
    <div class="row"><span class="lbl">Max DD</span><span>{s_aggr['dd']:.1f}%</span></div>
    <div class="row"><span class="lbl">Worst Year</span><span class="{'g' if s_aggr['worst']>0 else 'r'}">{s_aggr['worst']:+.1f}%</span></div>
    <div class="row"><span class="lbl">Beats HODL</span><span class="b">{'YES' if s_aggr['total']>h_total else 'No'}</span></div>
    <div class="row"><span class="lbl">Trades</span><span>{s_aggr['total_trades']:,}</span></div>
  </div>
  <div class="card">
    <h3><span class="tag tr">Benchmark</span> Buy &amp; Hold BTC</h3>
    <div class="val r">+{h_total:,.1f}%</div>
    <div class="row"><span class="lbl">Sharpe</span><span>{h_sh:.2f}</span></div>
    <div class="row"><span class="lbl">Max DD</span><span>{h_dd:.1f}%</span></div>
    <div class="row"><span class="lbl">2022</span><span class="r">{h_yl.get(2022,0):+.1f}%</span></div>
    <div class="row"><span class="lbl">All Years+</span><span class="r">No</span></div>
  </div>
</div>

<div class="ch"><h2>Equity Curves ($10k start)</h2><div id="eq"></div></div>

<div class="split">
  <div class="ch"><h2>Drawdown</h2><div id="dd"></div></div>
  <div class="ch"><h2>Yearly Returns</h2><div id="yr"></div></div>
</div>

<div class="ch"><h2>Year by Year</h2>
<table><thead><tr>
  <th>Year</th><th>Safe</th><th>Trades</th><th>Aggressive</th><th>Trades</th><th>HODL</th><th>S&amp;P 500</th><th>Aggr vs HODL</th><th>Aggr vs S&amp;P</th>
</tr></thead><tbody>
{"".join(f'''<tr>
  <td><strong>{yd['years'][i]}</strong></td>
  <td class="{'g' if yd['safe'][i]>0 else 'r'}"><strong>{yd['safe'][i]:+.1f}%</strong></td>
  <td style="color:#7a8599">{yd['safe_t'][i]:,}</td>
  <td class="{'g' if yd['aggr'][i]>0 else 'r'}">{yd['aggr'][i]:+.1f}%</td>
  <td style="color:#7a8599">{yd['aggr_t'][i]:,}</td>
  <td class="{'g' if yd['hodl'][i]>0 else 'r'}">{yd['hodl'][i]:+.1f}%</td>
  <td class="y">{yd['sp500'][i]:+.1f}%</td>
  <td class="{'g' if yd['aggr'][i]-yd['hodl'][i]>0 else 'r'}">{yd['aggr'][i]-yd['hodl'][i]:+.1f}%</td>
  <td class="{'g' if yd['aggr'][i]-yd['sp500'][i]>0 else 'r'}">{yd['aggr'][i]-yd['sp500'][i]:+.1f}%</td>
</tr>''' for i in range(len(yd['years'])))}
</tbody></table></div>

<div class="note">
<strong>Safe Strategy:</strong> 30% MTF-gated ScalpV2 directional + 70% delta-neutral funding carry.
HMM regime filter: crisis &rarr; 100% funding. AB 5% trips to 100% funding.<br>
<strong>Aggressive Strategy:</strong> Donchian(20) breakout + EMA(40/160) gate + additive EMA(5/15) sub-signal.
Leverage up to 3.0x when breakout + sub confirm, 2.0x base. 200-day SMA short (gate + dampener).
Additive sub: boosts +25% when EMA(5)&gt;EMA(15), NEVER reduces below base &mdash; maximizes compounding.
90-day annual ramp (25%&rarr;100%). SMA dampener blocks longs &gt;20% below 200 SMA.<br>
<strong>Key innovations:</strong> (1) Donchian breakout catches trend starts instantly (no EMA lag).
(2) EMA gate prevents false breakouts in bear markets.
(3) Additive sub-signal adds trades without reducing base position.
Fees: 5bps per side + 8% annual margin on leveraged portion.
</div>

<div class="ch">
<h2>Aggressive Trade List ({len(aggr_trade_list):,} trades)</h2>
<div class="tl-stats">
  <span>Winners: <strong class="g">{sum(1 for t in aggr_trade_list if t['net_pct']>0):,}</strong></span>
  <span>Losers: <strong class="r">{sum(1 for t in aggr_trade_list if t['net_pct']<=0):,}</strong></span>
  <span>Win rate: <strong>{sum(1 for t in aggr_trade_list if t['net_pct']>0)/max(1,len(aggr_trade_list))*100:.1f}%</strong></span>
  <span>Avg win: <strong class="g">{np.mean([t['net_pct'] for t in aggr_trade_list if t['net_pct']>0]):+.2f}%</strong></span>
  <span>Avg loss: <strong class="r">{np.mean([t['net_pct'] for t in aggr_trade_list if t['net_pct']<=0]):+.2f}%</strong></span>
  <span>Profit factor: <strong>{abs(sum(t['net_pct'] for t in aggr_trade_list if t['net_pct']>0)/min(-0.01,sum(t['net_pct'] for t in aggr_trade_list if t['net_pct']<=0))):.2f}</strong></span>
</div>
<div class="flt">
  <select id="yrFilter" onchange="filterTrades()"><option value="">All Years</option>{"".join(f'<option value="{y}">{y}</option>' for y in years)}</select>
  <select id="sideFilter" onchange="filterTrades()"><option value="">All Sides</option><option value="LONG">LONG</option><option value="SHORT">SHORT</option></select>
  <select id="plFilter" onchange="filterTrades()"><option value="">All P&L</option><option value="win">Winners</option><option value="loss">Losers</option></select>
</div>
<div class="tl-wrap">
<table id="tradeTable"><thead><tr>
  <th>#</th><th>Entry</th><th>Exit</th><th>Side</th><th>Entry $</th><th>Exit $</th><th>Size</th><th>Gross %</th><th>Net %</th><th>Duration</th>
</tr></thead><tbody>
{"".join(f'''<tr data-yr="{t['entry'][:4]}" data-side="{t['side']}" data-pl="{'win' if t['net_pct']>0 else 'loss'}">
  <td>{i+1}</td><td>{t['entry']}</td><td>{t['exit']}</td>
  <td><span class="tag {'tg' if t['side']=='LONG' else 'tr'}">{t['side']}</span></td>
  <td>${t['entry_price']:,.1f}</td><td>${t['exit_price']:,.1f}</td>
  <td>{t['size']:.2f}x</td>
  <td class="{'g' if t['raw_pct']>0 else 'r'}">{t['raw_pct']:+.2f}%</td>
  <td class="{'g' if t['net_pct']>0 else 'r'}"><strong>{t['net_pct']:+.2f}%</strong></td>
  <td>{t['dur_h']:.0f}h</td>
</tr>''' for i,t in enumerate(aggr_trade_list))}
</tbody></table></div></div>

</div>

<script>
const O={{chart:{{background:'transparent',foreColor:'#7a8599',toolbar:{{show:false}}}},theme:{{mode:'dark'}},grid:{{borderColor:'#1e293b',strokeDashArray:3}},tooltip:{{theme:'dark'}},stroke:{{width:2}}}};

new ApexCharts(document.querySelector("#eq"),{{
  ...O,chart:{{...O.chart,type:'line',height:440}},
  series:[
    {{name:'Safe (30/70)',data:{json.dumps(c_eq['safe'])}}},
    {{name:'Aggressive (80/20)',data:{json.dumps(c_eq['aggr'])}}},
    {{name:'HODL',data:{json.dumps(c_eq['hodl'])}}},
    {{name:'Funding Only',data:{json.dumps(c_eq['fund'])}}},
    {{name:'S&P 500',data:{json.dumps(c_eq['sp500'])}}},
  ],
  colors:['#00e396','#008ffb','#ff4560','#9b59b6','#feb019'],
  xaxis:{{type:'datetime'}},
  yaxis:{{logarithmic:true,labels:{{formatter:v=>'$'+(v>=1000?(v/1000).toFixed(1)+'k':v.toFixed(0))}}}},
  legend:{{position:'top'}},
}}).render();

new ApexCharts(document.querySelector("#dd"),{{
  ...O,chart:{{...O.chart,type:'area',height:280}},
  series:[
    {{name:'Safe DD',data:{json.dumps(c_dd['safe'])}}},
    {{name:'Aggressive DD',data:{json.dumps(c_dd['aggr'])}}},
    {{name:'HODL DD',data:{json.dumps(c_dd['hodl'])}}},
  ],
  colors:['#00e396','#008ffb','#ff4560'],
  fill:{{type:'gradient',gradient:{{opacityFrom:.3,opacityTo:.05}}}},
  xaxis:{{type:'datetime'}},yaxis:{{max:0,labels:{{formatter:v=>v.toFixed(0)+'%'}}}},
  legend:{{position:'top'}},
}}).render();

new ApexCharts(document.querySelector("#yr"),{{
  ...O,chart:{{...O.chart,type:'bar',height:280}},
  series:[
    {{name:'Safe',data:{json.dumps(yd['safe'])}}},
    {{name:'Aggressive',data:{json.dumps(yd['aggr'])}}},
    {{name:'HODL',data:{json.dumps(yd['hodl'])}}},
    {{name:'S&P 500',data:{json.dumps(yd['sp500'])}}},
  ],
  colors:['#00e396','#008ffb','#ff4560','#feb019'],
  plotOptions:{{bar:{{borderRadius:3,columnWidth:'65%'}}}},
  xaxis:{{categories:{json.dumps(yd['years'])}}},
  yaxis:{{labels:{{formatter:v=>v.toFixed(0)+'%'}}}},
  legend:{{position:'top'}},
}}).render();

function filterTrades(){{
  const yr=document.getElementById('yrFilter').value;
  const side=document.getElementById('sideFilter').value;
  const pl=document.getElementById('plFilter').value;
  document.querySelectorAll('#tradeTable tbody tr').forEach(r=>{{
    const show=(!yr||r.dataset.yr===yr)&&(!side||r.dataset.side===side)&&(!pl||r.dataset.pl===pl);
    r.style.display=show?'':'none';
  }});
}}
</script></body></html>"""

    out = Path(__file__).resolve().parents[1] / "dashboard.html"
    out.write_text(html)
    print(f"\nDashboard: http://localhost:8888/dashboard.html")


if __name__ == "__main__":
    main()
