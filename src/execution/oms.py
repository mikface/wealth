"""Order Management System — Hybrid Maker/Taker execution router.

Handles two execution modes:
  1. ScalpV2 signal entries/exits → Market (taker) orders for guaranteed fill
  2. Baseline transitions → Chasing limit (maker) orders with taker fallback

The baseline transitions use TWAP slicing + pegged limit chasing to minimize
the cost of large 1.29x position swings.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum

import ccxt.pro as ccxtpro

logger = logging.getLogger(__name__)


class OrderType(Enum):
    SIGNAL_ENTRY = "signal_entry"    # ScalpV2 triggers → taker
    SIGNAL_EXIT = "signal_exit"      # ScalpV2 exit → taker
    BASELINE_SHIFT = "baseline_shift"  # Macro baseline → maker with fallback


@dataclass
class ExecutionConfig:
    """Execution parameters."""
    # Exchange
    exchange_id: str = "binanceusdm"
    symbol: str = "BTC/USDT:USDT"

    # Maker chaser
    chase_duration_sec: float = 180     # chase for 3 min before taker fallback
    chase_update_interval: float = 0.5  # re-peg every 500ms
    chase_offset_bps: float = 0.0       # 0 = top of book, positive = behind

    # TWAP slicing for baseline shifts
    twap_slices: int = 10        # split baseline shift into N chunks
    twap_interval_sec: float = 60  # 1 min between slices (10 min total)

    # Risk
    max_position_usd: float = 50_000
    max_slippage_bps: float = 10  # cancel if slippage exceeds this


@dataclass
class OrderState:
    """Tracks the state of an in-flight order."""
    order_id: str | None = None
    side: str = ""         # "buy" or "sell"
    target_size: float = 0.0
    filled_size: float = 0.0
    avg_fill_price: float = 0.0
    order_type: OrderType = OrderType.SIGNAL_ENTRY
    start_time: float = 0.0
    attempts: int = 0
    status: str = "pending"  # pending, chasing, filled, fallback, failed


class ExecutionRouter:
    """Routes position changes to the appropriate execution algorithm.

    Usage:
        router = ExecutionRouter(config)
        await router.connect()

        # On each bar:
        await router.execute_position_change(
            current_pos=0.5,
            target_pos=-0.25,
            order_type=OrderType.BASELINE_SHIFT,
        )
    """

    def __init__(self, config: ExecutionConfig | None = None):
        self.config = config or ExecutionConfig()
        self.exchange = None
        self.current_position = 0.0
        self._active_orders: list[OrderState] = []

    async def connect(self, api_key: str = "", secret: str = ""):
        """Connect to exchange."""
        exchange_class = getattr(ccxtpro, self.config.exchange_id)
        self.exchange = exchange_class({
            "apiKey": api_key,
            "secret": secret,
            "options": {"defaultType": "swap"},
        })
        await self.exchange.load_markets()
        logger.info(f"Connected to {self.config.exchange_id}")

    async def close(self):
        if self.exchange:
            await self.exchange.close()

    async def execute_position_change(
        self,
        current_pos: float,
        target_pos: float,
        order_type: OrderType,
        capital: float = 10_000,
    ) -> OrderState:
        """Execute a position change using the appropriate algorithm.

        Args:
            current_pos: current position (-1 to +1)
            target_pos: target position (-1 to +1)
            order_type: determines execution method
            capital: total portfolio value in USD

        Returns:
            OrderState with fill details
        """
        delta = target_pos - current_pos
        if abs(delta) < 0.001:
            return OrderState(status="skipped")

        size_usd = abs(delta) * capital
        side = "buy" if delta > 0 else "sell"

        # Convert to contract size
        ticker = await self.exchange.fetch_ticker(self.config.symbol)
        price = ticker["last"]
        size_contracts = size_usd / price

        logger.info(
            f"Position change: {current_pos:+.2f} → {target_pos:+.2f} "
            f"({order_type.value}) {side} ${size_usd:,.0f} = {size_contracts:.4f} BTC"
        )

        if order_type == OrderType.BASELINE_SHIFT:
            return await self._execute_baseline_shift(side, size_contracts, price)
        else:
            return await self._execute_market(side, size_contracts, order_type)

    async def _execute_market(
        self, side: str, size: float, order_type: OrderType,
    ) -> OrderState:
        """Execute immediately via market order (taker)."""
        state = OrderState(
            side=side, target_size=size,
            order_type=order_type, start_time=time.time(),
        )

        try:
            order = await self.exchange.create_order(
                self.config.symbol, "market", side, size,
            )
            state.order_id = order["id"]
            state.filled_size = order.get("filled", size)
            state.avg_fill_price = order.get("average", order.get("price", 0))
            state.status = "filled"
            logger.info(
                f"Market {side} filled: {state.filled_size:.4f} @ {state.avg_fill_price:,.2f}"
            )
        except Exception as e:
            state.status = "failed"
            logger.error(f"Market order failed: {e}")

        return state

    async def _execute_baseline_shift(
        self, side: str, total_size: float, reference_price: float,
    ) -> OrderState:
        """Execute baseline shift using TWAP + chasing limit orders.

        Splits the order into slices and executes each with a chasing
        limit order. Falls back to taker if chase times out.
        """
        cfg = self.config
        slice_size = total_size / cfg.twap_slices
        total_filled = 0.0
        total_cost = 0.0

        state = OrderState(
            side=side, target_size=total_size,
            order_type=OrderType.BASELINE_SHIFT,
            start_time=time.time(),
        )

        for i in range(cfg.twap_slices):
            remaining = total_size - total_filled
            this_slice = min(slice_size, remaining)
            if this_slice < 1e-8:
                break

            fill = await self._chase_limit_order(
                side, this_slice, reference_price,
            )

            total_filled += fill.filled_size
            if fill.avg_fill_price > 0:
                total_cost += fill.filled_size * fill.avg_fill_price
            state.attempts += fill.attempts

            logger.info(
                f"TWAP slice {i+1}/{cfg.twap_slices}: "
                f"filled {fill.filled_size:.4f}/{this_slice:.4f} "
                f"({fill.status})"
            )

            # Wait between slices (except last)
            if i < cfg.twap_slices - 1 and total_filled < total_size:
                await asyncio.sleep(cfg.twap_interval_sec)

        state.filled_size = total_filled
        state.avg_fill_price = total_cost / total_filled if total_filled > 0 else 0
        state.status = "filled" if total_filled >= total_size * 0.99 else "partial"

        slippage_bps = (
            abs(state.avg_fill_price - reference_price) / reference_price * 10000
        ) if state.avg_fill_price > 0 else 0

        logger.info(
            f"Baseline shift complete: {total_filled:.4f}/{total_size:.4f} "
            f"avg {state.avg_fill_price:,.2f} (slippage: {slippage_bps:.1f}bp)"
        )

        return state

    async def _chase_limit_order(
        self, side: str, size: float, reference_price: float,
    ) -> OrderState:
        """Chase with a pegged limit order, fallback to taker.

        Places a limit order at the top of the book. If price moves away,
        cancels and re-pegs. After chase_duration_sec, falls back to market.
        """
        cfg = self.config
        state = OrderState(
            side=side, target_size=size,
            order_type=OrderType.BASELINE_SHIFT,
            start_time=time.time(),
        )

        deadline = time.time() + cfg.chase_duration_sec
        current_order_id = None
        filled_so_far = 0.0
        fill_cost = 0.0

        try:
            while time.time() < deadline and filled_so_far < size * 0.99:
                # Get current order book
                ob = await self.exchange.watch_order_book(cfg.symbol)
                best_bid = ob["bids"][0][0] if ob["bids"] else reference_price
                best_ask = ob["asks"][0][0] if ob["asks"] else reference_price

                # Peg price: for buy → top of bid, for sell → top of ask
                offset = reference_price * cfg.chase_offset_bps / 10000
                if side == "buy":
                    peg_price = best_bid + offset
                    # Don't cross the spread
                    peg_price = min(peg_price, best_ask - 0.01)
                else:
                    peg_price = best_ask - offset
                    peg_price = max(peg_price, best_bid + 0.01)

                # Check slippage guard
                slippage = abs(peg_price - reference_price) / reference_price * 10000
                if slippage > cfg.max_slippage_bps:
                    logger.warning(
                        f"Slippage {slippage:.1f}bp exceeds max {cfg.max_slippage_bps}bp, "
                        f"waiting..."
                    )
                    await asyncio.sleep(cfg.chase_update_interval)
                    continue

                remaining = size - filled_so_far

                # Cancel existing order if price moved
                if current_order_id:
                    try:
                        order_info = await self.exchange.fetch_order(
                            current_order_id, cfg.symbol
                        )
                        partial_fill = order_info.get("filled", 0)
                        if partial_fill > 0:
                            filled_so_far += partial_fill
                            fill_cost += partial_fill * order_info.get("average", peg_price)
                            remaining = size - filled_so_far

                        if order_info["status"] == "closed":
                            # Fully filled
                            break

                        # Price moved — cancel and re-peg
                        await self.exchange.cancel_order(current_order_id, cfg.symbol)
                        current_order_id = None
                    except Exception:
                        current_order_id = None

                if remaining < 1e-8:
                    break

                # Place new limit order at pegged price
                try:
                    order = await self.exchange.create_order(
                        cfg.symbol, "limit", side, remaining, peg_price,
                    )
                    current_order_id = order["id"]
                    state.attempts += 1
                except Exception as e:
                    logger.warning(f"Limit order failed: {e}")

                await asyncio.sleep(cfg.chase_update_interval)

            # Cancel any remaining limit order
            if current_order_id:
                try:
                    order_info = await self.exchange.fetch_order(
                        current_order_id, cfg.symbol
                    )
                    partial_fill = order_info.get("filled", 0)
                    if partial_fill > 0:
                        filled_so_far += partial_fill
                        fill_cost += partial_fill * order_info.get("average", 0)

                    if order_info["status"] != "closed":
                        await self.exchange.cancel_order(current_order_id, cfg.symbol)
                except Exception:
                    pass

            # Taker fallback for unfilled portion
            unfilled = size - filled_so_far
            if unfilled > size * 0.01:
                logger.info(
                    f"Chase timeout — taker fallback for {unfilled:.4f} "
                    f"({unfilled/size*100:.0f}% unfilled)"
                )
                try:
                    fallback = await self.exchange.create_order(
                        cfg.symbol, "market", side, unfilled,
                    )
                    fb_filled = fallback.get("filled", unfilled)
                    fb_price = fallback.get("average", reference_price)
                    filled_so_far += fb_filled
                    fill_cost += fb_filled * fb_price
                    state.status = "fallback"
                except Exception as e:
                    logger.error(f"Taker fallback failed: {e}")
                    state.status = "partial"
            else:
                state.status = "filled"

        except Exception as e:
            logger.error(f"Chase order error: {e}")
            state.status = "failed"

        state.filled_size = filled_so_far
        state.avg_fill_price = fill_cost / filled_so_far if filled_so_far > 0 else 0
        return state


class PositionManager:
    """High-level position manager that maps strategy signals to execution.

    Tracks current position, detects signal vs baseline changes, and
    routes to the ExecutionRouter with the correct OrderType.
    """

    def __init__(self, router: ExecutionRouter, capital: float = 10_000):
        self.router = router
        self.capital = capital
        self.current_pos = 0.0
        self.last_signal_pos = 0.0  # last ScalpV2 signal position
        self.last_baseline = 0.0    # last macro baseline

    async def update_position(
        self,
        signal_pos: float,
        baseline: float,
    ) -> OrderState | None:
        """Update position based on new signal and baseline.

        Determines if this is a signal change or baseline shift and
        routes accordingly.

        Args:
            signal_pos: ScalpV2 signal (+1, -1, or 0)
            baseline: macro baseline (0.5, -0.25, etc.)

        Returns:
            OrderState if a trade was executed, None if no change
        """
        # Compute target position
        if signal_pos != 0:
            target = signal_pos  # full allocation to signal
        else:
            target = baseline    # fallback to baseline

        delta = abs(target - self.current_pos)
        if delta < 0.001:
            return None

        # Determine order type
        signal_changed = (signal_pos != self.last_signal_pos)
        baseline_changed = (baseline != self.last_baseline)

        if signal_changed and signal_pos != 0:
            # ScalpV2 signal triggered → market order (urgent)
            if signal_pos != 0 and self.last_signal_pos == 0:
                order_type = OrderType.SIGNAL_ENTRY
            elif signal_pos == 0:
                order_type = OrderType.SIGNAL_EXIT
            else:
                order_type = OrderType.SIGNAL_ENTRY
        elif signal_changed and signal_pos == 0:
            # Signal exited → we need baseline, but it's not urgent
            order_type = OrderType.BASELINE_SHIFT
        elif baseline_changed:
            # Pure baseline transition → limit chase
            order_type = OrderType.BASELINE_SHIFT
        else:
            return None

        logger.info(
            f"Position update: {self.current_pos:+.2f} → {target:+.2f} "
            f"(signal={signal_pos:+.1f} base={baseline:+.2f} type={order_type.value})"
        )

        state = await self.router.execute_position_change(
            self.current_pos, target, order_type, self.capital,
        )

        if state.status in ("filled", "fallback"):
            self.current_pos = target
            self.last_signal_pos = signal_pos
            self.last_baseline = baseline

        return state
