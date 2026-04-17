# @title Default title text
#!/usr/bin/env python3
"""
Wolfe Wave Auto-Detector
==============================
"""
!pip install yfinance pandas numpy matplotlib
from __future__ import annotations
import csv
import logging
import os
import sys
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection, LineCollection
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
#  CONFIG
# ============================================================

TICKERS: List[str] = [
    '1010.SR','1020.SR','1030.SR','1050.SR','1060.SR','1080.SR','1111.SR','1120.SR',
    '1140.SR','1150.SR','1180.SR','1182.SR','1183.SR','1201.SR','1202.SR','1210.SR',
    '1211.SR','1212.SR','1213.SR','1214.SR','1301.SR','1302.SR','1303.SR','1304.SR',
    '1320.SR','1321.SR','1322.SR','1810.SR','1820.SR','1830.SR','1831.SR','1832.SR',
    '1833.SR','2001.SR','2010.SR','2020.SR','2030.SR','2040.SR','2050.SR','2060.SR',
    '2070.SR','2080.SR','2081.SR','2082.SR','2083.SR','2090.SR','2100.SR','2110.SR',
    '2120.SR','2130.SR','2140.SR','2150.SR','2160.SR','2170.SR','2180.SR','2190.SR',
    '2200.SR','2210.SR','2220.SR','2222.SR','2223.SR','2230.SR','2240.SR','2250.SR',
    '2270.SR','2280.SR','2281.SR','2282.SR','2283.SR','2290.SR','2300.SR','2310.SR',
    '2320.SR','2330.SR','2340.SR','2350.SR','2360.SR','2370.SR','2380.SR','2381.SR',
    '2382.SR','3002.SR','3003.SR','3004.SR','3005.SR','3007.SR','3008.SR',
    '3010.SR','3020.SR','3030.SR','3040.SR','3050.SR','3060.SR','3080.SR','3090.SR',
    '3091.SR','3092.SR','4001.SR','4002.SR','4003.SR','4004.SR','4005.SR','4006.SR',
    '4007.SR','4008.SR','4009.SR','4011.SR','4012.SR','4013.SR','4014.SR','4015.SR',
    '4020.SR','4030.SR','4031.SR','4040.SR','4050.SR','4051.SR','4061.SR','4070.SR',
    '4071.SR','4080.SR','4081.SR','4082.SR','4090.SR','4100.SR','4110.SR','4130.SR',
    '4140.SR','4141.SR','4142.SR','4150.SR','4160.SR','4161.SR','4162.SR','4163.SR',
    '4164.SR','4170.SR','4180.SR','4190.SR','4191.SR','4192.SR','4200.SR','4210.SR',
    '4220.SR','4230.SR','4240.SR','4250.SR','4260.SR','4261.SR','4262.SR','4263.SR',
    '4270.SR','4280.SR','4290.SR','4291.SR','4292.SR','4300.SR','4310.SR','4320.SR',
    '4321.SR','4322.SR','4323.SR','4330.SR','4331.SR','4332.SR','4333.SR','4334.SR',
    '4335.SR','4336.SR','4337.SR','4338.SR','4339.SR','4340.SR','4342.SR','4344.SR',
    '4345.SR','4346.SR','4347.SR','4348.SR','4349.SR','5110.SR','6001.SR','6002.SR',
    '6004.SR','6010.SR','6012.SR','6013.SR','6014.SR','6015.SR','6020.SR','6040.SR',
    '6050.SR','6060.SR','6070.SR','6090.SR','7010.SR','7020.SR','7030.SR','7040.SR',
    '7200.SR','7201.SR','7202.SR','7203.SR','7204.SR','8010.SR','8012.SR','8020.SR',
    '8030.SR','8040.SR','8050.SR','8060.SR','8070.SR','8100.SR','8120.SR','8150.SR',
    '8160.SR','8170.SR','8180.SR','8190.SR','8200.SR','8210.SR','8230.SR','8240.SR',
    '8250.SR','8260.SR','8270.SR','8280.SR','8300.SR','8310.SR','8311.SR'
]

ZIGZAG_DEPTH: int = 5
MAX_PATTERN_BARS: int = 100
CONVERGENCE_FACTOR: float = 2.0
OUTPUT_DIR: str = "wolfe_output"
CSV_FILENAME: str = "wolfe_wave_results.csv"

# ============================================================
#  TIMEFRAME MAP
# ============================================================

TIMEFRAME_OPTIONS = {
    1: ("30m",  "30 Minutes", "7d"),
    2: ("1h",   "1 Hour",     "30d"),
    3: ("2h",   "2 Hours",    "60d"),
    4: ("4h",   "4 Hours",    "60d"),
    5: ("1d",   "1 Day",      "1y"),
    6: ("1wk",  "1 Week",     "5y"),
    7: ("1mo",  "1 Month",    "max"),
}

# Maximum age of Point 5 (in calendar days) for a pattern to be considered "current".
# Patterns older than this are discarded even if they are the most recent detected.
RECENCY_MAX_DAYS = {
    "30m":  3,       # 3 days
    "1h":   7,       # 1 week
    "2h":   14,      # 2 weeks
    "4h":   30,      # 1 month
    "1d":   30,      # 3 months
    "1wk":  100,     # 1 year
    "1mo":  365, #yasir    # 2 years
}

PATTERN_OPTIONS = {
    1: "Bullish",
    2: "Bearish",
}

# ============================================================
#  LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("wolfe")

# ============================================================
#  DATA CLASSES
# ============================================================

@dataclass
class Pivot:
    """A single ZigZag pivot point."""
    bar_index: int
    price: float
    pivot_type: str       # "swing_high" or "swing_low"
    date: pd.Timestamp


@dataclass
class WolfePattern:
    """A detected Wolfe Wave pattern (6 pivots: 0-5)."""
    ticker: str
    pattern_type: str
    points: List[Pivot]
    target_price: float
    quality_score: float = 0.0


# ============================================================
#  INTERACTIVE MENU
# ============================================================

def ask_timeframe() -> Tuple[str, str, str]:
    """
    Ask the user to select a timeframe.

    Returns
    -------
    Tuple[str, str, str]
        (yf_interval, display_name, yf_period)
    """
    print("\n" + "=" * 50)
    print("  SELECT TIMEFRAME")
    print("=" * 50)
    for k, (_, name, _) in TIMEFRAME_OPTIONS.items():
        print(f"  {k}. {name}")
    print("=" * 50)

    while True:
        try:
            choice = int(input("\nEnter your choice (1-7): ").strip())
            if choice in TIMEFRAME_OPTIONS:
                interval, name, period = TIMEFRAME_OPTIONS[choice]
                print(f"  → Selected: {name}\n")
                return interval, name, period
        except (ValueError, EOFError):
            pass
        print("  Invalid choice. Please enter 1-7.")


def ask_pattern_type() -> str:
    """
    Ask the user to select which pattern type to scan.

    Returns
    -------
    str
        "Bullish", "Bearish", or "Both"
    """
    print("=" * 50)
    print("  SELECT PATTERN TYPE")
    print("=" * 50)
    print("  1. Bullish Wolfe Wave")
    print("  2. Bearish Wolfe Wave")
    print("  3. Both")
    print("=" * 50)

    while True:
        try:
            choice = int(input("\nEnter your choice (1-3): ").strip())
            if choice == 1:
                print("  → Scanning: Bullish only\n")
                return "Bullish"
            elif choice == 2:
                print("  → Scanning: Bearish only\n")
                return "Bearish"
            elif choice == 3:
                print("  → Scanning: Both patterns\n")
                return "Both"
        except (ValueError, EOFError):
            pass
        print("  Invalid choice. Please enter 1-3.")


# ============================================================
#  1. ZIGZAG IMPLEMENTATION
# ============================================================

def compute_zigzag(df: pd.DataFrame, depth: int = 5) -> List[Pivot]:
    """
    Identify swing highs and swing lows from OHLC data.

    A swing high at bar i requires df["High"][i] to be the maximum
    of df["High"][i-depth : i+depth+1]. Swing lows are the mirror.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns "High", "Low" with DatetimeIndex.
    depth : int
        Number of bars on each side to confirm a pivot.

    Returns
    -------
    List[Pivot]
        Chronologically sorted list of alternating swing highs/lows.
    """
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)

    if n < 2 * depth + 1:
        return []

    dates = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df["Date"])

    swing_highs: List[Pivot] = []
    swing_lows: List[Pivot] = []

    for i in range(depth, n - depth):
        window_high = highs[i - depth: i + depth + 1]
        if highs[i] == np.max(window_high) and np.sum(window_high == highs[i]) == 1:
            swing_highs.append(Pivot(bar_index=i, price=float(highs[i]),
                                     pivot_type="swing_high", date=dates[i]))

        window_low = lows[i - depth: i + depth + 1]
        if lows[i] == np.min(window_low) and np.sum(window_low == lows[i]) == 1:
            swing_lows.append(Pivot(bar_index=i, price=float(lows[i]),
                                    pivot_type="swing_low", date=dates[i]))

    all_pivots = sorted(swing_highs + swing_lows, key=lambda p: p.bar_index)

    if len(all_pivots) < 2:
        return all_pivots

    # Enforce strict alternation
    alternating: List[Pivot] = [all_pivots[0]]
    for p in all_pivots[1:]:
        if p.pivot_type == alternating[-1].pivot_type:
            if p.pivot_type == "swing_high" and p.price > alternating[-1].price:
                alternating[-1] = p
            elif p.pivot_type == "swing_low" and p.price < alternating[-1].price:
                alternating[-1] = p
        else:
            alternating.append(p)

    return alternating


# ============================================================
#  2. DATA RETRIEVAL
# ============================================================

def fetch_ohlc(ticker: str, period: str, interval: str = "1d") -> Optional[pd.DataFrame]:
    """
    Download OHLC data from yfinance.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    period : str
        yfinance period string.
    interval : str
        yfinance interval string (e.g. "1d", "1h", "30m").

    Returns
    -------
    Optional[pd.DataFrame]
        OHLC DataFrame or None on failure.
    """
    try:
        data = yf.download(ticker, period=period, interval=interval,
                           progress=False, auto_adjust=True)
        if data is None or data.empty or len(data) < 30:
            log.warning(f"{ticker}: insufficient data ({len(data) if data is not None else 0} bars)")
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        return data
    except Exception as e:
        log.warning(f"{ticker}: download failed — {e}")
        return None


# ============================================================
#  3. PATTERN VALIDATION
# ============================================================

def _line_intersection(
    x1: float, y1: float, x2: float, y2: float,
    x3: float, y3: float, x4: float, y4: float,
) -> Optional[Tuple[float, float]]:
    """Compute intersection of line(p1,p2) and line(p3,p4). None if parallel."""
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return (ix, iy)


def _check_convergence(pts: List[Pivot], max_future_bars: float) -> bool:
    """Verify line(0,2) and line(1,3) converge within max_future_bars beyond point 5."""
    result = _line_intersection(
        pts[0].bar_index, pts[0].price, pts[2].bar_index, pts[2].price,
        pts[1].bar_index, pts[1].price, pts[3].bar_index, pts[3].price,
    )
    if result is None:
        return False
    apex_x, _ = result
    return pts[5].bar_index < apex_x <= pts[5].bar_index + max_future_bars


def validate_bullish(pts: List[Pivot], max_bars: int, conv_factor: float) -> bool:
    """
    Validate 6 pivots as a Bullish Wolfe Wave.

    Bullish (descending wedge, reversal UP):
        0: swing_high
        1: swing_low,   0 > 1
        2: swing_high,  1 < 2 < 0
        3: swing_low,   3 < 1
        4: swing_high,  1 <= 4 < 2  (4 never below 1, never above 2)
        5: swing_low,   5 < 3
    """
    p = [pt.price for pt in pts]
    types = [pt.pivot_type for pt in pts]

    expected = ["swing_high", "swing_low", "swing_high", "swing_low", "swing_high", "swing_low"]
    if types != expected:
        return False

    if not (p[0] > p[1]):
        return False
    if not (p[1] < p[2] < p[0]):
        return False
    if not (p[3] < p[1]):
        return False
    # Point 4: must be >= Point 1 AND < Point 2
    if not (p[1] <= p[4] < p[2]):
        return False
    if not (p[5] < p[3]):
        return False

    bar_span = pts[5].bar_index - pts[0].bar_index
    if bar_span > max_bars or bar_span <= 0:
        return False

    if not _check_convergence(pts, conv_factor * bar_span):
        return False

    return True


def validate_bearish(pts: List[Pivot], max_bars: int, conv_factor: float) -> bool:
    """
    Validate 6 pivots as a Bearish Wolfe Wave.

    Bearish (ascending wedge, reversal DOWN):
        0: swing_low
        1: swing_high,  0 < 1
        2: swing_low,   2 > 0
        3: swing_high,  3 > 1
        4: swing_low,   4 > 2, 4 < 3
        5: swing_high,  5 > 3
    """
    p = [pt.price for pt in pts]
    types = [pt.pivot_type for pt in pts]

    expected = ["swing_low", "swing_high", "swing_low", "swing_high", "swing_low", "swing_high"]
    if types != expected:
        return False

    if not (p[0] < p[1]):
        return False
    if not (p[2] > p[0]):
        return False
    if not (p[3] > p[1]):
        return False
    if not (p[4] > p[2]):
        return False
    if not (p[4] < p[3]):
        return False
    if not (p[5] > p[3]):
        return False

    bar_span = pts[5].bar_index - pts[0].bar_index
    if bar_span > max_bars or bar_span <= 0:
        return False

    if not _check_convergence(pts, conv_factor * bar_span):
        return False

    return True


# ============================================================
#  4. EPA LINE — FROM POINT 1 THROUGH POINT 4
# ============================================================

def compute_epa_target(pts: List[Pivot]) -> float:
    """
    Draw a line from Point 1 through Point 4 and project it to the
    bar index of Point 5 to get the estimated target price.

    Parameters
    ----------
    pts : List[Pivot]
        Six pivots (0-5).

    Returns
    -------
    float
        Projected target price at Point 5's bar.
    """
    x1, y1 = pts[1].bar_index, pts[1].price
    x4, y4 = pts[4].bar_index, pts[4].price
    x5 = pts[5].bar_index

    if x4 == x1:
        return y1

    slope = (y4 - y1) / (x4 - x1)
    target = y1 + slope * (x5 - x1)
    return round(target, 4)


# ============================================================
#  5. QUALITY SCORE
# ============================================================

def compute_quality_score(pts: List[Pivot]) -> float:
    """
    Score a Wolfe Wave 0-100:
      - Convergence tightness (lines 0-2 and 1-3)      [40 pts]
      - Time symmetry between legs                      [30 pts]
      - Point 5 closeness to line(1,3) trendline        [30 pts]
    """
    score = 0.0

    # Convergence tightness
    result = _line_intersection(
        pts[0].bar_index, pts[0].price, pts[2].bar_index, pts[2].price,
        pts[1].bar_index, pts[1].price, pts[3].bar_index, pts[3].price,
    )
    if result is not None:
        apex_x, _ = result
        pattern_width = pts[5].bar_index - pts[0].bar_index
        if pattern_width > 0:
            distance_ratio = (apex_x - pts[5].bar_index) / pattern_width
            score += max(0, 40 * (1 - distance_ratio / 2))

    # Time symmetry
    legs = [pts[i + 1].bar_index - pts[i].bar_index for i in range(5)]
    if all(l > 0 for l in legs):
        mean_leg = np.mean(legs)
        cv = np.std(legs) / mean_leg if mean_leg > 0 else 1.0
        score += max(0, 30 * (1 - cv))

    # Point 5 closeness to line(1,3)
    x1, y1 = pts[1].bar_index, pts[1].price
    x3, y3 = pts[3].bar_index, pts[3].price
    x5 = pts[5].bar_index
    if x3 != x1:
        slope_13 = (y3 - y1) / (x3 - x1)
        projected_y = y1 + slope_13 * (x5 - x1)
        price_range = max(abs(pts[0].price - pts[5].price), 0.01)
        deviation = abs(pts[5].price - projected_y) / price_range
        score += max(0, 30 * (1 - deviation))

    return round(min(score, 100), 1)


# ============================================================
#  6. HOLLOW CANDLESTICK CHART
# ============================================================

def draw_hollow_candles(ax: plt.Axes, df: pd.DataFrame) -> None:
    """
    Draw hollow candlestick chart using sequential integer x-axis
    to eliminate gaps from weekends and holidays.

    Hollow candle rules:
      - Close > Open  → bullish → hollow body (no fill), green border
      - Close < Open  → bearish → filled body, red
      - Close == Open → doji    → thin line

    Parameters
    ----------
    ax : plt.Axes
        Matplotlib axes to draw on.
    df : pd.DataFrame
        OHLC data with DatetimeIndex.
    """
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    n = len(df)

    body_width = 0.6

    for i in range(n):
        x = i  # sequential index — no calendar gaps
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if c > o:
            body_bottom = o
            body_height = c - o
            edge_color = "#26a69a"
            face_color = "none"
            wick_color = "#26a69a"
        elif c < o:
            body_bottom = c
            body_height = o - c
            edge_color = "#ef5350"
            face_color = "#ef5350"
            wick_color = "#ef5350"
        else:
            body_bottom = o
            body_height = 0
            edge_color = "#888888"
            face_color = "none"
            wick_color = "#888888"

        # Upper wick
        ax.plot([x, x], [max(o, c), h], color=wick_color, linewidth=0.8,
                solid_capstyle="round")
        # Lower wick
        ax.plot([x, x], [l, min(o, c)], color=wick_color, linewidth=0.8,
                solid_capstyle="round")

        # Body
        if body_height > 0:
            rect = mpatches.FancyBboxPatch(
                (x - body_width / 2, body_bottom), body_width, body_height,
                boxstyle="square,pad=0",
                facecolor=face_color,
                edgecolor=edge_color,
                linewidth=1.0,
            )
            ax.add_patch(rect)
        else:
            ax.plot([x - body_width / 2, x + body_width / 2], [o, o],
                    color=edge_color, linewidth=1.0)


def plot_pattern(
    df: pd.DataFrame,
    pivots: List[Pivot],
    pattern: WolfePattern,
    output_dir: str,
    tf_name: str = "",
    tf_interval: str = "1d",
) -> str:
    """
    Generate a hollow candlestick chart with Wolfe Wave overlay
    and EPA target line drawn from Point 1 → Point 4 → projected.

    Parameters
    ----------
    df : pd.DataFrame
        Full OHLC data.
    pivots : List[Pivot]
        All ZigZag pivots.
    pattern : WolfePattern
        Detected pattern.
    output_dir : str
        Save directory.
    tf_name : str
        Timeframe display name for chart title.
    tf_interval : str
        Timeframe interval code for filename (e.g. "1d", "4h").

    Returns
    -------
    str
        Filename of saved chart.
    """
    pts = pattern.points
    color = "#26a69a" if pattern.pattern_type == "Bullish" else "#ef5350"
    label = pattern.pattern_type

    # Chart window (slice of the full DataFrame)
    margin = max(20, (pts[5].bar_index - pts[0].bar_index) // 2)
    start = max(0, pts[0].bar_index - margin)
    end = min(len(df), pts[5].bar_index + margin)
    chart_df = df.iloc[start:end].copy()
    n_bars = len(chart_df)

    # Build a mapping: global bar_index → sequential chart position (0, 1, 2, ...)
    # This eliminates weekend/holiday gaps entirely.
    def to_seq(global_idx: int) -> int:
        """Convert a global df bar_index to a sequential chart x position."""
        return global_idx - start

    fig, ax = plt.subplots(figsize=(16, 8))
    fig.patch.set_facecolor("#1e1e2f")
    ax.set_facecolor("#1e1e2f")

    # --- Hollow candlesticks (already uses sequential 0..n) ---
    draw_hollow_candles(ax, chart_df)

    # --- ZigZag overlay ---
    window_pivots = [p for p in pivots if start <= p.bar_index < end]
    if len(window_pivots) > 1:
        zz_x = [to_seq(p.bar_index) for p in window_pivots]
        zz_prices = [p.price for p in window_pivots]
        ax.plot(zz_x, zz_prices, color="#555555", linewidth=1,
                linestyle="--", alpha=0.4, label="ZigZag")

    # --- Wolfe Wave pattern lines (0→1→2→3→4→5) ---
    ww_x = [to_seq(p.bar_index) for p in pts]
    ww_prices = [p.price for p in pts]
    ax.plot(ww_x, ww_prices, color=color, linewidth=2.5, marker="o",
            markersize=9, markeredgecolor="white", markeredgewidth=1.2,
            zorder=5, label=f"{label} Wolfe Wave")

    # Label each point
    for i, p in enumerate(pts):
        va = "bottom" if p.pivot_type == "swing_high" else "top"
        sign = 1 if p.pivot_type == "swing_high" else -1
        ax.annotate(
            f"{i}", xy=(to_seq(p.bar_index), p.price),
            xytext=(0, sign * 14), textcoords="offset points",
            fontsize=12, fontweight="bold", color="white",
            ha="center", va=va,
            bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="white",
                      alpha=0.9, linewidth=0.8),
        )

    # --- Trendlines: line(0,2) and line(1,3) ---
    for (a, b) in [(0, 2), (1, 3)]:
        xa = to_seq(pts[a].bar_index)
        xb = to_seq(pts[b].bar_index)
        ya = pts[a].price
        yb = pts[b].price
        if xb == xa:
            continue
        slope = (yb - ya) / (xb - xa)
        x_ext = min(to_seq(pts[5].bar_index) + margin // 2, n_bars - 1)
        y_ext = ya + slope * (x_ext - xa)
        ax.plot([xa, x_ext], [ya, y_ext],
                color=color, linewidth=1, linestyle=":", alpha=0.45)

    # --- EPA Target Line: Point 1 → Point 4 → projected ---
    x1_seq = to_seq(pts[1].bar_index)
    y1_val = pts[1].price
    x4_seq = to_seq(pts[4].bar_index)
    y4_val = pts[4].price
    x5_seq = to_seq(pts[5].bar_index)
    if x4_seq != x1_seq:
        slope_epa = (y4_val - y1_val) / (x4_seq - x1_seq)
        x_proj = min(x5_seq + margin // 2, n_bars - 1)
        y_proj = y1_val + slope_epa * (x_proj - x1_seq)
        ax.plot([x1_seq, x_proj], [y1_val, y_proj],
                color="#ffa726", linewidth=2.2, linestyle="--",
                alpha=0.9, label="EPA Line (1→4)")

        # Target price marker
        ax.axhline(y=pattern.target_price, color="#ffa726", linewidth=0.7,
                    linestyle=":", alpha=0.4)
        ax.annotate(
            f"EPA ${pattern.target_price:.2f}",
            xy=(x5_seq, pattern.target_price),
            xytext=(50, 0), textcoords="offset points",
            fontsize=10, color="#ffa726", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#ffa726", lw=1.2),
        )

    # --- X-axis: map sequential positions to date labels ---
    date_labels = chart_df.index.strftime("%Y-%m-%d")
    # Show ~10-15 evenly spaced date ticks to avoid clutter
    tick_step = max(1, n_bars // 12)
    tick_positions = list(range(0, n_bars, tick_step))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([date_labels[i] for i in tick_positions], rotation=30, ha="right")

    # --- Formatting ---
    tf_label = f"  |  TF: {tf_name}" if tf_name else ""
    ax.set_title(
        f"{pattern.ticker} — {label} Wolfe Wave  |  "
        f"Quality: {pattern.quality_score}/100{tf_label}",
        fontsize=15, fontweight="bold", pad=15, color="white",
    )
    ax.set_xlabel("Date", fontsize=10, color="#aaaaaa")
    ax.set_ylabel("Price ($)", fontsize=10, color="#aaaaaa")
    ax.set_xlim(-1, n_bars)

    ax.legend(loc="upper left", fontsize=9, framealpha=0.85,
              facecolor="#2a2a3d", edgecolor="#555555", labelcolor="white")
    ax.grid(True, alpha=0.15, color="#444444")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_color("#333355")

    fig.tight_layout()

    # Save — filename: TICKER_timeframe_DDMMYYYY.png
    date_str = pts[5].date.strftime("%d%m%Y")
    filename = f"{pattern.ticker}_{tf_interval}_{date_str}.png"
    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Also display inline in Colab/Jupyter
    if "ipykernel" in sys.modules or "google.colab" in sys.modules:
        from IPython.display import display, Image as IPImage
        display(IPImage(filename=filepath))

    return filename


# ============================================================
#  7. MAIN SCANNING LOOP
# ============================================================

def scan_ticker(
    ticker: str,
    depth: int,
    period: str,
    interval: str,
    max_bars: int,
    conv_factor: float,
    output_dir: str,
    pattern_filter: str,
    tf_name: str,
) -> List[WolfePattern]:
    """
    Scan a single ticker for Wolfe Wave patterns.

    Parameters
    ----------
    ticker : str
        Stock symbol.
    depth : int
        ZigZag depth.
    period : str
        yfinance period.
    interval : str
        yfinance interval (e.g. "1d", "1h").
    max_bars : int
        Max pattern width.
    conv_factor : float
        Convergence factor.
    output_dir : str
        Chart output directory.
    pattern_filter : str
        "Bullish", "Bearish", or "Both".
    tf_name : str
        Timeframe display name.

    Returns
    -------
    List[WolfePattern]
        Detected patterns.
    """
    log.info(f"Scanning {ticker}...")

    df = fetch_ohlc(ticker, period, interval)
    if df is None:
        return []

    pivots = compute_zigzag(df, depth)
    log.info(f"  {ticker}: {len(df)} bars, {len(pivots)} pivots found")

    if len(pivots) < 6:
        log.info(f"  {ticker}: fewer than 6 pivots — skipping")
        return []

    # Build validator list based on filter
    validators = []
    if pattern_filter in ("Bullish", "Both"):
        validators.append((validate_bullish, "Bullish"))
    if pattern_filter in ("Bearish", "Both"):
        validators.append((validate_bearish, "Bearish"))

    patterns: List[WolfePattern] = []
    seen_keys = set()

    for i in range(len(pivots) - 5):
        window = pivots[i: i + 6]

        for validator, ptype in validators:
            if validator(window, max_bars, conv_factor):
                key = (window[0].bar_index, window[5].bar_index, ptype)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                target = compute_epa_target(window)
                quality = compute_quality_score(window)

                pat = WolfePattern(
                    ticker=ticker,
                    pattern_type=ptype,
                    points=list(window),
                    target_price=target,
                    quality_score=quality,
                )
                patterns.append(pat)

    # --- ONLY KEEP THE MOST RECENT (CURRENT) PATTERN PER TYPE ---
    latest: dict[str, WolfePattern] = {}
    for pat in patterns:
        ptype = pat.pattern_type
        if ptype not in latest or pat.points[5].bar_index > latest[ptype].points[5].bar_index:
            latest[ptype] = pat

    # --- RECENCY FILTER: discard patterns that are too old for this timeframe ---
    max_age_days = RECENCY_MAX_DAYS.get(interval, 90)
    now = pd.Timestamp.now(tz=None)
    current_patterns: List[WolfePattern] = []
    for pat in latest.values():
        pt5_date = pat.points[5].date
        # Strip timezone if present for comparison
        if pt5_date.tzinfo is not None:
            pt5_date = pt5_date.tz_localize(None)
        age_days = (now - pt5_date).days
        if age_days <= max_age_days:
            current_patterns.append(pat)
        else:
            log.info(f"  {ticker}: {pat.pattern_type} pattern skipped — "
                     f"Point 5 is {age_days} days old (max {max_age_days} for {interval})")

    # Plot only the current patterns
    for pat in current_patterns:
        filename = plot_pattern(df, pivots, pat, output_dir, tf_name, interval)
        log.info(f"  ✓ {pat.pattern_type} Wolfe Wave (CURRENT) → {filename}")

    if not current_patterns:
        log.info(f"  {ticker}: no Wolfe Wave patterns found")

    return current_patterns


def print_results(
    all_patterns: List[WolfePattern],
    depth: int,
    tf_name: str,
    n_tickers: int,
    pattern_filter: str,
    tf_interval: str = "1d",
) -> None:
    """Print formatted summary to console."""
    print("\n" + "=" * 64)
    print("  WOLFE WAVE SCANNER RESULTS")
    print(f"  ZigZag Depth: {depth} | Timeframe: {tf_name} | "
          f"Filter: {pattern_filter} | Tickers: {n_tickers}")
    print("=" * 64)

    if not all_patterns:
        print("\n  No Wolfe Wave patterns detected.\n")
        return

    for pat in all_patterns:
        print(f"\nTicker: {pat.ticker}")
        print(f"  Pattern: {pat.pattern_type} Wolfe Wave  (Quality: {pat.quality_score}/100)")
        for i, pt in enumerate(pat.points):
            tag = "  <-- Entry" if i == 5 else ""
            ptype = "High" if pt.pivot_type == "swing_high" else "Low"
            print(f"  Point {i}: {pt.date.strftime('%Y-%m-%d %H:%M')}  "
                  f"${pt.price:.2f} ({ptype}){tag}")
        print(f"  EPA Target (1→4 projection): ${pat.target_price:.2f}")
        date_str = pat.points[5].date.strftime("%d%m%Y")
        print(f"  Chart saved: {pat.ticker}_{tf_interval}_{date_str}.png")
        print("-" * 64)


def export_csv(all_patterns: List[WolfePattern], output_dir: str, filename: str) -> None:
    """Export detected patterns to CSV."""
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Ticker", "Pattern_Type", "Quality_Score",
            "Pt0_Date", "Pt0_Price", "Pt1_Date", "Pt1_Price",
            "Pt2_Date", "Pt2_Price", "Pt3_Date", "Pt3_Price",
            "Pt4_Date", "Pt4_Price", "Pt5_Date", "Pt5_Price",
            "EPA_Target_1to4",
        ])
        for pat in all_patterns:
            row = [pat.ticker, pat.pattern_type, pat.quality_score]
            for pt in pat.points:
                row.extend([pt.date.strftime("%Y-%m-%d %H:%M"), round(pt.price, 4)])
            row.append(round(pat.target_price, 4))
            writer.writerow(row)

    log.info(f"Results exported → {filepath}")
    print(f"\n  CSV exported → {filepath}")


# ============================================================
#  RUN
# ============================================================

def create_zip(output_dir: str, tf_interval: str) -> str:
    """
    Bundle all PNG charts and the CSV into a single ZIP file.

    Parameters
    ----------
    output_dir : str
        Directory containing chart PNGs and CSV.
    tf_interval : str
        Timeframe code used in the zip filename.

    Returns
    -------
    str
        Full path to the created ZIP file.
    """
    timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    zip_name = f"wolfe_waves_{tf_interval}_{timestamp}.zip"
    zip_path = os.path.join(output_dir, zip_name)

    png_files = sorted([f for f in os.listdir(output_dir) if f.endswith(".png")])
    csv_files = sorted([f for f in os.listdir(output_dir) if f.endswith(".csv")])
    all_files = png_files + csv_files

    if not all_files:
        log.warning("No files to zip.")
        return ""

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in all_files:
            fpath = os.path.join(output_dir, fname)
            zf.write(fpath, fname)  # store with flat name, no folder prefix

    print(f"\n  ZIP created: {zip_path}")
    print(f"  Contains {len(png_files)} chart(s) + {len(csv_files)} CSV file(s)")
    return zip_path


def run_scanner():
    """Main entry point — works in both Colab and terminal."""

    print("\n" + "=" * 64)
    print("  ╦ ╦╔═╗╦  ╔═╗╔═╗  ╦ ╦╔═╗╦  ╦╔═╗  ╔═╗╔═╗╔═╗╔╗╔╔╗╔╔═╗╦═╗")
    print("  ║║║║ ║║  ╠╣ ║╣   ║║║╠═╣╚╗╔╝║╣   ╚═╗║  ╠═╣║║║║║║║╣ ╠╦╝")
    print("  ╚╩╝╚═╝╩═╝╚  ╚═╝  ╚╩╝╩ ╩ ╚╝ ╚═╝  ╚═╝╚═╝╩ ╩╝╚╝╝╚╝╚═╝╩╚═")
    print("  v2.1 — Hollow Candles | EPA 1→4 | Multi-TF | ZIP Export")
    print("=" * 64)

    # --- Ask user for options ---
    interval, tf_name, period = ask_timeframe()
    pattern_filter = ask_pattern_type()

    # Dynamic output folder: wolfe_output_{timeframe}_{HHMM}
    time_stamp = datetime.now().strftime("%H%M")
    output_dir = f"{OUTPUT_DIR}_{interval}_{time_stamp}"
    os.makedirs(output_dir, exist_ok=True)

    log.info(f"Scanner starting — {len(TICKERS)} tickers, depth={ZIGZAG_DEPTH}, "
             f"TF={tf_name}, filter={pattern_filter}")
    log.info(f"Output folder: {output_dir}")

    all_patterns: List[WolfePattern] = []

    for ticker in TICKERS:
        try:
            patterns = scan_ticker(
                ticker=ticker,
                depth=ZIGZAG_DEPTH,
                period=period,
                interval=interval,
                max_bars=MAX_PATTERN_BARS,
                conv_factor=CONVERGENCE_FACTOR,
                output_dir=output_dir,
                pattern_filter=pattern_filter,
                tf_name=tf_name,
            )
            all_patterns.extend(patterns)
        except Exception as e:
            log.error(f"{ticker}: unexpected error — {e}")
            continue

    print_results(all_patterns, ZIGZAG_DEPTH, tf_name, len(TICKERS), pattern_filter, interval)

    if all_patterns:
        export_csv(all_patterns, output_dir, CSV_FILENAME)

    total = len(all_patterns)
    log.info(f"Done. {total} pattern(s) found across {len(TICKERS)} tickers.")
    print(f"\n  Total patterns found: {total}")
    print(f"  Charts saved to: {os.path.abspath(output_dir)}/")

    # --- Create ZIP and auto-download in Colab ---
    if total > 0:
        zip_path = create_zip(output_dir, interval)

        if zip_path and ("google.colab" in sys.modules):
            try:
                from google.colab import files as colab_files
                print("\n  Downloading ZIP to your browser...")
                colab_files.download(zip_path)
            except Exception as e:
                print(f"\n  Auto-download failed: {e}")
                print(f"  You can manually download from: {zip_path}")
        elif zip_path and ("ipykernel" in sys.modules):
            print(f"\n  Jupyter detected — download the ZIP from: {zip_path}")
    else:
        print("\n  No patterns found — no ZIP created.")

    print("=" * 64)


# --- Auto-detect environment and run ---
if "ipykernel" in sys.modules or "google.colab" in sys.modules:
    run_scanner()
else:
    if __name__ == "__main__":
        run_scanner()
