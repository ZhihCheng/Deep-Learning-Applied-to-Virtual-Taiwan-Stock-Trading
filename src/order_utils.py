"""order_utils.py — 共用委託計算工具函式

提供台股跳動單位（Tick Size）、手續費、證交稅與淨現金異動的計算函式。
由 manual_order.py、portfolio_trade.py 與 quick_trade.py 共同 import。
"""
from __future__ import annotations

import math

__all__ = [
    "tick_size",
    "round_to_tick",
    "is_valid_tick",
    "estimate_fee",
    "estimate_tax",
    "estimate_cash_change",
    "LOT_SIZE",
]

LOT_SIZE: int = 1000
"""台灣股市一張 = 1000 股"""


def tick_size(price: float) -> float:
    """回傳台股合法報價跳動單位（依交易所規定）。

    價格區間       跳動單位
    ----------    --------
    < 10          0.01
    10 ~ 50       0.05
    50 ~ 100      0.10
    100 ~ 500     0.50
    500 ~ 1000    1.00
    >= 1000       5.00
    """
    if price < 10:
        return 0.01
    if price < 50:
        return 0.05
    if price < 100:
        return 0.1
    if price < 500:
        return 0.5
    if price < 1000:
        return 1.0
    return 5.0


def round_to_tick(price: float, side: str) -> float:
    """將委託價格取整至合法跳動單位。

    Args:
        price: 原始目標價格。
        side:  ``"buy"`` 或 ``"sell"``。
               買單向下取（確保不超過目標價）；賣單向上取（確保不低於目標價）。

    Returns:
        取整後的合法委託限價。
    """
    step = tick_size(price)
    # 解決浮點數精度問題 (如 33.30 / 0.05 = 665.9999999999999)
    units = round(price / step, 6)
    if side == "buy":
        return math.floor(units) * step
    return math.ceil(units) * step


def is_valid_tick(price: float) -> bool:
    """檢查價格是否已對齊合法跳動單位（供手動輸入驗證）。"""
    step = tick_size(price)
    units = price / step
    return math.isclose(units, round(units), abs_tol=1e-8)


def estimate_fee(principal: float) -> float:
    """計算買賣手續費（0.1425%，最低 20 元）。

    Args:
        principal: 委託金額（限價 × 股數）。

    Returns:
        手續費（元）。
    """
    return max(20.0, principal * 0.001425)


def estimate_tax(principal: float, side: str) -> float:
    """計算證券交易稅（賣出 0.3%；買入免稅）。

    Args:
        principal: 委託金額。
        side:      ``"buy"`` 或 ``"sell"``。

    Returns:
        交易稅（元）。買入時固定回傳 0.0。
    """
    return principal * 0.003 if side == "sell" else 0.0


def estimate_cash_change(
    principal: float,
    fee: float,
    tax: float,
    side: str,
) -> float:
    """計算一筆委託對現金的淨影響（正值 = 現金增加，負值 = 現金減少）。

    Args:
        principal: 委託金額（限價 × 股數）。
        fee:       手續費。
        tax:       證交稅。
        side:      ``"buy"`` 或 ``"sell"``。

    Returns:
        現金淨變動（元）。
        買入：``-(principal + fee)``
        賣出：``+(principal - fee - tax)``
    """
    if side == "buy":
        return -(principal + fee)
    return principal - fee - tax
