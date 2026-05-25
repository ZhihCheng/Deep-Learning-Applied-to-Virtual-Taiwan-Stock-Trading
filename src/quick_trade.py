"""quick_trade.py — 快速預設交易指令

提供兩個一鍵式預設操作，方便每日快速下單：

  sell-all-high   以 Yahoo 最新日線 HIGH 賣出帳戶中所有持股全部張數。
  buy-top5-low    以現有可用餘額全數買入動能最高前 N 檔股票，委託限價為日線 LOW。
  buy-limit-up-low 以現有可用餘額買入今日觸及漲停的股票，委託限價為日線 LOW。

典型用法（Dry-run）：
    python src/quick_trade.py sell-all-high
    python src/quick_trade.py buy-top5-low
    python src/quick_trade.py buy-limit-up-low

正式送單：
    python src/quick_trade.py sell-all-high --execute --yes
    python src/quick_trade.py buy-top5-low  --execute --yes
    python src/quick_trade.py buy-limit-up-low --execute --yes
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stock_api import (  # noqa: E402
    Buy_Stock,
    Get_Normalized_User_Stocks,
    Get_User_Account_Summary,
    Sell_Stock,
    UserHolding,
    get_taiwan_stock_data,
    get_stock_market,
)
from order_utils import (  # noqa: E402
    LOT_SIZE,
    estimate_cash_change,
    estimate_fee,
    estimate_tax,
    round_to_tick,
    tick_size,
)

# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
DEFAULT_LOG_DIR = ROOT_DIR / "reports"
DEFAULT_STOCK_FILE = ROOT_DIR / "Taiwan_Stock_Universe_1000.md"
DEFAULT_SYMBOL_MAP = ROOT_DIR / "stock_api" / "stock_symbol_map.json"


# ---------------------------------------------------------------------------
# 通用顯示工具
# ---------------------------------------------------------------------------


def display_width(value: object) -> int:
    """計算終端顯示寬度（CJK 全形佔 2 格）。"""
    text = "" if value is None else str(value)
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def pad_cell(value: object, width: int, *, align: str = "left") -> str:
    text = "" if value is None else str(value)
    padding = max(width - display_width(text), 0)
    if align == "right":
        return (" " * padding) + text
    return text + (" " * padding)


def print_table(
    rows: list[dict[str, object]],
    columns: list[tuple[str, str]],
    *,
    right_align: set[str] | None = None,
) -> None:
    """印出終端對齊表格（支援中文全形字元）。"""
    right_align = right_align or set()
    if not rows:
        print("(無資料)")
        return
    widths: dict[str, int] = {}
    for key, header in columns:
        widths[key] = display_width(header)
        for row in rows:
            widths[key] = max(widths[key], display_width(row.get(key, "")))

    def render_row(row: dict[str, object], *, header: bool = False) -> str:
        cells = []
        for key, label in columns:
            align = "left" if header or key not in right_align else "right"
            cells.append(pad_cell(label if header else row.get(key, ""), widths[key], align=align))
        return " | ".join(cells)

    print(render_row({}, header=True))
    print("-+-".join("-" * widths[key] for key, _ in columns))
    for row in rows:
        print(render_row(row))


def format_money(value: float) -> str:
    return f"{value:,.0f}"


def confirm(prompt: str) -> bool:
    answer = input(f"{prompt} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


# ---------------------------------------------------------------------------
# 帳號載入
# ---------------------------------------------------------------------------


def load_credentials() -> tuple[str, str]:
    load_dotenv(ROOT_DIR / ".env")
    account = os.getenv("STOCK_API_ACCOUNT", "").strip()
    password = os.getenv("STOCK_API_PASSWORD", "").strip()
    if not account or not password:
        raise RuntimeError(
            "Missing STOCK_API_ACCOUNT or STOCK_API_PASSWORD in .env"
        )
    return account, password


# ---------------------------------------------------------------------------
# Yahoo Finance 日線工具
# ---------------------------------------------------------------------------


def yahoo_symbol_for(stock_code: str) -> str:
    """轉換台股代號為 Yahoo Finance ticker。"""
    market = get_stock_market(stock_code)
    if market == "TPEX":
        return f"{stock_code}.TWO"
    if market in {"TWSE", "ETF"}:
        return f"{stock_code}.TW"
    raise ValueError(f"{stock_code} market {market!r} 不支援 Yahoo Finance 查詢")


def get_latest_daily_row(stock_code: str, lookback_days: int) -> dict[str, Any]:
    """從官方日線資料取得最近一個交易日的 OHLC。"""
    end = date.today()
    start = end - timedelta(days=lookback_days)
    df = get_taiwan_stock_data(
        stock_code,
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
    )
    if df.empty:
        raise RuntimeError(f"找不到 {stock_code} 的市場資料")
    row = df.sort_values("date").iloc[-1]
    raw_date = row["date"]
    return {
        "date": str(raw_date.date() if hasattr(raw_date, "date") else raw_date),
        "low": float(row["low"]),
        "high": float(row["high"]),
        "close": float(row["close"]),
        "source": "official_daily",
    }


def get_yahoo_daily_row(stock_code: str, lookback_days: int) -> dict[str, Any]:
    """從 Yahoo Finance 日線 API 取得最近一個交易日的 OHLC（較快，無需官方爬蟲等待）。"""
    yahoo_symbol = yahoo_symbol_for(stock_code)
    response = requests.get(
        YAHOO_CHART_URL.format(symbol=yahoo_symbol),
        params={"range": f"{lookback_days}d", "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    raw = response.json()
    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError(f"{stock_code} Yahoo 日線無資料")

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    timestamps = result.get("timestamp") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    rows = []
    for ts, high, low, close, vol in zip(timestamps, highs, lows, closes, volumes):
        if high is None or low is None or close is None:
            continue
        local_dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(TAIPEI_TZ)
        rows.append({
            "date": local_dt.date(),
            "high": round(float(high), 2),
            "low": round(float(low), 2),
            "close": round(float(close), 2),
            "volume": float(vol or 0),
        })

    if not rows:
        raise RuntimeError(f"{stock_code} Yahoo 日線無可用 bar")

    # 取最後一個交易日
    latest = rows[-1]
    return {
        "date": str(latest["date"]),
        "low": latest["low"],
        "high": latest["high"],
        "close": latest["close"],
        "volume": latest["volume"],
        "source": f"yahoo_daily:{yahoo_symbol}",
    }


# ---------------------------------------------------------------------------
# 資料結構
# ---------------------------------------------------------------------------


@dataclass
class QuickOrderResult:
    """一筆快速下單的執行結果與費用明細。"""

    side: str
    stock_code: str
    stock_name: str
    lots: int
    limit_price: float
    latest_date: str
    latest_high: float
    latest_low: float
    latest_close: float
    data_source: str
    estimated_principal: float
    estimated_fee: float
    estimated_tax: float
    estimated_cash_change: float
    executed: bool = False
    success: bool | None = None


# ---------------------------------------------------------------------------
# ① sell-all-high：以日線 HIGH 賣出全部持股
# ---------------------------------------------------------------------------


def _fetch_sell_plan(
    holding: UserHolding,
    lookback_days: int,
    price_buffer_pct: float,
) -> QuickOrderResult:
    """為單一持股建立賣出計畫（含 Yahoo 日線查詢）。"""
    market_row = get_yahoo_daily_row(holding.stock_code, lookback_days)
    target_price = market_row["high"] * (1 + price_buffer_pct / 100)
    limit_price = round_to_tick(target_price, "sell")
    lots = holding.shares  # 已是張數（portfolio_trade 的 UserHolding.shares 為張數）
    principal = limit_price * lots * LOT_SIZE
    fee = estimate_fee(principal)
    tax = estimate_tax(principal, "sell")
    cash_change = estimate_cash_change(principal, fee, tax, "sell")
    return QuickOrderResult(
        side="sell",
        stock_code=holding.stock_code,
        stock_name=holding.stock_name,
        lots=lots,
        limit_price=limit_price,
        latest_date=market_row["date"],
        latest_high=market_row["high"],
        latest_low=market_row["low"],
        latest_close=market_row["close"],
        data_source=market_row["source"],
        estimated_principal=principal,
        estimated_fee=fee,
        estimated_tax=tax,
        estimated_cash_change=cash_change,
    )


def build_sell_all_high_plans(
    holdings: list[UserHolding],
    lookback_days: int,
    price_buffer_pct: float,
    workers: int = 4,
) -> list[QuickOrderResult]:
    """平行為所有持股建立賣出計畫。"""
    if not holdings:
        return []
    plans: list[QuickOrderResult] = []
    errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_holding = {
            executor.submit(_fetch_sell_plan, h, lookback_days, price_buffer_pct): h
            for h in holdings
        }
        for future in concurrent.futures.as_completed(future_to_holding):
            holding = future_to_holding[future]
            try:
                plans.append(future.result())
            except Exception as exc:
                errors.append(f"  ❌ {holding.stock_code} {holding.stock_name}: {exc}")

    if errors:
        print("\n以下股票無法取得市場資料（將跳過）：")
        for err in errors:
            print(err)

    return plans


# ---------------------------------------------------------------------------
# ② buy-top5-low：動能選股後以日線 LOW 全額買入
# ---------------------------------------------------------------------------


def _load_stock_codes(stock_file: Path) -> list[str]:
    """從 Taiwan_Stock_Universe_1000.md 解析股票代號。

    支援以下三種格式（自動判斷）：
      - 編號清單：``1. 0050 元大台灣50``
      - Markdown 表格：``| 2330 | 台積電 | ...``
      - 純代號行：``2330``
    """
    import re

    codes: list[str] = []
    # 4~6 位數字，且不是純粹的序號（後面跟著 "." 或 "." 之後有內容）
    code_pattern = re.compile(r"^\d{4,6}$")

    with stock_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(">"):
                continue

            # ① 編號清單格式：「N. CODE 名稱」
            #    e.g. "1. 0050 元大台灣50"  或 "10. 006208 富邦台50"
            numbered = re.match(r"^\d+\.\s+(\d{4,6})\b", line)
            if numbered:
                codes.append(numbered.group(1))
                continue

            # ② Markdown 表格格式：「| CODE | ... |」
            if line.startswith("|"):
                parts = [p.strip() for p in line.split("|")]
                for part in parts:
                    if code_pattern.match(part):
                        codes.append(part)
                        break
                continue

            # ③ 純代號行
            if code_pattern.match(line):
                codes.append(line)

    return list(dict.fromkeys(codes))  # 去重並保序



def _fetch_momentum_score(
    stock_code: str,
    lookback_days: int,
    retries: int = 3,
) -> dict[str, Any] | None:
    """從 Yahoo 取得日線並計算動能分數。失敗時回傳 None。"""
    try:
        yahoo_symbol = yahoo_symbol_for(stock_code)
    except ValueError:
        return None

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    params = {"range": "6mo", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception:
            time.sleep(1.0)

    if raw is None:
        return None

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        return None

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes_raw = quote.get("close") or []
    highs_raw = quote.get("high") or []
    lows_raw = quote.get("low") or []
    timestamps = result.get("timestamp") or []
    volumes_raw = quote.get("volume") or []

    rows = []
    for ts, close, high, low, vol in zip(timestamps, closes_raw, highs_raw, lows_raw, volumes_raw):
        if close is None:
            continue
        rows.append({
            "close": round(float(close), 2),
            "high": round(float(high), 2) if high is not None else round(float(close), 2),
            "low": round(float(low), 2) if low is not None else round(float(close), 2),
            "volume": float(vol or 0),
        })

    if len(rows) < 21:
        return None

    closes = [r["close"] for r in rows]
    volumes = [r["volume"] for r in rows]
    latest_price = closes[-1]
    latest_high = rows[-1]["high"]
    latest_low = rows[-1]["low"]

    # 動能分數計算（與 manual_trade.py 一致）
    def pct(c, p):
        return c / p - 1.0 if p != 0 else 0.0

    ret_5d = pct(latest_price, closes[-6]) if len(closes) >= 6 else 0.0
    ret_20d = pct(latest_price, closes[-21]) if len(closes) >= 21 else 0.0
    ret_60d = pct(latest_price, closes[-61]) if len(closes) >= 61 else 0.0
    avg_vol20 = sum(volumes[-20:]) / 20 if len(volumes) >= 20 else 1.0
    vol_ratio = (volumes[-1] / avg_vol20) if avg_vol20 else 0.0
    ma20 = sum(closes[-20:]) / 20
    above_ma20 = latest_price > ma20

    score = (
        ret_20d * 0.55
        + ret_5d * 0.25
        + ret_60d * 0.15
        + (min(vol_ratio, 3.0) - 1.0) * 0.02
    )
    if above_ma20:
        score += 0.03

    # 最新日線 HIGH / LOW / CLOSE
    return {
        "stock_code": stock_code,
        "yahoo_symbol": yahoo_symbol,
        "latest_price": latest_price,
        "latest_high": latest_high,
        "latest_low": latest_low,
        "latest_date": str(
            datetime.fromtimestamp(int(timestamps[-1]), tz=timezone.utc)
            .astimezone(TAIPEI_TZ)
            .date()
        ),
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "ret_60d": ret_60d,
        "vol_ratio": vol_ratio,
        "above_ma20": above_ma20,
        "score": score,
        "source": f"yahoo_daily:{yahoo_symbol}",
    }


def select_top_stocks(
    codes: list[str],
    limit: int,
    min_score: float,
    lookback_days: int,
    workers: int,
) -> list[dict[str, Any]]:
    """平行計算動能分數並選出前 N 檔。"""
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_momentum_score, code, lookback_days): code for code in codes}
        done = 0
        total = len(codes)
        for future in concurrent.futures.as_completed(futures):
            done += 1
            if done % 50 == 0 or done == total:
                print(f"\r  掃描股票池進度：{done}/{total}", end="", flush=True)
            try:
                data = future.result()
            except Exception:
                data = None
            if data is not None and data["score"] >= min_score:
                results.append(data)
    print()  # 換行

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]


# ---------------------------------------------------------------------------
# ③ buy-limit-up-low：掃描今日漲停股並以日線 LOW 全額買入
# ---------------------------------------------------------------------------


def _fetch_limit_up_status(
    stock_code: str,
    lookback_days: int = 5,
    retries: int = 3,
) -> dict[str, Any] | None:
    """判斷今日是否觸發漲停。回傳 None 表示未觸發或獲取失敗。"""
    try:
        yahoo_symbol = yahoo_symbol_for(stock_code)
    except ValueError:
        return None

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    params = {"range": f"{lookback_days}d", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception:
            time.sleep(1.0)

    if raw is None:
        return None

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        return None

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes_raw = quote.get("close") or []
    highs_raw = quote.get("high") or []
    lows_raw = quote.get("low") or []
    timestamps = result.get("timestamp") or []

    rows = []
    for ts, close, high, low in zip(timestamps, closes_raw, highs_raw, lows_raw):
        if close is None:
            continue
        rows.append({
            "close": round(float(close), 2),
            "high": round(float(high), 2) if high is not None else round(float(close), 2),
            "low": round(float(low), 2) if low is not None else round(float(close), 2),
            "date": datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(TAIPEI_TZ).date(),
        })

    if len(rows) < 2:
        return None

    latest = rows[-1]
    prev = rows[-2]

    # 判斷是否觸發漲停（今日最高價 >= 昨日收盤價 * 1.095）
    limit_up_price = prev["close"] * 1.095
    if latest["high"] >= limit_up_price:
        return {
            "stock_code": stock_code,
            "yahoo_symbol": yahoo_symbol,
            "latest_price": latest["close"],
            "latest_high": latest["high"],
            "latest_low": latest["low"],
            "latest_date": str(latest["date"]),
            "source": f"yahoo_daily:{yahoo_symbol}",
            "score": latest["high"] / prev["close"] - 1.0,  # 用當日最高漲幅作為分數排序
        }
    return None


def select_limit_up_stocks(
    codes: list[str],
    limit: int,
    workers: int,
) -> list[dict[str, Any]]:
    """平行掃描並選出今日觸及漲停的股票。"""
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_limit_up_status, code): code for code in codes}
        done = 0
        total = len(codes)
        for future in concurrent.futures.as_completed(futures):
            done += 1
            if done % 50 == 0 or done == total:
                print(f"\r  掃描股票池進度：{done}/{total}", end="", flush=True)
            try:
                data = future.result()
            except Exception:
                data = None
            if data is not None:
                results.append(data)
    print()

    # 依漲停強度排序
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]


def build_buy_plans(
    selected: list[dict[str, Any]],
    available_balance: float,
    limit: int,
    price_buffer_pct: float,
) -> list[QuickOrderResult]:
    """依可用餘額平均分配，為每檔建立買入計畫。"""
    n = len(selected)
    if n == 0:
        return []

    per_stock_budget = available_balance / n
    plans: list[QuickOrderResult] = []

    for data in selected:
        target_price = data["latest_low"] * (1 - price_buffer_pct / 100)
        limit_price = round_to_tick(target_price, "buy")
        if limit_price <= 0:
            continue
        # 計算可買張數（向下取整）
        cost_per_lot = limit_price * LOT_SIZE * (1 + 0.001425)  # 含手續費估算
        lots = max(1, math.floor(per_stock_budget / cost_per_lot))

        principal = limit_price * lots * LOT_SIZE
        fee = estimate_fee(principal)
        tax = estimate_tax(principal, "buy")
        cash_change = estimate_cash_change(principal, fee, tax, "buy")

        plans.append(QuickOrderResult(
            side="buy",
            stock_code=data["stock_code"],
            stock_name=data.get("name", ""),
            lots=lots,
            limit_price=limit_price,
            latest_date=data["latest_date"],
            latest_high=data["latest_high"],
            latest_low=data["latest_low"],
            latest_close=data["latest_price"],
            data_source=data["source"],
            estimated_principal=principal,
            estimated_fee=fee,
            estimated_tax=tax,
            estimated_cash_change=cash_change,
        ))

    return plans


# ---------------------------------------------------------------------------
# 印出計畫
# ---------------------------------------------------------------------------


def print_plans(plans: list[QuickOrderResult], as_json: bool) -> None:
    if as_json:
        print(json.dumps([asdict(p) for p in plans], ensure_ascii=False, indent=2))
        return
    if not plans:
        print("（無下單計畫）")
        return

    table_rows = [
        {
            "side": p.side.upper(),
            "stock_code": p.stock_code,
            "stock_name": p.stock_name,
            "lots": f"{p.lots:,}",
            "limit": f"{p.limit_price:.2f}",
            "high": f"{p.latest_high:.2f}",
            "low": f"{p.latest_low:.2f}",
            "close": f"{p.latest_close:.2f}",
            "principal": format_money(p.estimated_principal),
            "fee": format_money(p.estimated_fee),
            "tax": format_money(p.estimated_tax),
            "net": format_money(abs(p.estimated_cash_change)),
            "date": p.latest_date,
            "executed": str(p.executed),
            "success": "" if p.success is None else str(p.success),
        }
        for p in plans
    ]
    print_table(
        table_rows,
        [
            ("side", "方向"),
            ("stock_code", "代號"),
            ("stock_name", "名稱"),
            ("lots", "張數"),
            ("limit", "委託限價"),
            ("high", "日線HIGH"),
            ("low", "日線LOW"),
            ("close", "收盤"),
            ("principal", "委託金額"),
            ("fee", "手續費"),
            ("tax", "稅"),
            ("net", "淨現金異動"),
            ("date", "資料日期"),
            ("executed", "已送單"),
            ("success", "結果"),
        ],
        right_align={"lots", "limit", "high", "low", "close", "principal", "fee", "tax", "net"},
    )

    total_net = sum(abs(p.estimated_cash_change) for p in plans)
    side = plans[0].side if plans else ""
    label = "估計支出合計" if side == "buy" else "估計收入合計"
    print(f"\n{label}：{format_money(total_net)} 元  （共 {len(plans)} 檔）")


# ---------------------------------------------------------------------------
# 執行送單
# ---------------------------------------------------------------------------


def execute_plans(
    plans: list[QuickOrderResult],
    account: str,
    password: str,
) -> list[QuickOrderResult]:
    """送出所有計畫委託並回傳附有執行結果的新清單。"""
    executed: list[QuickOrderResult] = []
    for plan in plans:
        if plan.side == "sell":
            success = Sell_Stock(account, password, plan.stock_code, plan.lots, plan.limit_price)
        else:
            success = Buy_Stock(account, password, plan.stock_code, plan.lots, plan.limit_price)
        plan_dict = asdict(plan)
        plan_dict["executed"] = True
        plan_dict["success"] = success
        executed.append(QuickOrderResult(**plan_dict))
    return executed


# ---------------------------------------------------------------------------
# 日誌寫入
# ---------------------------------------------------------------------------


def write_log(
    command: str,
    plans: list[QuickOrderResult],
    execute: bool,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "execute": execute,
        "count": len(plans),
        "plans": [asdict(p) for p in plans],
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI 解析
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "快速預設交易指令。\n"
            "  sell-all-high：以 Yahoo 日線 HIGH 賣出所有持股全部張數。\n"
            "  buy-top5-low ：以現有餘額全數買入動能最高前 N 檔，委託限價為日線 LOW。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = parser.add_subparsers(dest="command", required=True)

    # -- sell-all-high -------------------------------------------------------
    sell = subs.add_parser(
        "sell-all-high",
        help="以 Yahoo 日線 HIGH 賣出帳戶所有持股全部張數",
    )
    sell.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="查詢日線的追溯天數（預設 14 天）",
    )
    sell.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 HIGH 上方加價的百分比（預設 0.0，即直接用 HIGH）",
    )
    sell.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    sell.add_argument(
        "--execute",
        action="store_true",
        help="實際送出賣單（未加此參數為 Dry-run）",
    )
    sell.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    sell.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    sell.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_sell_TIMESTAMP.json）",
    )

    # -- buy-top5-low --------------------------------------------------------
    buy = subs.add_parser(
        "buy-top5-low",
        help="以現有餘額全數買入動能最高前 N 檔，委託限價為日線 LOW",
    )
    buy.add_argument(
        "--limit",
        type=int,
        default=5,
        help="選股檔數上限（預設 5）",
    )
    buy.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="股票池清單檔案路徑",
    )
    buy.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="查詢日線的追溯天數（預設 14 天）",
    )
    buy.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 LOW 下方折讓的百分比（預設 0.0，即直接用 LOW）",
    )
    buy.add_argument(
        "--min-score",
        type=float,
        default=0.08,
        help="最低動能分數門檻（預設 0.08）",
    )
    buy.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    buy.add_argument(
        "--execute",
        action="store_true",
        help="實際送出買單（未加此參數為 Dry-run）",
    )
    buy.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    buy.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    buy.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_buy_TIMESTAMP.json）",
    )

    # -- buy-limit-up-low ----------------------------------------------------
    buylimit = subs.add_parser(
        "buy-limit-up-low",
        help="以現有餘額買入今日觸及漲停的股票，委託限價為日線 LOW",
    )
    buylimit.add_argument(
        "--limit",
        type=int,
        default=5,
        help="選股檔數上限（預設 5）",
    )
    buylimit.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="股票池清單檔案路徑",
    )
    buylimit.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 LOW 下方折讓的百分比（預設 0.0，即直接用 LOW）",
    )
    buylimit.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    buylimit.add_argument(
        "--execute",
        action="store_true",
        help="實際送出買單（未加此參數為 Dry-run）",
    )
    buylimit.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    buylimit.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    buylimit.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_buy_limit_TIMESTAMP.json）",
    )

    return parser


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()
    account, password = load_credentials()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # =========================================================
    # sell-all-high
    # =========================================================
    if args.command == "sell-all-high":
        print("📋 查詢目前帳戶持倉...")
        holdings = Get_Normalized_User_Stocks(account, password)
        if not holdings:
            print("目前帳戶沒有任何持股。")
            return

        print(f"  找到 {len(holdings)} 檔持股，開始查詢 Yahoo 日線 HIGH...")
        plans = build_sell_all_high_plans(
            holdings,
            lookback_days=args.lookback_days,
            price_buffer_pct=args.price_buffer_pct,
            workers=args.workers,
        )

        if not plans:
            print("無法取得任何持股的市場資料，操作取消。")
            return

        print()
        print("=" * 60)
        print("📊 賣出計畫預覽（以 Yahoo 日線 HIGH 委託）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        if args.execute:
            if not args.yes and not confirm("⚠️  確認送出以上所有賣單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n✅ 送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("ℹ️  Dry-run 模式：加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_sell_{timestamp}.json"
        write_log("sell-all-high", plans, args.execute, log_path)
        print(f"\n📝 日誌已寫入：{log_path}")

    # =========================================================
    # buy-top5-low
    # =========================================================
    elif args.command == "buy-top5-low":
        # 1. 查詢可用餘額
        print("💰 查詢帳戶可用餘額...")
        try:
            summary = Get_User_Account_Summary(account, password)
            available_balance = float(summary.get("available_balance", 0))
            print(f"  可用餘額：{format_money(available_balance)} 元")
        except Exception as exc:
            print(f"  ⚠️  無法查詢帳戶餘額（{exc}）")
            print("  請確認平台連線後再執行，或使用 portfolio_trade.py 手動分批買入。")
            return

        if available_balance <= 0:
            print("可用餘額不足，無法執行買入操作。")
            return

        # 2. 載入股票池
        stock_file = args.stock_file
        if not stock_file.exists():
            print(f"找不到股票池檔案：{stock_file}")
            return
        codes = _load_stock_codes(stock_file)
        print(f"\n📂 股票池：{len(codes)} 檔股票（來源：{stock_file.name}）")
        print(f"🔍 掃描動能分數，選取前 {args.limit} 檔（最低分數門檻：{args.min_score}）...")

        # 3. 選股
        selected = select_top_stocks(
            codes,
            limit=args.limit,
            min_score=args.min_score,
            lookback_days=args.lookback_days,
            workers=args.workers,
        )

        if not selected:
            print("沒有股票通過動能分數門檻，操作取消。")
            return

        print(f"\n  ✅ 選出 {len(selected)} 檔股票：")
        for i, s in enumerate(selected, 1):
            print(
                f"  {i}. {s['stock_code']}  score={s['score']:.4f}  "
                f"HIGH={s['latest_high']:.2f}  LOW={s['latest_low']:.2f}  "
                f"CLOSE={s['latest_price']:.2f}  日期={s['latest_date']}"
            )

        # 4. 建立買入計畫
        plans = build_buy_plans(
            selected,
            available_balance=available_balance,
            limit=args.limit,
            price_buffer_pct=args.price_buffer_pct,
        )

        if not plans:
            print("無法建立任何有效的買入計畫。")
            return

        print()
        print("=" * 60)
        print("📊 買入計畫預覽（以 Yahoo 日線 LOW 委託，餘額均分）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        # 5. 送單
        if args.execute:
            if not args.yes and not confirm("⚠️  確認送出以上所有買單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n✅ 送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("ℹ️  Dry-run 模式：加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_buy_{timestamp}.json"
        write_log("buy-top5-low", plans, args.execute, log_path)
        print(f"\n📝 日誌已寫入：{log_path}")

    # =========================================================
    # buy-limit-up-low
    # =========================================================
    elif args.command == "buy-limit-up-low":
        # 1. 查詢可用餘額
        print("💰 查詢帳戶可用餘額...")
        try:
            summary = Get_User_Account_Summary(account, password)
            available_balance = float(summary.get("available_balance", 0))
            print(f"  可用餘額：{format_money(available_balance)} 元")
        except Exception as exc:
            print(f"  ⚠️  無法查詢帳戶餘額（{exc}）")
            return

        if available_balance <= 0:
            print("可用餘額不足，無法執行買入操作。")
            return

        # 2. 載入股票池
        stock_file = args.stock_file
        if not stock_file.exists():
            print(f"找不到股票池檔案：{stock_file}")
            return
        codes = _load_stock_codes(stock_file)
        print(f"\n📂 股票池：{len(codes)} 檔股票（來源：{stock_file.name}）")
        print(f"🔍 掃描今日漲停股票，選取前 {args.limit} 檔...")

        # 3. 選股
        selected = select_limit_up_stocks(
            codes,
            limit=args.limit,
            workers=args.workers,
        )

        if not selected:
            print("今日股票池內沒有觸發漲停的股票，操作取消。")
            return

        print(f"\n  ✅ 選出 {len(selected)} 檔漲停股票：")
        for i, s in enumerate(selected, 1):
            print(
                f"  {i}. {s['stock_code']}  漲幅={s['score']*100:.2f}%  "
                f"HIGH={s['latest_high']:.2f}  LOW={s['latest_low']:.2f}  "
                f"CLOSE={s['latest_price']:.2f}  日期={s['latest_date']}"
            )

        # 4. 建立買入計畫
        plans = build_buy_plans(
            selected,
            available_balance=available_balance,
            limit=args.limit,
            price_buffer_pct=args.price_buffer_pct,
        )

        if not plans:
            print("無法建立任何有效的買入計畫。")
            return

        print()
        print("=" * 60)
        print("📊 買入計畫預覽（以 Yahoo 日線 LOW 委託，餘額均分）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        # 5. 送單
        if args.execute:
            if not args.yes and not confirm("⚠️  確認送出以上所有買單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n✅ 送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("ℹ️  Dry-run 模式：加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_buy_limit_{timestamp}.json"
        write_log("buy-limit-up-low", plans, args.execute, log_path)
        print(f"\n📝 日誌已寫入：{log_path}")


if __name__ == "__main__":
    main()
