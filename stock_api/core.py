import html
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

from .fetchers import (
    get_esb_stock_data,
    get_tpex_stock_data,
    get_twse_stock_data,
)
from .symbols import get_stock_market


TRADING_API_BASE_URL_ENV = "STOCK_TRADING_API_BASE_URL"
SIM_STOCK_LOGIN_URL_ENV = "STOCK_PLATFORM_LOGIN_URL"
SIM_STOCK_ORIGIN_ENV = "STOCK_PLATFORM_ORIGIN"

# Public constants kept for older imports. Request helpers read env vars at
# call time so .env can be loaded after importing stock_api.
TRADING_API_BASE_URL = os.getenv(TRADING_API_BASE_URL_ENV, "").rstrip("/")
SIM_STOCK_LOGIN_URL = os.getenv(SIM_STOCK_LOGIN_URL_ENV, "").strip()
SIM_STOCK_ORIGIN = os.getenv(SIM_STOCK_ORIGIN_ENV, "").rstrip("/")

# Backward-compatible alias used by older scripts in this project.
BASE_URL = TRADING_API_BASE_URL


def _required_env_url(env_name: str) -> str:
    value = os.getenv(env_name, "").strip().rstrip("/")
    if not value:
        raise RuntimeError(
            f"Missing {env_name}. Set it in local .env; internal platform URLs "
            "are intentionally not committed."
        )
    return value


def _trading_endpoint(path: str) -> str:
    base_url = _required_env_url(TRADING_API_BASE_URL_ENV)
    return f"{base_url}/{path.lstrip('/')}"


def _platform_login_url() -> str:
    url = _required_env_url(SIM_STOCK_LOGIN_URL_ENV)
    return f"{url}/"



def _platform_origin() -> str:
    return _required_env_url(SIM_STOCK_ORIGIN_ENV)


@dataclass(frozen=True)
class UserHolding:
    """Normalized user holding from the virtual trading platform."""

    stock_code: str
    shares: int
    stock_name: str = ""
    average_price: float | None = None
    raw: dict[str, Any] | None = None


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _parse_int(value: Any, default: int = 0) -> int:
    if value in (None, ""):
        return default
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_legacy_schema(df):
    legacy_columns = [
        "date",
        "capacity",
        "turnover",
        "high",
        "low",
        "close",
        "change",
        "transaction_volume",
        "stock_code_id",
        "open",
    ]
    return df[legacy_columns].copy()


def get_taiwan_stock_data(stock_code: str, start_date: str, end_date: str):
    """取得股票資訊"""
    market = get_stock_market(stock_code)

    if market == "TWSE":
        return to_legacy_schema(get_twse_stock_data(stock_code, start_date, end_date))
    elif market == "TPEX":
        return to_legacy_schema(get_tpex_stock_data(stock_code, start_date, end_date))
    elif market == "ESB":
        return to_legacy_schema(get_esb_stock_data(stock_code, start_date, end_date))
    else:
        raise ValueError(f"不支援的市場別: {market}")


def Get_User_Stocks(account: str, password: str):
    """取得持有股票"""
    data = {'account': account,
            'password': password
            }
    response = requests.post(_trading_endpoint("get_user_stocks"), data=data)
    result = response.json()
    if(result['result'] == 'success'):
        return result['data']
    return dict([])


def Normalize_User_Stocks(rows: Any) -> list[UserHolding]:
    """Normalize raw holding rows returned by Get_User_Stocks."""

    if isinstance(rows, dict):
        rows = rows.get("data", [])
    if not isinstance(rows, list):
        return []

    holdings: list[UserHolding] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        stock_code = _first_present(
            row,
            (
                "stock_code",
                "stock_code_id",
                "code",
                "stock_id",
                "stock",
            ),
        )
        if stock_code is None:
            continue
        shares = _parse_int(
            _first_present(
                row,
                (
                    "shares",
                    "stock_shares",
                    "quantity",
                    "stock_quantity",
                    "transaction_shares",
                ),
            )
        )
        if shares <= 0:
            continue
        stock_name = str(
            _first_present(
                row,
                (
                    "stock_name",
                    "stock_description",
                    "name",
                    "description",
                ),
            )
            or ""
        )
        average_price = _parse_float(
            _first_present(
                row,
                (
                    "average_price",
                    "avg_price",
                    "avg_cost",
                    "buy_price",
                    "stock_price",
                    "price",
                ),
            )
        )
        holdings.append(
            UserHolding(
                stock_code=str(stock_code),
                shares=shares,
                stock_name=stock_name,
                average_price=average_price,
                raw=row,
            )
        )
    return holdings


def Get_Normalized_User_Stocks(account: str, password: str) -> list[UserHolding]:
    """Fetch current holdings and normalize response fields."""

    return Normalize_User_Stocks(Get_User_Stocks(account, password))


def _extract_csrf_token(page_html: str) -> str:
    match = re.search(
        r'name="csrfmiddlewaretoken"\s+value="([^"]+)"',
        page_html,
    )
    if not match:
        raise RuntimeError("登入頁面找不到 csrf token")
    return match.group(1)


def _html_to_text_lines(page_html: str) -> list[str]:
    text = re.sub(r"<[^>]+>", "\n", page_html)
    text = html.unescape(text)
    return [line.strip() for line in text.splitlines() if line.strip()]


def _parse_money(value: str) -> float:
    cleaned = value.replace("$", "").replace(",", "").strip()
    return float(cleaned)


def Get_User_Account_Summary(account: str, password: str) -> dict[str, Any]:
    """
    從虛擬交易平台網頁查詢帳戶資金摘要。

    交易 API 目前只提供持股、買進、賣出端點；平台網頁登入後的頁首會顯示
    「可用餘額」與「資產總額」，因此這裡以同一組帳密登入網頁並解析該資訊。
    """
    session = requests.Session()

    login_url = _platform_login_url()
    login_response = session.get(login_url, timeout=20)
    login_response.raise_for_status()
    csrf_token = _extract_csrf_token(login_response.text)

    response = session.post(
        login_url,
        data={
            "csrfmiddlewaretoken": csrf_token,
            "next": "/stock/quote/",
            "account": account,
            "password": password,
        },
        headers={
            "Origin": _platform_origin(),
            "Referer": login_url,
        },
        timeout=20,
        allow_redirects=True,
    )
    response.raise_for_status()

    lines = _html_to_text_lines(response.text)
    summary: dict[str, Any] = {}
    label_to_key = {
        "可用餘額": "available_balance",
        "資產總額": "total_assets",
    }

    for idx, line in enumerate(lines):
        key = label_to_key.get(line)
        if key is None or idx + 1 >= len(lines):
            continue
        try:
            summary[key] = _parse_money(lines[idx + 1])
        except ValueError:
            continue

    if not summary:
        raise RuntimeError("登入成功但無法解析可用餘額 / 資產總額")

    return summary


# 預約購入股票
def Buy_Stock(account, password, stock_code, stock_shares, stock_price):
    """預約購入股票"""
    print('Buying stock...')
    data = {'account': account,
            'password': password,
            'stock_code': stock_code,
            'stock_shares': stock_shares,
            'stock_price': stock_price}
    
    response = requests.post(_trading_endpoint("buy"), data=data)
    result = response.json()
    print('Result: ' + result['result'] + "\nStatus: " + result['status'])
    return result['result'] == 'success'

# 預約售出股票
def Sell_Stock(account, password, stock_code, stock_shares, stock_price):
    """預約售出股票"""
    print('Selling stock...')
    data = {'account': account,
            'password': password,
            'stock_code': stock_code,
            'stock_shares': stock_shares,
            'stock_price': stock_price}
    response = requests.post(_trading_endpoint("sell"), data=data)
    result = response.json()
    print('Result: ' + result['result'] + "\nStatus: " + result['status'])
    return result['result'] == 'success'
