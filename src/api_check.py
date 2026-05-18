"""
API 健康檢查腳本

執行方式：
    python src/api_check.py

檢查項目：
    1. TWSE（上市）資料 API
    2. TPEX（上櫃）資料 API
    3. 虛擬交易平台 API（查倉位）

說明：
    每項只抓 1 個月的資料做最小測試，不做完整下載。
    確認全部 PASS 後，再執行 data_collector.py 正式下載。
"""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv  # pip install python-dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from stock_api import get_taiwan_stock_data, Get_User_Stocks

ACCOUNT  = os.getenv("STOCK_API_ACCOUNT", "")
PASSWORD = os.getenv("STOCK_API_PASSWORD", "")

PASS = "✅ PASS"
FAIL = "❌ FAIL"

results: list[tuple[str, str, str]] = []  # (name, status, detail)


def check(name: str):
    """裝飾器：包裹測試項目，捕捉例外"""
    def decorator(fn):
        def wrapper():
            print(f"\n[測試] {name}")
            try:
                detail = fn()
                results.append((name, PASS, detail))
                print(f"  {PASS}  {detail}")
            except Exception as exc:
                results.append((name, FAIL, str(exc)))
                print(f"  {FAIL}  {exc}")
        return wrapper
    return decorator


# ── 測試 1：TWSE 上市股票 ─────────────────────────────────────────────
@check("TWSE 上市資料 API（台積電 2330，2024-03）")
def test_twse():
    df = get_taiwan_stock_data("2330", "2024-03-01", "2024-03-31")
    if df.empty:
        raise RuntimeError("回傳空資料")
    cols = list(df.columns)
    return f"取得 {len(df)} 筆，欄位：{cols}"


# ── 測試 2：TPEX 上櫃股票 ─────────────────────────────────────────────
@check("TPEX 上櫃資料 API（創意 3443，2024-03）")
def test_tpex():
    df = get_taiwan_stock_data("3443", "2024-03-01", "2024-03-31")
    if df.empty:
        raise RuntimeError("回傳空資料")
    return f"取得 {len(df)} 筆"


# ── 測試 3：虛擬交易平台查倉位 ────────────────────────────────────────
@check("虛擬交易平台 API — 查詢持有股票")
def test_trading_api():
    if not ACCOUNT or not PASSWORD:
        raise RuntimeError("未設定 STOCK_API_ACCOUNT / STOCK_API_PASSWORD（請確認 .env）")
    stocks = Get_User_Stocks(ACCOUNT, PASSWORD)
    return f"帳號 {ACCOUNT}，持有股票：{stocks}"


# ── 執行所有測試 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("API 健康檢查")
    print("=" * 60)

    t0 = time.time()
    test_twse()
    test_tpex()
    test_trading_api()
    elapsed = time.time() - t0

    # 摘要
    print("\n" + "=" * 60)
    print("摘要")
    print("=" * 60)
    pass_count = sum(1 for _, s, _ in results if s == PASS)
    for name, status, detail in results:
        print(f"  {status}  {name}")
    print(f"\n通過：{pass_count}/{len(results)}  耗時：{elapsed:.1f}s")

    if pass_count < len(results):
        print("\n⚠️  部分測試失敗，請確認網路 / .env 設定後再執行 data_collector.py")
        sys.exit(1)
    else:
        print("\n🚀  全部通過！可以執行完整資料下載：")
        print("    python src/data_collector.py")
