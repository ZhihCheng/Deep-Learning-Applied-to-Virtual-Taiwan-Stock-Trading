"""
Phase 1: 資料準備 — 批次下載台股歷史資料

執行方式：
    python src/data_collector.py           # 完整下載
    python src/data_collector.py --verify  # 僅驗證已下載資料

輸出：
    data/raw/<stock_code>.parquet
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# 把專案根目錄加入 sys.path，讓 stock_api 可被 import
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stock_api import get_taiwan_stock_data
from stock_pool import (
    DEFAULT_STOCK_FILE,
    DEFAULT_SYMBOL_MAP,
    load_target_stock_list,
)

# ── 時間範圍設定 ─────────────────────────────────────────────────────
TRAIN_START = "2024-11-01"
TRAIN_END   = "2025-10-31"
VAL_START   = "2025-11-01"
VAL_END     = "2026-01-31"
TEST_START  = "2026-02-01"
TEST_END    = "2026-04-30"

# ── 資料儲存路徑 ─────────────────────────────────────────────────────
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"

# ── 舊版目標股票池備註 ───────────────────────────────────────────────
# 實際執行時會透過 stock_pool.py 讀取 Taiwan_Stock_Universe_1000.md，
# 讓資料收集與 manual_trade.py 使用同一份 100 檔股票池。下方清單僅保留
# 做為早期替代股紀錄，collect_all() 不再使用它。
STOCK_LIST: list[tuple[str, str]] = [

    # 一、市值型與產業主題型 ETF (15 檔)
    ("0050",   "元大台灣50"),
    ("006208", "富邦台50"),
    ("0052",   "富邦科技"),
    ("00891",  "中信關鍵半導體"),
    ("00947",  "台新臺灣IC設計"),
    ("00904",  "新光臺灣半導體30"),
    ("00935",  "野村臺灣新科技50"),
    ("00913",  "兆豐台灣晶圓製造"),
    ("00692",  "富邦公司治理"),
    ("00850",  "元大臺灣ESG永續"),
    ("00922",  "國泰台灣領袖50"),
    ("00923",  "群益台ESG低碳50"),
    ("00881",  "國泰台灣科技龍頭"),
    ("00941",  "中信上游半導體"),     # 注意：原名單記為復華台灣科技優息，代號已更名
    ("00936",  "台新臺灣永續高息中小型"),

    # 二、半導體與 IC 設計 (25 檔)
    ("2330",  "台積電"),
    ("2454",  "聯發科"),
    ("3711",  "日月光投控"),
    ("2303",  "聯電"),
    ("3034",  "聯詠"),
    ("3443",  "創意"),
    ("3661",  "世芯-KY"),
    ("5269",  "祥碩"),
    ("3533",  "嘉澤"),
    ("2379",  "瑞昱"),          # 替 4966 譜瑞-KY（OTC API 失敗）→ 網路IC龍頭
    ("8028",  "昇陽半導體"),
    ("2449",  "京元電子"),
    ("6239",  "力成"),           # 替 6147 頎邦（OTC API 失敗）→ 先進封測
    ("4968",  "立積"),           # 替 3105 穩懋（OTC API 失敗）→ 5G RF前端IC
    ("3413",  "京鼎"),           # 替 6223 旺矽（OTC API 失敗）→ 半導體設備
    ("6415",  "矽力-KY"),
    ("6533",  "晶心科"),
    ("3406",  "玉晶光"),          # 替 3227 原相（OTC API 失敗）→ 光學鏡頭
    ("8081",  "致新"),
    ("6770",  "力積電"),
    ("6202",  "盛群"),           # 替 5274 信驊（OTC API 失敗）→ MCU/電源管理IC
    ("4961",  "天鈺"),
    ("4919",  "新唐"),           # 替 3529 力旺（OTC API 失敗）→ 安全MCU
    ("6526",  "達發"),           # 替 6643 M31（OTC API 失敗）→ 4G/5G基頻IC
    ("3035",  "智原"),

    # 三、AI 伺服器、散熱與關鍵零組件 (20 檔)
    ("2382",  "廣達"),
    ("3231",  "緯創"),
    ("6669",  "緯穎"),
    ("2376",  "技嘉"),
    ("2317",  "鴻海"),
    ("2356",  "英業達"),
    ("2357",  "華碩"),
    ("2353",  "宏碁"),
    ("3017",  "奇鋐"),
    ("6230",  "尼得科超眾"),    # 替 3324 雙鴻（OTC API 失敗）→ AI散熱模組
    ("2368",  "金像電"),
    ("3037",  "欣興"),
    ("8046",  "南電"),
    ("3189",  "景碩"),
    ("2313",  "華通"),
    ("3515",  "長興"),
    ("2421",  "建準"),
    ("6213",  "聯茂"),
    ("2324",  "仁寶"),
    ("6235",  "華孚"),

    # 四、重電、能源轉型與網通 (15 檔)
    ("1519",  "華城"),
    ("1513",  "中興電"),
    ("1503",  "士電"),
    ("1514",  "亞力"),
    ("2308",  "台達電"),
    ("1504",  "東元"),
    ("1605",  "華新"),
    ("1609",  "大亞"),
    ("3596",  "智易"),
    ("2345",  "智邦"),
    ("6416",  "瑞祺電通"),      # 替 6285 啟碁（TWSE下載失敗，疑似暫時錯誤）→ 網路安全設備
    ("3380",  "明泰"),
    ("5388",  "中磊"),
    ("4906",  "正文"),
    ("2458",  "義隆"),           # 替 6462 神盾（OTC API 失敗）→ 觸控/指紋辨識IC

    # 五、金融指標與權值股 (15 檔)
    ("2881",  "富邦金"),
    ("2882",  "國泰金"),
    ("2891",  "中信金"),
    ("2886",  "兆豐金"),
    ("2884",  "玉山金"),
    ("2885",  "元大金"),
    ("2892",  "第一金"),
    ("5880",  "合庫金"),
    ("2890",  "永豐金"),
    ("2880",  "華南金"),
    ("2883",  "凱基金"),
    ("2887",  "台新新光金"),
    ("5876",  "上海商銀"),
    ("2834",  "臺企銀"),
    ("2812",  "台中銀"),

    # 六、傳統產業成長標的 (10 檔)
    ("1216",  "統一"),
    ("2912",  "統一超"),
    ("2727",  "王品"),           # 替 5904 寶雅（OTC API 失敗）→ 餐飲龍頭
    ("2603",  "長榮"),
    ("2609",  "陽明"),
    ("2207",  "和泰車"),
    ("1590",  "亞德客-KY"),
    ("9921",  "巨大"),
    ("9914",  "美利達"),
    ("8454",  "富邦媒"),
]

# ── Logging 設定 ───────────────────────────────────────────
# 使用自訂 Handler 避免 log 輸出干擾 tqdm 進度條
class TqdmLoggingHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record))
            self.flush()
        except Exception:
            self.handleError(record)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        TqdmLoggingHandler(),
        logging.FileHandler(ROOT_DIR / "data_collector.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── 核心函式 ─────────────────────────────────────────────────────────

def label_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    依日期為每筆資料標記 train / val / test 分割。

    訓練：TRAIN_START ~ TRAIN_END
    驗證：VAL_START   ~ VAL_END
    測試：TEST_START  ~ TEST_END
    """
    df = df.copy()
    df["split"] = "train"
    df.loc[df["date"] >= pd.Timestamp(VAL_START),   "split"] = "val"
    df.loc[df["date"] >= pd.Timestamp(TEST_START),  "split"] = "test"
    return df


def download_one(stock_code: str, name: str) -> pd.DataFrame | None:
    """
    下載單一股票從 TRAIN_START 到 TEST_END 的完整歷史資料。
    失敗時回傳 None，不拋出例外。
    """
    try:
        df = get_taiwan_stock_data(stock_code, TRAIN_START, TEST_END)
        if df.empty:
            log.warning(f"  [{stock_code}] {name}: API 回傳空資料")
            return None
        log.info(f"  [{stock_code}] {name}: 取得 {len(df)} 筆  "
                 f"({df['date'].min().date()} ~ {df['date'].max().date()})")
        return df
    except Exception as exc:
        log.error(f"  [{stock_code}] {name}: 下載失敗 → {exc}")
        return None


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """儲存 DataFrame 為 Parquet（需安裝 pyarrow）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")


def get_target_stock_list(
    stock_file: Path = DEFAULT_STOCK_FILE,
    symbol_map: Path = DEFAULT_SYMBOL_MAP,
) -> list[tuple[str, str]]:
    """Load the canonical project stock pool used by manual trading."""

    return load_target_stock_list(stock_file, symbol_map, require_yahoo=True)


def collect_all(
    stock_file: Path = DEFAULT_STOCK_FILE,
    symbol_map: Path = DEFAULT_SYMBOL_MAP,
) -> tuple[int, list[tuple[str, str]]]:
    """批次下載並儲存所有股票，回傳 (成功數, 失敗清單)"""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    stock_list = get_target_stock_list(stock_file, symbol_map)
    total = len(stock_list)
    success_count = 0
    skipped_count = 0
    failed: list[tuple[str, str]] = []

    log.info("=" * 60)
    log.info(f"Phase 1 資料收集開始")
    log.info(f"股票池來源：{stock_file}")
    log.info(f"目標股票數：{total}")
    log.info(f"時間範圍：{TRAIN_START} ~ {TEST_END}")
    log.info(f"  Train：{TRAIN_START} ~ {TRAIN_END}")
    log.info(f"  Val  ：{VAL_START} ~ {VAL_END}")
    log.info(f"  Test ：{TEST_START} ~ {TEST_END}")
    log.info(f"輸出目錄：{DATA_RAW_DIR}")
    log.info("=" * 60)

    pbar = tqdm(
        stock_list,
        total=total,
        desc="下載中",
        unit="支",
        ncols=90,
        colour="cyan",
        dynamic_ncols=True,
    )
    for i, (code, name) in enumerate(pbar, 1):
        out_path = DATA_RAW_DIR / f"{code}.parquet"

        # ── 已存在則略過，支援斷點續傳 ──
        if out_path.exists():
            skipped_count += 1
            pbar.set_postfix({"目前": f"{code} {name[:4]}", "成功": success_count,
                              "跳過": skipped_count, "失敗": len(failed)})
            log.info(f"[{i:3d}/{total}] ⏭  {code} {name}（已有資料，略過）")
            continue

        pbar.set_postfix({"目前": f"{code} {name[:4]}", "成功": success_count,
                          "跳過": skipped_count, "失敗": len(failed)})
        log.info(f"[{i:3d}/{total}] ⬇  {code} {name}")

        df = download_one(code, name)

        if df is not None:
            df = label_splits(df)
            split_counts = df["split"].value_counts().to_dict()
            log.info(f"  分割筆數 → train={split_counts.get('train', 0)}, "
                     f"val={split_counts.get('val', 0)}, "
                     f"test={split_counts.get('test', 0)}")

            save_parquet(df, out_path)
            log.info(f"  ✅ 儲存：{out_path.relative_to(ROOT_DIR)}")
            success_count += 1
        else:
            failed.append((code, name))
            log.warning(f"  ❌ 下載失敗 {code} {name}")

        # 每筆之間額外間隔（fetchers 內部已有 2s rate limit）
        if i < total:
            time.sleep(1.0)

    # ── 收集結果摘要 ──
    log.info("=" * 60)
    log.info(f"完成！新增：{success_count} 支｜略過：{skipped_count} 支｜失敗：{len(failed)} 支")
    if failed:
        log.warning(f"失敗清單（{len(failed)} 支）：")
        for code, name in failed:
            log.warning(f"  - {code} {name}")
    log.info("=" * 60)

    return success_count, failed


def verify_all(
    stock_file: Path = DEFAULT_STOCK_FILE,
    symbol_map: Path = DEFAULT_SYMBOL_MAP,
) -> None:
    """驗證已下載的 Parquet 檔案，印出每支股票的基本統計"""
    log.info("=" * 60)
    log.info("驗證已下載資料")
    log.info("=" * 60)

    parquet_files = sorted(DATA_RAW_DIR.glob("*.parquet"))
    if not parquet_files:
        log.warning(f"找不到任何 Parquet 檔案（{DATA_RAW_DIR}）")
        return

    target_codes = {
        code
        for code, _ in get_target_stock_list(stock_file, symbol_map)
    }
    raw_codes = {path.stem for path in parquet_files}
    missing_codes = sorted(target_codes - raw_codes)
    extra_codes = sorted(raw_codes - target_codes)
    if missing_codes:
        log.warning(
            "目前 data/raw 缺少統一股票池中的 %d 檔：%s",
            len(missing_codes),
            ", ".join(missing_codes),
        )
    if extra_codes:
        log.warning(
            "目前 data/raw 含有不在統一股票池中的 %d 檔：%s",
            len(extra_codes),
            ", ".join(extra_codes),
        )

    rows = []
    for path in parquet_files:
        try:
            df = pd.read_parquet(path)
            split_counts = df["split"].value_counts().to_dict()
            null_ratio = df[["open", "high", "low", "close"]].isnull().mean().mean()
            rows.append({
                "code":    path.stem,
                "total":   len(df),
                "train":   split_counts.get("train", 0),
                "val":     split_counts.get("val", 0),
                "test":    split_counts.get("test", 0),
                "start":   df["date"].min().date(),
                "end":     df["date"].max().date(),
                "null%":   f"{null_ratio:.1%}",
            })
        except Exception as exc:
            log.error(f"  {path.name}: 讀取失敗 → {exc}")

    if rows:
        summary_df = pd.DataFrame(rows).set_index("code")
        print("\n" + summary_df.to_string())
        print(f"\n共 {len(rows)} 支股票，{summary_df['total'].sum()} 筆資料")


# ── 主程式 ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 股票資料收集器")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="僅驗證已下載的 Parquet 資料，不執行下載",
    )
    parser.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="目標股票池 Markdown，預設使用手動下單同一份清單",
    )
    parser.add_argument(
        "--symbol-map",
        type=Path,
        default=DEFAULT_SYMBOL_MAP,
        help="股票代號對照表",
    )
    args = parser.parse_args()

    if args.verify:
        verify_all(args.stock_file, args.symbol_map)
    else:
        collect_all(args.stock_file, args.symbol_map)
