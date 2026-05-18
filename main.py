"""
Safe project entrypoint.

This file intentionally does not call the trading API. Use it as a quick
upload-friendly status check after cloning the repository.
"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent


def main() -> None:
    """Print the current executable V5 workflow."""

    print("Current strategy: V5 two-stage stock selection + price-range prediction")
    print("Status: executable for training, inference, backtest, and dry-run trading")
    print("Live trading: disabled by default; src/auto_trade.py requires --execute")
    print()
    print("Key commands:")
    print("  python src/v5_two_stage.py")
    print("  python src/backtest_v5_two_stage.py")
    print("  python src/auto_trade.py")
    print()
    print("Local-only files ignored by git:")
    print(f"  {ROOT_DIR / '.env'}")
    print(f"  {ROOT_DIR / 'data'}")
    print(f"  {ROOT_DIR / 'models'}")
    print(f"  {ROOT_DIR / 'reports'}")


if __name__ == "__main__":
    main()
