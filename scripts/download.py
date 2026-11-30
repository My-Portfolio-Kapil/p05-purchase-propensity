"""Download the UCI Online Shoppers Purchasing Intention dataset (id 468) -> data/online_shoppers_intention.csv."""
import sys
from pathlib import Path

from ucimlrepo import fetch_ucirepo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import CSV, DATA  # noqa: E402


def main():
    DATA.mkdir(exist_ok=True)
    df = fetch_ucirepo(id=468).data.original
    df.to_csv(CSV, index=False)
    print(f"{len(df):,} sessions, {df['Revenue'].mean():.1%} buyers -> {CSV}")


if __name__ == "__main__":
    main()
