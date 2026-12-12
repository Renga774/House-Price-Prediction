"""Step 1 & 2: Collect a real house price dataset and load it with Pandas.

Dataset: Ames Housing Dataset (1,460 residential property sales in Ames, Iowa),
originally compiled by Dean De Cock (2011) and hosted publicly on OpenML
under the name 'house_prices'.
"""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

# Find the main project folder (two levels above this file: src/data_loader.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "house_prices.csv"


def collect_dataset(save_path: Path = DEFAULT_DATA_PATH) -> Path:
    """Download the real Ames Housing dataset from OpenML and save it as a CSV file."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading real Ames Housing dataset from OpenML...")
    housing = fetch_openml(name="house_prices", version=1, as_frame=True)
    df = housing.frame

    # Save to CSV so we can load it quickly and cleanly with Pandas later
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to: {save_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return save_path


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the house price dataset into a Pandas DataFrame.

    Downloads the dataset first if the local CSV file does not exist yet.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        collect_dataset(data_path)

    df = pd.read_csv(data_path)
    return df


if __name__ == "__main__":
    dataframe = load_dataset()
    print(f"Loaded dataset successfully: {dataframe.shape[0]} rows, {dataframe.shape[1]} columns")
