from pathlib import Path
import urllib.request
import zipfile

BASE_URL = "https://www.timeseriesclassification.com/aeon-toolkit/"

DATASETS = ["ECG200", "Wafer", "FordA"]

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(name):
    url = f"{BASE_URL}{name}.zip"
    zip_path = RAW_DIR / f"{name}.zip"
    extract_dir = RAW_DIR / name

    print(f"\nDownloading {name}...")
    urllib.request.urlretrieve(url, zip_path)

    print(f"Extracting {name}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    print(f"Saved to: {extract_dir}")


if __name__ == "__main__":
    for dataset in DATASETS:
        download_dataset(dataset)

    print("\nAll datasets downloaded.")
