"""Download the public ISOT Fake News Dataset into the dataset/ directory.

This script downloads True.csv and Fake.csv from public GitHub mirrors of the
University of Victoria ISOT Fake News Dataset. It never generates synthetic data.
"""

from pathlib import Path
import sys
import urllib.error
import urllib.request

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402


ISOT_SOURCES = {
    "True.csv": [
        "https://raw.githubusercontent.com/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/True.csv",
        "https://media.githubusercontent.com/media/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/True.csv",
    ],
    "Fake.csv": [
        "https://raw.githubusercontent.com/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/Fake.csv",
        "https://media.githubusercontent.com/media/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/Fake.csv",
    ],
}


def download_file(urls: list[str], destination: Path) -> bool:
    """Attempt to download a file from a list of candidate public URLs."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        print(f"Downloading {destination.name} from {url} ...")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "TruthLens-AI-Dataset-Downloader/1.0"},
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                content = response.read()
            # Verify it is not a Git LFS pointer file
            head = content[:200].decode("utf-8", errors="ignore")
            if head.startswith("version https://git-lfs.github.com/spec/v1"):
                print(f"  Skipping Git LFS pointer at {url}")
                continue
            if len(content) < 10000:
                print(f"  File unexpectedly small ({len(content)} bytes), skipping.")
                continue
            destination.write_bytes(content)
            print(f"  Saved {destination.name} ({len(content) / (1024 * 1024):.2f} MB)")
            return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  Failed from {url}: {exc}")
    return False


def main() -> int:
    """Download True.csv and Fake.csv if not already present."""
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)

    for filename, urls in ISOT_SOURCES.items():
        target = config.DATASET_DIR / filename
        if target.exists() and target.stat().st_size > 10000:
            print(f"{filename} already exists ({target.stat().st_size / (1024 * 1024):.2f} MB). Skipping.")
            continue

        ok = download_file(urls, target)
        if not ok:
            print(
                f"\nERROR: Could not automatically download {filename}.\n"
                "Please download the ISOT Fake News Dataset manually from:\n"
                "  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
                "or https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/\n"
                f"and place True.csv and Fake.csv inside: {config.DATASET_DIR}\n"
            )
            return 1

    print("\nDataset ready! Next step: run `python ml/train_model.py`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
