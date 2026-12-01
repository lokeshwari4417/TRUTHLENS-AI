# Dataset Setup — TruthLens AI

TruthLens AI trains on a **publicly available fake news classification dataset**. It never generates synthetic/fabricated training data.

## Supported Dataset Formats

The training pipeline (`ml/train_model.py`) supports either of the following standard formats inside the `dataset/` folder:

### Option A: ISOT Fake News Dataset (Recommended)
Two CSV files placed in `dataset/`:
- `dataset/True.csv` — Real news articles
- `dataset/Fake.csv` — Fake news articles

Expected columns in both files:
- `title` (string): Article headline
- `text` (string): Article body text
- `subject` (optional)
- `date` (optional)

**Official / Public Sources for ISOT:**
- University of Victoria ISOT Research Lab: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
- Kaggle mirror: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

### Option B: Combined CSV (`dataset/fake_or_real_news.csv`)
A single CSV file placed at `dataset/fake_or_real_news.csv` with:
- `title` (optional string)
- `text` (string): News content
- `label` (string or int): `REAL` / `FAKE` or `1` / `0` (where `1` = REAL, `0` = FAKE; WELFake `0/1` or string labels are normalized explicitly—see `ml/preprocess.py`)

## Automated Download Helper

You can download a verified public mirror of the ISOT dataset (or WELFake/FakeNewsNet) directly via:

```bash
python ml/download_dataset.py
```

If offline or behind a firewall, download `True.csv` and `Fake.csv` manually from the sources above and place them into `dataset/`, then run:

```bash
python ml/train_model.py
```
