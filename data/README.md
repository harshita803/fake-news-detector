# Dataset

This project trains on the **Fake and Real News Dataset** (Ahmed, Traore & Saad, 2017),
mirrored on Kaggle:

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Setup

1. Download the dataset from the link above (requires a free Kaggle account).
2. Unzip it and place these two files directly in this `data/` folder:
   - `Fake.csv`
   - `True.csv`
3. From `backend/`, run:
   ```bash
   python train_model.py
   ```

These CSVs are intentionally **not** committed to the repo (see `.gitignore`) — they're
~120MB combined and are third-party data, not project source. Anyone cloning this repo
should download them here directly to reproduce the full-accuracy model.

## No dataset yet?

You can still run the entire app with a small synthetic dataset generated on the fly,
which proves the pipeline (training → API → frontend) works end to end:

```bash
python train_model.py --demo
```

Demo-mode accuracy is artificially high because the synthetic data is simple —
don't use it as a real performance number. Swap in the real dataset before reporting
any accuracy/precision/recall figures.
