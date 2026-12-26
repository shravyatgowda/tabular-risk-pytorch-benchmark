# Tabular Risk Benchmark

PyTorch MLP against Random Forest on imbalanced synthetic transactions (about 3% risky).

## Run
```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.benchmark
pytest
```

## Layout
`src/` code · `data/` synthetic data · `output/` results of the last run · `tests/` tests

## Results
Test F1: MLP 0.529, Random Forest 0.517. See `output/metrics.json` for precision, recall and timing.

## Limitations
Synthetic data, single split and seed. The F1 gap is too small to call a winner.

MIT License.
