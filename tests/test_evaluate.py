from ml.evaluate import evaluate
from ml.generate_data import generate_rows, write_csv


def test_model_does_not_overfit(tmp_path):
    csv_path = tmp_path / "data.csv"
    write_csv(csv_path, generate_rows(per_condition=150, seed=3))
    result = evaluate(csv_path, out_dir=tmp_path / "plots")
    assert result["train_acc"] - result["test_acc"] < 0.10   # small generalisation gap
    assert result["test_acc"] > 0.80
