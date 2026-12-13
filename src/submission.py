import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from src.config import (
    ASSIGNMENT_DIR,
    ITEM_ID_MAP_PATH,
    SEARCH_ID_MAP_PATH,
    SUBMISSIONS_DIR,
    TEST_CSV_PATH,
    TEST_PATH,
)


# До любых джойнов и записи на диск проверяем:
# 1) Длина scores строго равна test_df.height (979 632).
# 2) В скорах нет null, NaN, +inf, -inf.
# 3) Проверка на "сломанную" модель: среди выдач с размером > 1 скоры реально
#    различаются внутри выдачи (доля выдач с константным скором < 5%).
def validate_scores(df: pl.DataFrame, scores: pl.Series | np.ndarray) -> pl.Series:
    s = pl.Series("score", scores).cast(pl.Float64)
    assert len(s) == df.height, f"Ожидалось {df.height} скоров, пришло {len(s)}"
    assert s.null_count() == 0, "В скорах есть null"
    assert s.is_finite().all(), "В скорах есть NaN или inf"

    const_rate = (
        df.select("search_id_code")
        .with_columns(s)
        .group_by("search_id_code")
        .agg(n=pl.len(), nu=pl.col("score").n_unique())
        .filter(pl.col("n") > 1)
        .select((pl.col("nu") == 1).mean())
        .item()
    )

    assert const_rate < 0.05, f"Слишком много выдач с одинаковыми скорами: {const_rate:.2%}"
    return s


def build_submission_df(test_df: pl.DataFrame, score_s: pl.Series) -> pl.DataFrame:
    smap = pl.read_parquet(SEARCH_ID_MAP_PATH)
    imap = pl.read_parquet(ITEM_ID_MAP_PATH)

    sub = (
        test_df.select(["search_id_code", "item_id_code"])
        .with_columns(score_s)
        .join(smap, on="search_id_code", how="left")
        .join(imap, on="item_id_code", how="left")
        .select(["search_id", "item_id", "score"])
    )
    assert sub.height == test_df.height, "Число строк после джойна изменилось"
    assert sub["search_id"].null_count() == 0 and sub["item_id"].null_count() == 0
    return sub


def print_test_diagnostics(test_df: pl.DataFrame, score_s: pl.Series) -> None:
    diag = (
        test_df.select(["day", "search_id_code", "user_item_views_7d"])
        .with_columns(score_s)
        .with_columns(
            rank=pl.col("score").rank(method="ordinal", descending=True).over("search_id_code"),
            viewed=(pl.col("user_item_views_7d").fill_null(0) > 0),
        )
        .group_by("day")
        .agg(
            mean_score=pl.col("score").mean(),
            std_score=pl.col("score").std(),
            med_score=pl.col("score").median(),
            top3_viewed_rate=pl.col("viewed").filter(pl.col("rank") <= 3).mean(),
        )
        .sort("day")
    )
    print("Диагностика скоров по дням test:")
    print(diag)


def make_submission(
    test_df: pl.DataFrame,
    scores: pl.Series | np.ndarray,
    name: str,
) -> Path:
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = SUBMISSIONS_DIR / f"{name}.csv"
    txt_path = SUBMISSIONS_DIR / f"{name}.txt"
    assert not txt_path.exists(), f"Файл {txt_path} уже существует! Выберите новое имя."

    score_s = validate_scores(test_df, scores)
    print_test_diagnostics(test_df, score_s)

    sub = build_submission_df(test_df, score_s)
    sub.write_csv(csv_path)
    print(f"CSV сохранён: {csv_path} ({sub.height:,} строк)")

    pack_script = ASSIGNMENT_DIR / "pack_submission.py"
    subprocess.run(
        [
            sys.executable,
            str(pack_script),
            str(csv_path),
            "--candidates",
            str(TEST_CSV_PATH),
            "--output",
            str(txt_path),
        ],
        check=True,
    )
    assert txt_path.exists() and txt_path.stat().st_size > 0
    return txt_path


if __name__ == "__main__":
    test_df = pl.read_parquet(TEST_PATH)
    out_path = make_submission(test_df, test_df["pctr"], name="sub01_pctr")
    print(f"Готово к отправке: {out_path}")
