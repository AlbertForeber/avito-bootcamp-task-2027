import numpy as np
import polars as pl

def ndcg_at_10(
    df: pl.DataFrame,
    scores: pl.Series | np.ndarray,
    k: int = 10,
    descending: bool = True,
    allow_nulls: bool = False,
) -> float:
    score_series = pl.Series("_score", scores)
    assert len(score_series) == df.height, "Длина scores не совпадает с числом строк df"

    if not allow_nulls:
        assert score_series.null_count() == 0, "В скорах есть null"
        assert score_series.cast(pl.Float64).is_finite().all(), "В скорах есть NaN или inf"

    # Берём только нужные колонки и фильтруем выдачи с хотя бы одним target > 0
    pos = (
        df.select(["search_id_code", "item_id_code", "target"])
        .with_columns(score_series)
        .filter(pl.col("target").max().over("search_id_code") > 0)
    )
    assert pos.height > 0, "В переданном датасете нет выдач с target > 0"

    # Фактический DCG@k: линейное усиление (target = 0/1/3), дисконт log2(pos + 1)
    dcg = (
        pos.sort(
            ["search_id_code", "_score", "item_id_code"],
            descending=[False, descending, False],
            nulls_last=True,
        )
        .with_columns(pos_idx=pl.int_range(1, pl.len() + 1).over("search_id_code"))
        .filter(pl.col("pos_idx") <= k)
        .with_columns(term=pl.col("target") / (pl.col("pos_idx") + 1).log(base=2))
        .group_by("search_id_code")
        .agg(dcg=pl.col("term").sum())
    )

    # Идеальный IDCG@k: сортировка по убыванию target
    idcg = (
        pos.sort(["search_id_code", "target"], descending=[False, True])
        .with_columns(pos_idx=pl.int_range(1, pl.len() + 1).over("search_id_code"))
        .filter(pl.col("pos_idx") <= k)
        .with_columns(term=pl.col("target") / (pl.col("pos_idx") + 1).log(base=2))
        .group_by("search_id_code")
        .agg(idcg=pl.col("term").sum())
    )

    return dcg.join(idcg, on="search_id_code").select((pl.col("dcg") / pl.col("idcg")).mean()).item()