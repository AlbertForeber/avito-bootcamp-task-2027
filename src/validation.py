import numpy as np
import polars as pl

from src.metrics import ndcg_at_10
from src.config import TRAIN_PATH

# Оставляет только выдачи, где есть хоть один target > 0
def filter_positive_searches(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("target").max().over("search_id_code") > 0)

def get_group_sizes(df: pl.DataFrame) -> np.ndarray:
    # Сортировка важна для LightGBM, т.к. мы не можем передать ему порядок
    # и он подразумевает, что группы идут подряд. Передаем только их размер
    assert df["search_id_code"].is_sorted(), "df должен быть отсортирован по search_id_code"
    return (
        df.group_by("search_id_code", maintain_order=True)
        .len()["len"]
        .to_numpy()
    )

# Переводит исходные метки 0/1/3 в 0/1/2
# нужно т.к. в lambdarank формула усиления по умолчанию экспоненциальная
# и контакт получил бы вес 7 вместо 3. Модель оптимизировала бы не нашу метрику
def to_lgbm_rank_labels(target: pl.Series | np.ndarray):
    y = np.asarray(target, dtype=np.int32)
    y_mapped = np.where(y == 3, 2, y) # сама замена
    assert set(np.unique(y_mapped)).issubset({0, 1, 2}), "Неожиданные значения target"
    return y_mapped

# 4, т.к. по pctr четверты день ближе всего к test
def holdout_split(df: pl.DataFrame, val_day: int = 4):
    tr = df.filter(pl.col('day') < val_day)
    va = df.filter(pl.col('day') == val_day)
    return tr, va

# lodo = leave one day out
# для проверки важных решений
def iter_lodo_splits(df: pl.DataFrame):
    for d in sorted(df['day'].unique().to_list()):
        tr = df.filter(pl.col('day') != d)
        va = df.filter(pl.col('day') == d)
        yield d, tr, va

# для проверки на устойчиовтсть к разрыву
def get_gap_split(df, val_day: int = 4, gap_days: int = 1):
    tr = df.filter(pl.col("day") <= val_day - 1 - gap_days)
    va = df.filter(pl.col("day") == val_day)
    return tr, va

#принимает DataFrame и вектор скоров длины df.height 
# (неважно — бейзлайн вроде pctr или склеенные OOF-предсказания модели по 5 фолдам) 
# и возвращает словарь/таблицу:
# + ndcg_at_10 для каждого дня 0..4;
# + lodo_mean и lodo_std (среднее и стандартное отклонение по 5 дням);
# + holdout_day4 (метрика конкретно на дне 4 — для быстрой сверки с holdout-прогонами);
# + overall (общий ndcg_at_10 по всему датасету)

def evaluate_lodo(df: pl.DataFrame, scores: pl.Series | np.ndarray, allow_nulls: bool = False) -> dict:
    s = pl.Series("_score", scores)
    assert len(s) == df.height
    by_day = {}
    for d in sorted(df["day"].unique().to_list()):
        mask = (df["day"] == d).to_numpy()
        by_day[d] = ndcg_at_10(df.filter(pl.col("day") == d), s.to_numpy()[mask], allow_nulls=allow_nulls)

    vals = list(by_day.values())
    return {
        "by_day": by_day,
        "lodo_mean": float(np.mean(vals)),
        "lodo_std": float(np.std(vals)),
        "day4": by_day.get(4),
        "overall": ndcg_at_10(df, s, allow_nulls=allow_nulls),
    }

if __name__ == "__main__":
    train = pl.read_parquet(TRAIN_PATH)

    # 1. Holdout split
    tr, vl = holdout_split(train, val_day=4)
    assert tr.height + vl.height == train.height
    assert tr["day"].max() == 3 and vl["day"].unique().to_list() == [4]
    assert tr["search_id_code"].is_sorted() and vl["search_id_code"].is_sorted()
    overlap_holdout = (
        tr.select("search_id_code").unique()
        .join(vl.select("search_id_code").unique(), on="search_id_code", how="inner")
        .height
    )
    assert overlap_holdout == 0, "Пересечение выдач в holdout!"

    # 2. Фильтрация позитивных выдач + размеры групп
    pos = filter_positive_searches(train)
    groups = get_group_sizes(pos)
    n_pos_searches = pos["search_id_code"].n_unique()
    n_all_searches = train["search_id_code"].n_unique()
    assert groups.sum() == pos.height
    assert len(groups) == n_pos_searches
    assert (pos.group_by("search_id_code").agg(m=pl.col("target").max())["m"] > 0).all()

    # 3. Перекодировка меток 0/1/3 -> 0/1/2
    y_lgb = to_lgbm_rank_labels(train["target"])
    assert (y_lgb == 2).sum() == (train["target"] == 3).sum()
    assert (y_lgb == 1).sum() == (train["target"] == 1).sum()
    assert (y_lgb == 0).sum() == (train["target"] == 0).sum()

    # 4. Gap split (дни 0-2 -> день 4)
    g_tr, g_vl = get_gap_split(train, val_day=4, gap_days=1)
    assert g_tr["day"].max() == 2 and g_vl["day"].unique().to_list() == [4]
    assert g_tr["search_id_code"].is_sorted() and g_vl["search_id_code"].is_sorted()

    # 5. LODO (5 фолдов покрывают 100% строк) + проверка evaluate_lodo на pctr
    total_val_rows = 0
    seen_days = []
    for val_day, f_tr, f_vl in iter_lodo_splits(train):
        seen_days.append(val_day)
        total_val_rows += f_vl.height
        assert f_tr.height + f_vl.height == train.height
        assert f_tr["search_id_code"].is_sorted() and f_vl["search_id_code"].is_sorted()
    assert seen_days == [0, 1, 2, 3, 4] and total_val_rows == train.height

    res = evaluate_lodo(train, train["pctr"])
    assert abs(res["day4"] - 0.263564) < 1e-4
    assert abs(res["overall"] - 0.274857) < 1e-4

    print(f"OK! Позитивных выдач: {n_pos_searches:,} / {n_all_searches:,} ({n_pos_searches / n_all_searches:.2%})")
    print(f"LODO pctr: mean={res['lodo_mean']:.5f} ± {res['lodo_std']:.5f} | day4={res['day4']:.5f} | overall={res['overall']:.5f}")
    print("По дням:", {d: round(v, 5) for d, v in res["by_day"].items()})
