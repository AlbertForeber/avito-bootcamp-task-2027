import gc
import math
import re
import sys
import time
from collections import Counter

import numpy as np
import polars as pl
import pymorphy3
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import FEATURES_DIR, QUERIES_PATH, TEST_PATH, TITLES_PATH, TRAIN_PATH
from src.metrics import ndcg_at_10

# Исходные + новые устойчивые признаки истории (почти не плывут от дня 8 к дню 12)
ROBUST_HIST_COLS = [
    # исходные из train/test.parquet:
    "user_known",
    "user_history_present",
    "user_logcat_view_share_7d",
    "price_vs_user_logcat_median_7d",
    # новые из Block 2:
    "abs_price_vs_user",
    "abs_price_vs_user_rank",
    "abs_price_vs_user_pct",
    "abs_price_vs_user_diff_min",
    "price_vs_user_diff_search_med",
    "is_in_user_budget",
    "is_cheaper_than_user",
    "logcat_share_diff_search_mean",
    "has_item_view",
    "has_multi_item_view",
    "has_logcat_view",
    "any_item_viewed_in_search",
    "has_price_vs_user",
]

# Исходные + новые дрейфующие признаки истории (сильно устаревают в test — для стратегий A / C)
DRIFT_HIST_COLS = [
    # исходные из train/test.parquet:
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    # новые из Block 2:
    "item_view_share_of_user",
    "item_hours_rank_in_search",
    "log_user_views_7d",
]


# считаем медианы по 42 категориям
# нужны т.к. в eda выяснили, что медианы возраста и цены сильно скачут между категориями
def compute_category_stats(train_df: pl.DataFrame, test_df: pl.DataFrame) -> pl.DataFrame:
    both = pl.concat([
        train_df.select(["category", "price", "item_age_days"]),
        test_df.select(["category", "price", "item_age_days"]),
    ])

    return (
        both.with_columns(
            _lp=pl.when(pl.col("price") > 0)
                .then(pl.col("price").cast(pl.Float32).log1p())
                .otherwise(None),
            _la=pl.col("item_age_days").cast(pl.Float32).log1p()
        )
        .group_by("category")
        .agg(
            cat_med_log_price=pl.col("_lp").median().cast(pl.Float32),
            cat_med_log_age=pl.col("_la").median().cast(pl.Float32)
        )
    )

def build_block1_context(df: pl.DataFrame, cat_stats: pl.DataFrame):
    work = (
        df.select(["search_id_code", "item_id_code", "category", "pctr", "price", "item_age_days"])
        .join(cat_stats, on="category", how="left")
        .with_columns(
            search_size=pl.len().over("search_id_code").cast(pl.Int16),
            is_zero_price=(pl.col("price") == 0).cast(pl.Int8),
            log_price=pl.when(pl.col("price") > 0)
                        .then(pl.col("price").cast(pl.Float32).log1p())
                        .otherwise(None),
            log_age=pl.col("item_age_days").cast(pl.Float32).log1p(),
        )
        .with_columns(
            is_size_36_50=((pl.col("search_size") > 35) & (pl.col("search_size") <= 50)).cast(pl.Int8),
            search_zero_price_share=pl.col("is_zero_price").mean().over("search_id_code").cast(pl.Float32),
        ) # search_size и is_size_36_50 ловят найденный в EDA 4-кратный обвал кликабельности в выдачах размера 36–50.
    )

    # cтатистики pctr по выдаче и нормировки
    work = work.with_columns(
        search_mean_pctr=pl.col("pctr").mean().over("search_id_code"),
        search_std_pctr=pl.col("pctr").std().over("search_id_code").fill_null(0.0),
        search_max_pctr=pl.col("pctr").max().over("search_id_code"),
        search_min_pctr=pl.col("pctr").min().over("search_id_code"),
        search_med_pctr=pl.col("pctr").median().over("search_id_code"),
        pctr_rank=pl.col("pctr").rank(method="average", descending=True).over("search_id_code"),
    ).with_columns(
        pctr_pct=(pl.col("pctr_rank") / pl.col("search_size")),
        pctr_zscore=((pl.col("pctr") - pl.col("search_mean_pctr")) / (pl.col("search_std_pctr") + 1e-6)),
        pctr_ratio_max=(pl.col("pctr") / (pl.col("search_max_pctr") + 1e-6)),
        pctr_ratio_mean=(pl.col("pctr") / (pl.col("search_mean_pctr") + 1e-6)),
        pctr_diff_max=(pl.col("search_max_pctr") - pl.col("pctr")),
        pctr_diff_med=(pl.col("pctr") - pl.col("search_med_pctr")),
    )

    # отрыв от ближайшего соседа сверху/снизу по pctr + gap между 1-м и 2-м местом
    work = (
        work.sort(["search_id_code", "pctr", "item_id_code"], descending=[False, True, False])
        .with_columns(
            pctr_diff_prev=(pl.col("pctr").shift(1) - pl.col("pctr")).over("search_id_code"),
            pctr_diff_next=(pl.col("pctr") - pl.col("pctr").shift(-1)).over("search_id_code"),
        )
        .with_columns(
            # У 1-го в выдаче pctr_diff_next == pctr[0] - pctr[1] == gap_1_2
            search_gap_1_2_pctr=pl.col("pctr_diff_next").first().over("search_id_code"),
        )
        .sort(["search_id_code", "item_id_code"])  # возвращаем исходный порядок
    )

    work = work.with_columns(
        _search_med_lp=pl.col("log_price").median().over("search_id_code"),
        _search_mean_lp=pl.col("log_price").mean().over("search_id_code"),
        _search_std_lp=pl.col("log_price").std().over("search_id_code").fill_null(0.0),
        _search_min_lp=pl.col("log_price").min().over("search_id_code"),
        price_pct=(
            pl.col("log_price").rank(method="average").over("search_id_code")
            / pl.col("log_price").count().over("search_id_code").clip(lower_bound=1)
        ),
        same_price_cnt=pl.len().over(["search_id_code", "price"]).cast(pl.Int16),
    ).with_columns(
        price_diff_search_med=(pl.col("log_price") - pl.col("_search_med_lp")),
        abs_price_diff_search_med=(pl.col("log_price") - pl.col("_search_med_lp")).abs(),
        price_zscore_search=((pl.col("log_price") - pl.col("_search_mean_lp")) / (pl.col("_search_std_lp") + 1e-6)),
        price_diff_search_min=(pl.col("log_price") - pl.col("_search_min_lp")),
        price_diff_cat_med=(pl.col("log_price") - pl.col("cat_med_log_price")),
        abs_price_diff_cat_med=(pl.col("log_price") - pl.col("cat_med_log_price")).abs(),
    )

    work = work.with_columns(
        age_rank=pl.col("item_age_days").rank(method="average", descending=False).over("search_id_code"),
        _search_min_la=pl.col("log_age").min().over("search_id_code"),
        _search_med_la=pl.col("log_age").median().over("search_id_code"),
        _search_mean_la=pl.col("log_age").mean().over("search_id_code"),
        _search_std_la=pl.col("log_age").std().over("search_id_code").fill_null(0.0),
    ).with_columns(
        age_pct=(pl.col("age_rank") / pl.col("search_size")),
        age_diff_min=(pl.col("log_age") - pl.col("_search_min_la")),
        age_diff_search_med=(pl.col("log_age") - pl.col("_search_med_la")),
        age_zscore_search=((pl.col("log_age") - pl.col("_search_mean_la")) / (pl.col("_search_std_la") + 1e-6)),
        age_diff_cat_med=(pl.col("log_age") - pl.col("cat_med_log_age")),
    ).with_columns(
        # Кросс-взаимодействия pctr x свежесть
        pctr_pct_minus_age_pct=(pl.col("pctr_pct") - pl.col("age_pct")),
        pctr_rank_ratio_age_rank=(pl.col("pctr_rank") / (pl.col("age_rank") + 1.0)),
    )

    # 1. Проверка, что порядок строк точно не поехал после sort туда-обратно
    assert work.height == df.height
    assert (work["search_id_code"] == df["search_id_code"]).all()
    assert (work["item_id_code"] == df["item_id_code"]).all()

    # 2. Убираем исходные и служебные колонки (начинающиеся с "_") и жмём Float64 -> Float32
    drop_cols = {
        "search_id_code", "item_id_code", "category", "pctr", "price", "item_age_days",
        "cat_med_log_price", "cat_med_log_age",
    }
    keep_cols = [c for c in work.columns if c not in drop_cols and not c.startswith("_")]
    out = work.select(keep_cols).with_columns(pl.col(pl.Float64).cast(pl.Float32))

    # 3. Защита от NaN и inf (null допускается, например у price == 0 или gap_1_2 при size == 1)
    for c in out.columns:
        if out[c].dtype.is_float():
            assert out[c].drop_nulls().is_finite().all(), f"NaN или inf в колонке {c}!"

    return out


def build_block2_history(df: pl.DataFrame) -> pl.DataFrame:
    src_cols = [
        "search_id_code",
        "item_id_code",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_item_hours_since_view",
        "user_logcat_view_share_7d",
        "price_vs_user_logcat_median_7d",
    ]

    work = (
        df.select(src_cols)
        .with_columns(
            # --- Устойчивые признаки ---
            abs_price_vs_user=pl.col("price_vs_user_logcat_median_7d").abs(),
            has_price_vs_user=pl.col("price_vs_user_logcat_median_7d").is_not_null().cast(pl.Int8),
            is_cheaper_than_user=(pl.col("price_vs_user_logcat_median_7d") < 0).cast(pl.Int8),
            logcat_share_diff_search_mean=(
                pl.col("user_logcat_view_share_7d")
                - pl.col("user_logcat_view_share_7d").mean().over("search_id_code")
            ),
            has_item_view=(pl.col("user_item_views_7d").fill_null(0) > 0).cast(pl.Int8),
            has_multi_item_view=(pl.col("user_item_views_7d").fill_null(0) >= 2).cast(pl.Int8),
            has_logcat_view=(pl.col("user_logcat_views_7d").fill_null(0) > 0).cast(pl.Int8),
            # --- Дрейфующие производные (для стратегий A и C) ---
            item_view_share_of_user=(
                pl.col("user_item_views_7d").cast(pl.Float32)
                / (pl.col("user_views_7d").cast(pl.Float32) + 1.0)
            ),
            item_hours_rank_in_search=(
                pl.col("user_item_hours_since_view")
                .rank(method="average", descending=False)
                .over("search_id_code")
            ),
            log_user_views_7d=pl.col("user_views_7d").cast(pl.Float32).log1p(),
        )
        .with_columns(
            is_in_user_budget=(pl.col("abs_price_vs_user") <= 0.5).cast(pl.Int8),
            abs_price_vs_user_rank=(
                pl.col("abs_price_vs_user")
                .rank(method="average", descending=False)
                .over("search_id_code")
            ),
            _n_valid_pvu=(
                pl.col("abs_price_vs_user")
                .count()
                .over("search_id_code")
                .clip(lower_bound=1)
            ),
            abs_price_vs_user_diff_min=(
                pl.col("abs_price_vs_user")
                - pl.col("abs_price_vs_user").min().over("search_id_code")
            ),
            price_vs_user_diff_search_med=(
                pl.col("price_vs_user_logcat_median_7d")
                - pl.col("price_vs_user_logcat_median_7d").median().over("search_id_code")
            ),
            any_item_viewed_in_search=pl.col("has_item_view").max().over("search_id_code").cast(pl.Int8),
        )
        .with_columns(
            abs_price_vs_user_pct=(pl.col("abs_price_vs_user_rank") / pl.col("_n_valid_pvu")),
        )
    )

    assert work.height == df.height
    assert (work["search_id_code"] == df["search_id_code"]).all()
    assert (work["item_id_code"] == df["item_id_code"]).all()

    drop_cols = set(src_cols)
    keep_cols = [c for c in work.columns if c not in drop_cols and not c.startswith("_")]
    out = work.select(keep_cols).with_columns(pl.col(pl.Float64).cast(pl.Float32))

    for c in out.columns:
        if out[c].dtype.is_float():
            assert out[c].drop_nulls().is_finite().all(), f"NaN или inf в колонке {c}!"

    return out


def _check_block_common(
    name: str,
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    train_b: pl.DataFrame,
    test_b: pl.DataFrame,
) -> None:
    assert train_b.height == train_df.height, f"{name}: высота train не совпадает"
    assert test_b.height == test_df.height, f"{name}: высота test не совпадает"
    assert train_b.schema == test_b.schema, (
        f"{name}: схемы train и test различаются!\n"
        f"train={train_b.schema}\ntest={test_b.schema}"
    )

    rows = []
    for c in train_b.columns:
        dt = train_b[c].dtype
        assert dt != pl.Float64, f"{name}: колонка {c} осталась в Float64 (нужен Float32)"
        if dt.is_float():
            assert train_b[c].drop_nulls().is_finite().all(), f"{name}: NaN/inf в train[{c}]"
            assert test_b[c].drop_nulls().is_finite().all(), f"{name}: NaN/inf в test[{c}]"
        rows.append({
            "col": c,
            "dtype": str(dt),
            "tr_null%": round(train_b[c].null_count() / train_b.height * 100, 2),
            "te_null%": round(test_b[c].null_count() / test_b.height * 100, 2),
            "tr_mean": round(float(train_b[c].mean()), 4) if train_b[c].null_count() < train_b.height else None,
            "te_mean": round(float(test_b[c].mean()), 4) if test_b[c].null_count() < test_b.height else None,
            "tr_std": round(float(train_b[c].std()), 4) if train_b[c].null_count() < train_b.height else None,
            "te_std": round(float(test_b[c].std()), 4) if test_b[c].null_count() < test_b.height else None,
        })

    print(f"\n=== {name} OK ===")
    print(
        f"train: {train_b.shape} ({train_b.estimated_size('mb'):.1f} MB) | "
        f"test: {test_b.shape} ({test_b.estimated_size('mb'):.1f} MB)"
    )
    with pl.Config(tbl_rows=50, tbl_width_chars=140):
        print(pl.DataFrame(rows))


def check_block1_context(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    train_b1: pl.DataFrame,
    test_b1: pl.DataFrame,
) -> None:
    _check_block_common("Block 1 (context)", train_df, test_df, train_b1, test_b1)

    mask_d4 = train_df["day"] == 4
    d4_base = train_df.filter(mask_d4)
    d4_b1 = train_b1.filter(mask_d4)

    probes = [
        ("pctr_zscore", True),
        ("pctr_ratio_max", True),
        ("pctr_diff_max", False),
        ("abs_price_diff_search_med", False),
        ("abs_price_diff_cat_med", False),
        ("age_diff_min", False),
        ("age_pct", False),
        ("pctr_pct_minus_age_pct", False),
    ]
    print("\nBlock 1 — Day-4 одномерный NDCG@10 (random=0.17777, pctr=0.26356):")
    for col, desc in probes:
        if col in d4_b1.columns:
            sc = ndcg_at_10(d4_base, d4_b1[col], descending=desc, allow_nulls=True)
            print(f"  {col:30s} ({'desc' if desc else 'asc':4s}): {sc:.5f}")


def check_block2_history(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    train_b2: pl.DataFrame,
    test_b2: pl.DataFrame,
) -> None:
    _check_block_common("Block 2 (history)", train_df, test_df, train_b2, test_b2)

    classified = set(ROBUST_HIST_COLS) | set(DRIFT_HIST_COLS)
    unclassified = set(train_b2.columns) - classified
    assert not unclassified, f"Неклассифицированные колонки в Блоке 2: {unclassified}"

    mask_d4 = train_df["day"] == 4
    d4_base = train_df.filter(mask_d4)
    d4_b2 = train_b2.filter(mask_d4)

    print("\nBlock 2 — Day-4 одномерный NDCG@10 (random=0.17777):")
    for col, desc in [
        ("abs_price_vs_user", False),
        ("abs_price_vs_user_diff_min", False),
        ("abs_price_vs_user_pct", False),
        ("has_item_view", True),
        ("logcat_share_diff_search_mean", True),
    ]:
        sc = ndcg_at_10(d4_base, d4_b2[col], descending=desc, allow_nulls=True)
        print(f"  {col:30s} ({'desc' if desc else 'asc':4s}): {sc:.5f}")

TOKEN_RE = re.compile(r"[а-яa-z]+|\d+")
NEW_WORDS = {"новый", "новая", "новое", "новые", "нов"}
BU_WORDS = {"бу", "б/у"}
ORIG_WORDS = {"оригинал", "оригинальный", "оригинальная", "оригинальные"}

def prepare_text_dicts() -> dict:
    queries = pl.read_parquet(QUERIES_PATH)
    titles = pl.read_parquet(TITLES_PATH)

    # проверка, что код - прямой индекс массива
    assert (queries["query_code"].to_numpy() == np.arange(queries.height)).all()
    assert (titles['title_code'].to_numpy() == np.arange(titles.height)).all()

    morph = pymorphy3.MorphAnalyzer()
    lemma_cache: dict[str, str] = {}

    def lemmatize(w: str) -> str:
        if "а" <= w[0] <= "я":
            res = lemma_cache.get(w)
            if res is None:
                res = sys.intern(morph.parse(w)[0].normal_form.replace("ё", 'е'))
                lemma_cache[w] = res
            return res
        return sys.intern(w)

    def parse_texts(texts: list[str], compute_idf: bool = False):
        n = len(texts)
        lemmas_list: list[tuple] = [()] * n
        nums_list = [frozenset()] * n
        latins_list = [frozenset()] * n
        norm_strs = [""] * n
        char_lens = np.zeros(n, dtype=np.int16)
        word_lens = np.zeros(n, dtype=np.int16)
        cond_flags = np.zeros(n, dtype=np.int8)  # битовая маска: 1=new, 2=bu, 4=orig
        has_hidden = np.zeros(n, dtype=np.int8)
        df_counter: Counter[str] = Counter()

        for i, raw in enumerate(texts):
            if not raw:
                continue
            char_lens[i] = min(len(raw), 32000)
            low = raw.lower().replace('ё', "е")
            if "[скрыто]" in low:
                has_hidden[i] = 1
            toks = TOKEN_RE.findall(low)
            if not toks:
                continue
            word_lens[i] = min(len(toks), 32000)
            lems = tuple(lemmatize(t) for t in toks)
            lemmas_list[i] = lems
            norm_strs[i] = " ".join(toks)
            nums_list[i] = frozenset(t for t in toks if t[0].isdigit())
            latins_list[i] = frozenset(t for t in toks if "a" <= t[0] <= "z")

            # проверяем исходные токены + бу
            c_mask = 0
            tok_set = set(toks)
            if tok_set & NEW_WORDS:
                c_mask |= 1
            if (tok_set & BU_WORDS) or ("б/у" in low):
                c_mask |= 2
            if tok_set & ORIG_WORDS:
                c_mask |= 4
            cond_flags[i] = c_mask

            if compute_idf:
                df_counter.update(set(lems))

        uniq_lens = np.array([len(set(x)) if x else 0 for x in lemmas_list], dtype=np.int16)
        idf = None
        avgdl = None
        if compute_idf:
            N = float(n)
            idf = {w: math.log((N - df + 0.5) / (df + 0.5) + 1.0) for w, df in df_counter.items()}
            avgdl = float(word_lens.mean())

        return {
            "lemmas": lemmas_list,
            "uniq_lens": uniq_lens,
            "nums": nums_list,
            "latins": latins_list,
            "norm_strs": norm_strs,
            "char_lens": char_lens,
            "word_lens": word_lens,
            "cond": cond_flags,
            "has_hidden": has_hidden,
            "idf": idf,
            "avgdl": avgdl,
        }

    t0 = time.perf_counter()
    q_data = parse_texts(queries["query"].to_list(), compute_idf=False)
    t_data = parse_texts(titles["title"].to_list(), compute_idf=True)
    print(f"Словари текстов разобраны за {time.perf_counter() - t0:.1f}с (лемм в кэше: {len(lemma_cache):,})")
    return {"q": q_data, "t": t_data}


def fit_char_tfidf(q_norms: list[str], t_norms: list[str]):
    t0 = time.perf_counter()
    step = max(1, len(t_norms) // 200_000)
    fit_corpus = q_norms + t_norms[::step]
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=80_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec.fit(fit_corpus)
    Q_mat = vec.transform(q_norms)
    T_mat = vec.transform(t_norms)
    print(f"Char TF-IDF готов за {time.perf_counter() - t0:.1f}с: Q={Q_mat.shape}, T={T_mat.shape}")
    return Q_mat, T_mat


def compute_char_cosine(df: pl.DataFrame, Q_mat, T_mat, batch_size: int = 250_000) -> np.ndarray:
    q_idx = df["query_code"].fill_null(-1).to_numpy()
    t_idx = df["title_code"].fill_null(-1).to_numpy()
    out = np.zeros(len(q_idx), dtype=np.float32)

    valid = np.flatnonzero((q_idx >= 0) & (t_idx >= 0))
    for start in range(0, len(valid), batch_size):
        sl = valid[start : start + batch_size]
        out[sl] = np.asarray(
            Q_mat[q_idx[sl]].multiply(T_mat[t_idx[sl]]).sum(axis=1)
        ).ravel()
    return out


def compute_pairwise_lexical(df: pl.DataFrame, text_dicts: dict) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    qd, td = text_dicts["q"], text_dicts["t"]
    q_lems, t_lems = qd["lemmas"], td["lemmas"]
    t_uniq_lens = td["uniq_lens"]
    q_nums, t_nums = qd["nums"], td["nums"]
    q_lats, t_lats = qd["latins"], td["latins"]
    q_strs, t_strs = qd["norm_strs"], td["norm_strs"]
    q_cond, t_cond = qd["cond"], td["cond"]
    idf = td["idf"]
    avgdl = td["avgdl"]
    default_idf = math.log(len(t_lems) + 1.0)
    k1, b = 1.2, 0.75

    # Предвычисляем уникальные леммы и их IDF-суммы по 45k запросам (ускоряет цикл в ~3-4 раза!)
    q_uniq_list = [tuple(dict.fromkeys(ql)) if ql else () for ql in q_lems]
    q_idf_tuples = [
        tuple(idf.get(w, default_idf) for w in qu) if qu else ()
        for qu in q_uniq_list
    ]
    q_idf_totals = np.array([sum(x) if x else 0.0 for x in q_idf_tuples], dtype=np.float64)

    q_idx = df["query_code"].fill_null(-1).to_numpy()
    t_idx = df["title_code"].fill_null(-1).to_numpy()
    n = len(q_idx)

    lemma_q_cov = np.zeros(n, dtype=np.float32)
    lemma_t_prec = np.zeros(n, dtype=np.float32)
    lemma_jaccard = np.zeros(n, dtype=np.float32)
    lemma_missing_cnt = np.zeros(n, dtype=np.int16)
    bm25 = np.zeros(n, dtype=np.float32)
    idf_q_cov = np.zeros(n, dtype=np.float32)
    is_exact_substr = np.zeros(n, dtype=np.int8)
    first_q_in_t = np.zeros(n, dtype=np.int8)
    t_starts_q_first = np.zeros(n, dtype=np.int8)

    num_overlap = np.full(n, np.nan, dtype=np.float32)
    num_all_match = np.zeros(n, dtype=np.int8)
    num_conflict = np.zeros(n, dtype=np.int8)
    latin_overlap = np.full(n, np.nan, dtype=np.float32)
    latin_all_match = np.zeros(n, dtype=np.int8)
    cond_match = np.zeros(n, dtype=np.int8)

    for i in range(n):
        qi = int(q_idx[i])
        ti = int(t_idx[i])
        if qi < 0 or ti < 0:
            continue
        qu = q_uniq_list[qi]
        tl = t_lems[ti]
        if not qu or not tl:
            continue

        qs, ts = q_strs[qi], t_strs[ti]
        if qs and qs in ts:
            is_exact_substr[i] = 1
        q_first = qu[0]
        if tl[0] == q_first:
            t_starts_q_first[i] = 1
            first_q_in_t[i] = 1
        elif q_first in tl:
            first_q_in_t[i] = 1

        n_q = len(qu)
        n_t = int(t_uniq_lens[ti])
        dl = len(tl)
        denom_base = k1 * (1.0 - b + b * dl / avgdl)
        q_idfs = q_idf_tuples[qi]

        n_inter = 0
        bm = 0.0
        idf_hit = 0.0
        for j in range(n_q):
            w = qu[j]
            tf = tl.count(w)
            if tf > 0:
                n_inter += 1
                w_idf = q_idfs[j]
                idf_hit += w_idf
                bm += w_idf * (tf * (k1 + 1.0)) / (tf + denom_base)

        lemma_q_cov[i] = n_inter / n_q
        lemma_t_prec[i] = n_inter / n_t
        lemma_jaccard[i] = n_inter / (n_q + n_t - n_inter)
        lemma_missing_cnt[i] = n_q - n_inter
        if n_inter > 0:
            bm25[i] = bm
            tot = q_idf_totals[qi]
            idf_q_cov[i] = idf_hit / tot if tot > 0.0 else 0.0

        qn = q_nums[qi]
        if qn:
            tn = t_nums[ti]
            hits = 0
            for x in qn:
                if x in tn:
                    hits += 1
            num_overlap[i] = hits / len(qn)
            if hits == len(qn):
                num_all_match[i] = 1
            elif tn and hits < len(qn):
                num_conflict[i] = 1

        qlat = q_lats[qi]
        if qlat:
            tlat = t_lats[ti]
            hits = 0
            for x in qlat:
                if x in tlat:
                    hits += 1
            latin_overlap[i] = hits / len(qlat)
            if hits == len(qlat):
                latin_all_match[i] = 1

        qc = int(q_cond[qi])
        if qc:
            tc = int(t_cond[ti])
            if qc & tc:
                cond_match[i] = 1
            elif ((qc & 1) and (tc & 2)) or ((qc & 2) and (tc & 1)):
                cond_match[i] = -1

    q_len_chars = np.where(q_idx >= 0, qd["char_lens"][np.maximum(q_idx, 0)], 0).astype(np.int16)
    q_len_words = np.where(q_idx >= 0, qd["word_lens"][np.maximum(q_idx, 0)], 0).astype(np.int16)
    t_len_chars = np.where(t_idx >= 0, td["char_lens"][np.maximum(t_idx, 0)], 0).astype(np.int16)
    t_len_words = np.where(t_idx >= 0, td["word_lens"][np.maximum(t_idx, 0)], 0).astype(np.int16)
    has_hidden = np.where(t_idx >= 0, td["has_hidden"][np.maximum(t_idx, 0)], 0).astype(np.int8)

    print(f"Попарная лексика для {n:,} строк посчитана за {time.perf_counter() - t0:.1f}с")
    return {
        "q_len_chars": q_len_chars,
        "q_len_words": q_len_words,
        "t_len_chars": t_len_chars,
        "t_len_words": t_len_words,
        "t_to_q_len_ratio": (t_len_words / np.maximum(q_len_words, 1)).astype(np.float32),
        "has_hidden": has_hidden,
        "is_exact_substr": is_exact_substr,
        "first_q_in_t": first_q_in_t,
        "t_starts_q_first": t_starts_q_first,
        "lemma_q_cov": lemma_q_cov,
        "lemma_t_prec": lemma_t_prec,
        "lemma_jaccard": lemma_jaccard,
        "lemma_missing_cnt": lemma_missing_cnt,
        "bm25": bm25,
        "idf_q_cov": idf_q_cov,
        "num_overlap": num_overlap,
        "num_all_match": num_all_match,
        "num_conflict": num_conflict,
        "latin_overlap": latin_overlap,
        "latin_all_match": latin_all_match,
        "cond_match": cond_match,
    }


def build_block3_text(df: pl.DataFrame, text_dicts: dict, Q_mat, T_mat) -> pl.DataFrame:
    lex = compute_pairwise_lexical(df, text_dicts)
    lex["char_tfidf_cos"] = compute_char_cosine(df, Q_mat, T_mat)

    work = pl.DataFrame(lex).with_columns(
        pl.col("num_overlap").fill_nan(None),
        pl.col("latin_overlap").fill_nan(None),
        _sid=df["search_id_code"],
        _tid=df["title_code"],
        _pctr=df["pctr"],
    )

    work = work.with_columns(
        same_title_cnt=pl.when(pl.col("_tid").is_not_null())
            .then(pl.len().over(["_sid", "_tid"]))
            .otherwise(1)
            .cast(pl.Int16),
        _sz=pl.len().over("_sid"),
    )

    for col in ["bm25", "idf_q_cov", "char_tfidf_cos", "lemma_q_cov"]:
        work = work.with_columns(
            (pl.col(col).rank(method="average", descending=True).over("_sid") / pl.col("_sz")).alias(f"{col}_pct"),
            (
                (pl.col(col) - pl.col(col).mean().over("_sid"))
                / (pl.col(col).std().over("_sid").fill_null(0.0) + 1e-6)
            ).alias(f"{col}_zscore"),
            (pl.col(col).max().over("_sid") - pl.col(col)).alias(f"{col}_diff_max"),
        )

    work = work.with_columns(
        _pctr_pct=pl.col("_pctr").rank(method="average", descending=True).over("_sid") / pl.col("_sz"),
    ).with_columns(
        pctr_pct_minus_bm25_pct=(pl.col("_pctr_pct") - pl.col("bm25_pct")),
        pctr_pct_minus_tfidf_pct=(pl.col("_pctr_pct") - pl.col("char_tfidf_cos_pct")),
    )

    keep_cols = [c for c in work.columns if not c.startswith("_")]
    out = work.select(keep_cols).with_columns(pl.col(pl.Float64).cast(pl.Float32))

    for c in out.columns:
        if out[c].dtype.is_float():
            assert out[c].drop_nulls().is_finite().all(), f"NaN или inf в колонке {c}!"
    return out


def check_block3_text(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    train_b3: pl.DataFrame,
    test_b3: pl.DataFrame,
) -> None:
    _check_block_common("Block 3 (text)", train_df, test_df, train_b3, test_b3)

    mask_d4 = train_df["day"] == 4
    d4_base = train_df.filter(mask_d4)
    d4_b3 = train_b3.filter(mask_d4)

    print("\nBlock 3 — Day-4 одномерный NDCG@10 (random=0.17777, EDA norm_overlap=0.23519):")
    for col, desc in [
        ("bm25", True),
        ("bm25_zscore", True),
        ("idf_q_cov", True),
        ("char_tfidf_cos", True),
        ("lemma_q_cov", True),
        ("lemma_jaccard", True),
        ("num_overlap", True),
        ("latin_overlap", True),
    ]:
        sc = ndcg_at_10(d4_base, d4_b3[col], descending=desc, allow_nulls=True)
        print(f"  {col:30s} ({'desc' if desc else 'asc':4s}): {sc:.5f}")


def compute_global_text_stats(
    train_df: pl.DataFrame, test_df: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    both = pl.concat([
        train_df.select(["title_code", "query_code", "price", "pctr"]),
        test_df.select(["title_code", "query_code", "price", "pctr"]),
    ]).with_columns(
        _lp=pl.when(pl.col("price") > 0)
              .then(pl.col("price").cast(pl.Float32).log1p())
              .otherwise(None)
    )

    title_stats = (
        both.filter(pl.col("title_code").is_not_null())
        .group_by("title_code")
        .agg(
            _t_cnt=pl.len(),
            _t_lp_cnt=pl.col("_lp").count(),
            _t_med_lp=pl.col("_lp").median(),
            _t_mean_pctr=pl.col("pctr").mean(),
        )
        .select(
            "title_code",
            title_med_log_price=pl.when(pl.col("_t_lp_cnt") >= 2).then(pl.col("_t_med_lp")).otherwise(None).cast(pl.Float32),
            title_mean_pctr=pl.when(pl.col("_t_cnt") >= 2).then(pl.col("_t_mean_pctr")).otherwise(None).cast(pl.Float32),
        )
    )

    query_stats = (
        both.filter(pl.col("query_code").is_not_null())
        .group_by("query_code")
        .agg(
            _q_lp_cnt=pl.col("_lp").count(),
            _q_med_lp=pl.col("_lp").median(),
        )
        .select(
            "query_code",
            query_med_log_price=pl.when(pl.col("_q_lp_cnt") >= 5).then(pl.col("_q_med_lp")).otherwise(None).cast(pl.Float32),
        )
    )
    return title_stats, query_stats


def build_block4_freq(
    df: pl.DataFrame,
    title_stats: pl.DataFrame,
    query_stats: pl.DataFrame,
) -> pl.DataFrame:
    n_searches = float(df["search_id_code"].n_unique())

    work = (
        df.select(["search_id_code", "item_id_code", "title_code", "query_code", "price", "pctr"])
        .join(title_stats, on="title_code", how="left")
        .join(query_stats, on="query_code", how="left")
        .with_columns(
            _lp=pl.when(pl.col("price") > 0)
                  .then(pl.col("price").cast(pl.Float32).log1p())
                  .otherwise(None),
            _item_cnt=pl.len().over("item_id_code"),
            _item_uniq_q=pl.col("query_code").n_unique().over("item_id_code"),
            _title_cnt=pl.when(pl.col("title_code").is_not_null())
                         .then(pl.len().over("title_code")).otherwise(1),
            _query_cnt=pl.when(pl.col("query_code").is_not_null())
                         .then(pl.len().over("query_code")).otherwise(1),
            _item_mean_pctr=pl.col("pctr").mean().over("item_id_code"),
        )
        .with_columns(
            item_impr_rate=(pl.col("_item_cnt") / n_searches * 1000.0).log1p(),
            title_impr_rate=(pl.col("_title_cnt") / n_searches * 1000.0).log1p(),
            query_impr_rate=(pl.col("_query_cnt") / n_searches * 1000.0).log1p(),
            item_unique_queries_ratio=(pl.col("_item_uniq_q") / pl.col("_item_cnt")),
            price_vs_title_med=(pl.col("_lp") - pl.col("title_med_log_price")),
            abs_price_vs_title_med=(pl.col("_lp") - pl.col("title_med_log_price")).abs(),
            price_vs_query_med=(pl.col("_lp") - pl.col("query_med_log_price")),
            abs_price_vs_query_med=(pl.col("_lp") - pl.col("query_med_log_price")).abs(),
            pctr_diff_title_mean=(pl.col("pctr") - pl.col("title_mean_pctr")),
            item_mean_pctr_period=pl.when(pl.col("_item_cnt") >= 2)
                .then(pl.col("_item_mean_pctr")).otherwise(None),
            pctr_diff_item_mean=pl.when(pl.col("_item_cnt") >= 2)
                .then(pl.col("pctr") - pl.col("_item_mean_pctr")).otherwise(None),
        )
    )

    assert work.height == df.height
    assert (work["search_id_code"] == df["search_id_code"]).all()
    assert (work["item_id_code"] == df["item_id_code"]).all()

    drop_cols = {"search_id_code", "item_id_code", "title_code", "query_code", "price", "pctr"}
    keep_cols = [c for c in work.columns if c not in drop_cols and not c.startswith("_")]
    out = work.select(keep_cols).with_columns(pl.col(pl.Float64).cast(pl.Float32))

    for c in out.columns:
        if out[c].dtype.is_float():
            assert out[c].drop_nulls().is_finite().all(), f"NaN или inf в колонке {c}!"
    return out


def check_block4_freq(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    train_b4: pl.DataFrame,
    test_b4: pl.DataFrame,
) -> None:
    _check_block_common("Block 4 (freq & global)", train_df, test_df, train_b4, test_b4)

    mask_d4 = train_df["day"] == 4
    d4_base = train_df.filter(mask_d4)
    d4_b4 = train_b4.filter(mask_d4)

    print("\nBlock 4 — Day-4 одномерный NDCG@10 (random=0.17777):")
    for col, desc in [
        ("abs_price_vs_title_med", False),
        ("abs_price_vs_query_med", False),
        ("pctr_diff_title_mean", True),
        ("title_mean_pctr", True),
        ("item_impr_rate", True),
    ]:
        sc = ndcg_at_10(d4_base, d4_b4[col], descending=desc, allow_nulls=True)
        print(f"  {col:30s} ({'desc' if desc else 'asc':4s}): {sc:.5f}")


ALL_BLOCKS = ("b1_context", "b2_history", "b3_text", "b4_freq")


def load_dataset_with_features(
    split: str,
    blocks: tuple[str, ...] = ALL_BLOCKS,
    only_positive: bool = False,
) -> pl.DataFrame:
    """Склеивает базовую таблицу (train/test) с нужными блоками признаков в Float32."""
    base_path = TRAIN_PATH if split == "train" else TEST_PATH
    base = pl.read_parquet(base_path)
    parts = [base] + [pl.read_parquet(FEATURES_DIR / f"{split}_{b}.parquet") for b in blocks]
    df = pl.concat(parts, how="horizontal")
    if only_positive and split == "train":
        df = df.filter(pl.col("target").max().over("search_id_code") > 0)
    return df


def main(force: bool = False) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pl.read_parquet(TRAIN_PATH)
    test_df = pl.read_parquet(TEST_PATH)

    # --- Block 1: context ---
    p_tr1, p_te1 = FEATURES_DIR / "train_b1_context.parquet", FEATURES_DIR / "test_b1_context.parquet"
    if force or not (p_tr1.exists() and p_te1.exists()):
        cat_stats = compute_category_stats(train_df, test_df)
        train_b1 = build_block1_context(train_df, cat_stats)
        test_b1 = build_block1_context(test_df, cat_stats)
        check_block1_context(train_df, test_df, train_b1, test_b1)
        train_b1.write_parquet(p_tr1)
        test_b1.write_parquet(p_te1)
        del train_b1, test_b1
        gc.collect()
    else:
        print("Block 1 уже существует — пропускаем.")

    # --- Block 2: history ---
    p_tr2, p_te2 = FEATURES_DIR / "train_b2_history.parquet", FEATURES_DIR / "test_b2_history.parquet"
    if force or not (p_tr2.exists() and p_te2.exists()):
        train_b2 = build_block2_history(train_df)
        test_b2 = build_block2_history(test_df)
        check_block2_history(train_df, test_df, train_b2, test_b2)
        train_b2.write_parquet(p_tr2)
        test_b2.write_parquet(p_te2)
        del train_b2, test_b2
        gc.collect()
    else:
        print("Block 2 уже существует — пропускаем.")

    # --- Block 3: text ---
    p_tr3, p_te3 = FEATURES_DIR / "train_b3_text.parquet", FEATURES_DIR / "test_b3_text.parquet"
    if force or not (p_tr3.exists() and p_te3.exists()):
        text_dicts = prepare_text_dicts()
        Q_mat, T_mat = fit_char_tfidf(text_dicts["q"]["norm_strs"], text_dicts["t"]["norm_strs"])
        train_b3 = build_block3_text(train_df, text_dicts, Q_mat, T_mat)
        test_b3 = build_block3_text(test_df, text_dicts, Q_mat, T_mat)
        del text_dicts, Q_mat, T_mat
        gc.collect()
        check_block3_text(train_df, test_df, train_b3, test_b3)
        train_b3.write_parquet(p_tr3)
        test_b3.write_parquet(p_te3)
        del train_b3, test_b3
        gc.collect()
    else:
        print("Block 3 уже существует — пропускаем.")

    # --- Block 4: freq & global ---
    p_tr4, p_te4 = FEATURES_DIR / "train_b4_freq.parquet", FEATURES_DIR / "test_b4_freq.parquet"
    if force or not (p_tr4.exists() and p_te4.exists()):
        title_stats, query_stats = compute_global_text_stats(train_df, test_df)
        train_b4 = build_block4_freq(train_df, title_stats, query_stats)
        test_b4 = build_block4_freq(test_df, title_stats, query_stats)
        check_block4_freq(train_df, test_df, train_b4, test_b4)
        train_b4.write_parquet(p_tr4)
        test_b4.write_parquet(p_te4)
        del train_b4, test_b4
        gc.collect()
    else:
        print("Block 4 уже существует — пропускаем.")

    print(f"\nГотово! Все 4 блока сохранены в {FEATURES_DIR}")


if __name__ == "__main__":
    main()