import gc
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from src.config import OOF_DIR
from src.features import ALL_BLOCKS, DRIFT_HIST_COLS, load_dataset_with_features
from src.metrics import ndcg_at_10
from src.submission import make_submission
from src.validation import (
    evaluate_lodo,
    get_group_sizes,
    holdout_split,
    iter_lodo_splits,
    to_lgbm_rank_labels,
)

EXCLUDE_COLS = {
    "search_id_code",
    "item_id_code",
    "query_code",
    "title_code",
    "target",
    "day",
}

CAT_COLS = ["category"]

# Признаки Block 4, зависящие от размера периода (3.24x сдвиг) и смены режима pctr между днями 0-2 и 3-4:
# pctr_diff_item_mean на днях 3-4 тайно восстанавливал несжатый pctr дней 0-2 (в test такого перехода нет!).
SHIFTED_PERIOD_COLS = [
    "item_mean_pctr_period",
    "pctr_diff_item_mean",
    "item_impr_rate",
    "item_unique_queries_ratio",
]

DEFAULT_LAMBDARANK_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [10],
    "label_gain": [0, 1, 3],
    "lambdarank_truncation_level": 15,
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 80,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": -1,
    "force_col_wise": True,
    "verbose": -1,
    "seed": 42,
}


def get_feature_cols(df: pl.DataFrame, extra_drop: list[str] | set[str] | None = None) -> list[str]:
    drop = set(EXCLUDE_COLS)
    if extra_drop:
        drop |= set(extra_drop)
    return [c for c in df.columns if c not in drop]


def df_to_numpy_float32(df: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Компактная матрица Float32 для LightGBM (null -> NaN, который LightGBM понимает нативно)."""
    return df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()


def zscore_within_search(df: pl.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Нормирует скоры внутри каждой выдачи (нужно для честного усреднения фолдов и ансамбля)."""
    return (
        df.select("search_id_code")
        .with_columns(pl.Series("_s", scores, dtype=pl.Float64))
        .select(
            (
                (pl.col("_s") - pl.col("_s").mean().over("search_id_code"))
                / (pl.col("_s").std().over("search_id_code").fill_null(0.0) + 1e-6)
            ).alias("z")
        )["z"]
        .to_numpy()
    )


def train_fold(
    tr_df: pl.DataFrame,
    va_df: pl.DataFrame,
    feature_cols: list[str],
    params: dict,
    num_boost_round: int = 2500,
    early_stopping_rounds: int = 100,
) -> tuple[lgb.Booster, np.ndarray, float]:
    cat_feats = [c for c in CAT_COLS if c in feature_cols]

    X_tr = df_to_numpy_float32(tr_df, feature_cols)
    y_tr = to_lgbm_rank_labels(tr_df["target"])
    g_tr = get_group_sizes(tr_df)

    X_va = df_to_numpy_float32(va_df, feature_cols)
    y_va = to_lgbm_rank_labels(va_df["target"])
    g_va = get_group_sizes(va_df)

    dtrain = lgb.Dataset(
        X_tr, label=y_tr, group=g_tr,
        feature_name=feature_cols, categorical_feature=cat_feats,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        X_va, label=y_va, group=g_va,
        feature_name=feature_cols, categorical_feature=cat_feats,
        reference=dtrain, free_raw_data=True,
    )

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(200),
        ],
    )

    val_preds = model.predict(X_va, num_iteration=model.best_iteration)
    our_ndcg = ndcg_at_10(va_df, val_preds)
    lgb_ndcg = model.best_score["val"]["ndcg@10"]
    print(
        f"  best_iter={model.best_iteration:4d} | "
        f"lgb_ndcg@10={lgb_ndcg:.5f} | our_ndcg@10={our_ndcg:.5f} "
        f"(diff={our_ndcg - lgb_ndcg:+.5f})"
    )

    del X_tr, X_va, dtrain, dval
    gc.collect()
    return model, val_preds, our_ndcg


def print_feature_importance(models: list[lgb.Booster], feature_cols: list[str], top_n: int = 25) -> pl.DataFrame:
    gains = np.mean([m.feature_importance(importance_type="gain") for m in models], axis=0)
    splits = np.mean([m.feature_importance(importance_type="split") for m in models], axis=0)
    total_gain = gains.sum()
    imp = (
        pl.DataFrame({
            "feature": feature_cols,
            "gain_share%": np.round(gains / total_gain * 100, 2),
            "avg_splits": np.round(splits, 1),
            "is_drift_hist": [c in DRIFT_HIST_COLS for c in feature_cols],
        })
        .sort("gain_share%", descending=True)
    )
    drift_share = imp.filter(pl.col("is_drift_hist"))["gain_share%"].sum()
    print(f"\n=== Топ-{top_n} признаков по gain (суммарная доля дрейфующей истории: {drift_share:.2f}%) ===")
    with pl.Config(tbl_rows=top_n, tbl_width_chars=120):
        print(imp.head(top_n))
    return imp


def analyze_shap_and_errors(
    model: lgb.Booster,
    va_df: pl.DataFrame,
    val_preds: np.ndarray,
    feature_cols: list[str],
    shap_sample: int = 12_000,
) -> None:
    # 1. Точный TreeSHAP через встроенный C++ движок LightGBM (pred_contrib=True) на сэмпле дня 4
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    idx = rng.choice(va_df.height, size=min(shap_sample, va_df.height), replace=False)
    X_sub = df_to_numpy_float32(va_df[idx], feature_cols)
    shap_vals = model.predict(X_sub, num_iteration=model.best_iteration, pred_contrib=True)[:, :-1]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    # Направление влияния: корреляция значения признака с его SHAP-вкладом
    dirs = []
    for j in range(len(feature_cols)):
        col_v = X_sub[:, j]
        mask = np.isfinite(col_v)
        if mask.sum() > 20 and np.std(col_v[mask]) > 1e-8:
            corr = float(np.corrcoef(col_v[mask], shap_vals[mask, j])[0, 1])
        else:
            corr = 0.0
        dirs.append(round(corr, 3))
    shap_df = (
        pl.DataFrame({
            "feature": feature_cols,
            "mean_abs_shap": np.round(mean_abs, 4),
            "dir_corr": dirs,
        })
        .sort("mean_abs_shap", descending=True)
    )
    print(f"\n=== Топ-20 признаков по SHAP (сэмпл {len(idx):,}, {time.perf_counter() - t0:.1f}с) ===")
    with pl.Config(tbl_rows=20, tbl_width_chars=120):
        print(shap_df.head(20))

    # 2. Анализ ошибок по топ-10 категориям: pctr vs LightGBM
    va_eval = va_df.select(["search_id_code", "item_id_code", "category", "pctr", "target", "search_size"]).with_columns(
        pl.Series("pred", val_preds, dtype=pl.Float64)
    )
    top_cats = (
        va_eval.group_by("category")
        .agg(n_searches=pl.col("search_id_code").n_unique())
        .sort("n_searches", descending=True)
        .head(10)["category"]
        .to_list()
    )
    cat_rows = []
    for c in top_cats:
        sub = va_eval.filter(pl.col("category") == c)
        sc_pctr = ndcg_at_10(sub, sub["pctr"])
        sc_lgb = ndcg_at_10(sub, sub["pred"])
        cat_rows.append({
            "category": c,
            "pos_searches": sub["search_id_code"].n_unique(),
            "pctr_ndcg": round(sc_pctr, 5),
            "lgbm_ndcg": round(sc_lgb, 5),
            "gain": round(sc_lgb - sc_pctr, 5),
        })
    print("\n=== Прирост LightGBM над pctr по топ-10 категориям (день 4) ===")
    with pl.Config(tbl_rows=15, tbl_width_chars=120):
        print(pl.DataFrame(cat_rows))

    # 3. Анализ ошибок по размеру выдачи
    va_sz = va_eval.with_columns(
        size_bin=pl.when(pl.col("search_size") <= 10).then(pl.lit("1: 1-10"))
        .when(pl.col("search_size") <= 25).then(pl.lit("2: 11-25"))
        .when(pl.col("search_size") <= 35).then(pl.lit("3: 26-35"))
        .when(pl.col("search_size") <= 50).then(pl.lit("4: 36-50"))
        .otherwise(pl.lit("5: 51-100"))
    )
    sz_rows = []
    for sb in sorted(va_sz["size_bin"].unique().to_list()):
        sub = va_sz.filter(pl.col("size_bin") == sb)
        sc_pctr = ndcg_at_10(sub, sub["pctr"])
        sc_lgb = ndcg_at_10(sub, sub["pred"])
        sz_rows.append({
            "size_bin": sb,
            "pos_searches": sub["search_id_code"].n_unique(),
            "pctr_ndcg": round(sc_pctr, 5),
            "lgbm_ndcg": round(sc_lgb, 5),
            "gain": round(sc_lgb - sc_pctr, 5),
        })
    print("\n=== Прирост LightGBM над pctr по размеру выдачи (день 4) ===")
    with pl.Config(tbl_rows=10, tbl_width_chars=120):
        print(pl.DataFrame(sz_rows))


def run_lodo_experiment(
    exp_name: str,
    params: dict | None = None,
    extra_drop: list[str] | set[str] | None = None,
    blocks: tuple[str, ...] = ALL_BLOCKS,
    save_oof: bool = True,
    predict_test: bool = True,
    submission_name: str | None = None,
) -> dict:
    t0 = time.perf_counter()
    params = dict(DEFAULT_LAMBDARANK_PARAMS if params is None else params)

    print(f"\n================ {exp_name} ================")
    train_pos = load_dataset_with_features("train", blocks=blocks, only_positive=True)
    feature_cols = get_feature_cols(train_pos, extra_drop=extra_drop)
    print(f"Позитивных строк train: {train_pos.height:,} | признаков: {len(feature_cols)}")

    oof_preds = np.zeros(train_pos.height, dtype=np.float64)
    models: list[lgb.Booster] = []
    best_iters: list[int] = []
    day4_model = None
    day4_va = None
    day4_preds = None

    for val_day, f_tr, f_va in iter_lodo_splits(train_pos):
        print(f"\n--- Fold val_day={val_day} (train={f_tr.height:,}, val={f_va.height:,}) ---")
        model, val_preds, _ = train_fold(f_tr, f_va, feature_cols, params)
        mask = (train_pos["day"] == val_day).to_numpy()
        oof_preds[mask] = val_preds
        models.append(model)
        best_iters.append(model.best_iteration)
        if val_day == 4:
            day4_model = model
            day4_va = f_va
            day4_preds = val_preds

    res = evaluate_lodo(train_pos, oof_preds)
    print(f"\n>>> {exp_name} LODO ИТОГ (время {time.perf_counter() - t0:.1f}с):")
    print(
        f"    day4={res['day4']:.5f} | LODO={res['lodo_mean']:.5f} ± {res['lodo_std']:.5f} | "
        f"overall={res['overall']:.5f} | avg_best_iter={np.mean(best_iters):.0f}"
    )
    print("    по дням:", {d: round(v, 5) for d, v in res["by_day"].items()})

    print_feature_importance(models, feature_cols, top_n=25)
    analyze_shap_and_errors(day4_model, day4_va, day4_preds, feature_cols)

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    if save_oof:
        oof_path = OOF_DIR / f"{exp_name}_oof.parquet"
        train_pos.select(["search_id_code", "item_id_code", "day", "target"]).with_columns(
            pl.Series("score", oof_preds, dtype=pl.Float64)
        ).write_parquet(oof_path)
        print(f"\nOOF сохранён: {oof_path}")

    del train_pos, day4_va
    gc.collect()

    if predict_test:
        test_full = load_dataset_with_features("test", blocks=blocks, only_positive=False)
        X_test = df_to_numpy_float32(test_full, feature_cols)
        # Усредняем z-score нормированные внутри выдачи прогнозы 5 фолдов (бэггинг из коробки!)
        test_preds = np.zeros(test_full.height, dtype=np.float64)
        for m in models:
            raw_p = m.predict(X_test, num_iteration=m.best_iteration)
            test_preds += zscore_within_search(test_full, raw_p) / len(models)

        test_oof_path = OOF_DIR / f"{exp_name}_test.parquet"
        test_full.select(["search_id_code", "item_id_code"]).with_columns(
            pl.Series("score", test_preds, dtype=pl.Float64)
        ).write_parquet(test_oof_path)
        print(f"Test прогнозы сохранены: {test_oof_path}")

        if submission_name is not None:
            out_path = make_submission(test_full, test_preds, name=submission_name)
            print(f"Сабмит упакован: {out_path}")

        del test_full, X_test
        gc.collect()

    return {
        "exp_name": exp_name,
        "res": res,
        "best_iters": best_iters,
        "n_features": len(feature_cols),
    }


if __name__ == "__main__":
    run_lodo_experiment(
        exp_name="m02_lgbm_v1_clean",
        params=DEFAULT_LAMBDARANK_PARAMS,
        extra_drop=SHIFTED_PERIOD_COLS,
        save_oof=True,
        predict_test=True,
        submission_name="sub02_lgbm_v1_clean",
    )
