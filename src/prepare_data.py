import polars as pl
from src.config import (
    ITEM_ID_MAP_PATH,
    QUERIES_PATH,
    SEARCH_ID_MAP_PATH,
    TEST_CSV_PATH,
    TEST_PATH,
    TITLES_PATH,
    TRAIN_CSV_PATH,
    TRAIN_PATH,
)

def convert_data_to_parquet():
    COMMON_SCHEMA = {
        'search_id': pl.String,
        'item_id': pl.String,
        'query': pl.String,
        'title': pl.String,
        'day': pl.Int8,
        'user_known': pl.Int8,
        'user_history_present': pl.Int8,
        'category': pl.Int16,
        'user_views_7d': pl.Int16,
        'user_item_views_7d': pl.Int16,
        'user_logcat_views_7d': pl.Int16,
        'location_id': pl.Int32,
        'user_logcat_median_view_price_7d': pl.Int32,
        'price': pl.Int64,
        'pctr': pl.Float32,
        'item_age_days': pl.Float32,
        'user_item_hours_since_view': pl.Float32,
        'user_logcat_view_share_7d': pl.Float32,
        'user_logcat_hours_since_view': pl.Float32,
        'price_vs_user_logcat_median_7d': pl.Float32
    }

    TRAIN_SCHEMA = {**COMMON_SCHEMA, 'target': pl.Int8}

    train_csv = pl.read_csv(TRAIN_CSV_PATH, schema_overrides=TRAIN_SCHEMA)
    test_csv = pl.read_csv(TEST_CSV_PATH, schema_overrides=COMMON_SCHEMA)


    # по правилам метрики NDCG@10 при равных скорах выше ставится объявление 
    # с лексикографически меньшим исходным строковым item_id. Когда целые коды назначены строго в алфавитном порядке исходных строк, 
    # сравнение целых чисел item_id_code математически совпадает со сравнением исходных строк
    #  функция метрики будет работать быстрее и без подгрузки 24-символьных хэшей.
    item_id_map = (pl.concat([train_csv[['item_id']], test_csv[['item_id']]])
        .drop_nulls()
        .unique()
        .sort("item_id")
        .with_row_index("item_id_code")
        .with_columns(pl.col("item_id_code").cast(pl.Int32))
    )

    search_id_map = (pl.concat([train_csv[['search_id']], test_csv[['search_id']]])
        .drop_nulls()
        .unique()
        .sort("search_id")
        .with_row_index("search_id_code")
        .with_columns(pl.col("search_id_code").cast(pl.Int32))
    )

    # зачем удалять null из справочника: 
    # при левом соединении (left join) по строковому ключу строки, 
    # где текст отсутствует (null), просто получат null в query_id / title_id 
    # и не размножатся. При этом не потеряем информацию о том, 
    # что текста не было (в отличие от замены на пустую строку).

    queries = (pl.concat([train_csv[['query']], test_csv[['query']]])
        .drop_nulls()
        .unique()
        .sort("query")
        .with_row_index("query_code")
        .with_columns(pl.col("query_code").cast(pl.Int32))
    )

    titles = (pl.concat([train_csv[['title']], test_csv[['title']]])
        .drop_nulls()
        .unique()
        .sort("title")
        .with_row_index("title_code")
        .with_columns(pl.col("title_code").cast(pl.Int32))
    )

    encoded_train = (
        train_csv
            .join(item_id_map, on="item_id", how="left")
            .join(search_id_map, on="search_id", how="left")
            .join(queries, on="query", how="left")
            .join(titles, on="title", how="left")
            .drop(["item_id", "search_id", "query", "title"])
            .sort(['search_id_code', 'item_id_code'])
    )

    encoded_test = (
        test_csv
            .join(item_id_map, on="item_id", how="left")
            .join(search_id_map, on="search_id", how="left")
            .join(queries, on="query", how="left")
            .join(titles, on="title", how="left")
            .drop(["item_id", "search_id", "query", "title"])
            .sort(['search_id_code', 'item_id_code'])
        )

    assert (
        encoded_train['search_id_code'].null_count() == 0 and
        encoded_train['item_id_code'].null_count() == 0 and
        encoded_test['search_id_code'].null_count() == 0 and
        encoded_test['item_id_code'].null_count() == 0
    )

    assert train_csv['query'].null_count() == encoded_train['query_code'].null_count()
    assert train_csv['title'].null_count() == encoded_train['title_code'].null_count()

    assert test_csv['query'].null_count() == encoded_test['query_code'].null_count()
    assert test_csv['title'].null_count() == encoded_test['title_code'].null_count()

    assert item_id_map["item_id"].is_sorted()
    assert search_id_map["search_id"].is_sorted()
    assert queries["query"].is_sorted()
    assert titles["title"].is_sorted()

    assert encoded_train.height == train_csv.height
    assert encoded_test.height == test_csv.height

    encoded_train.write_parquet(TRAIN_PATH)
    encoded_test.write_parquet(TEST_PATH)
    item_id_map.write_parquet(ITEM_ID_MAP_PATH)
    search_id_map.write_parquet(SEARCH_ID_MAP_PATH)
    queries.write_parquet(QUERIES_PATH)
    titles.write_parquet(TITLES_PATH)

    del train_csv
    del test_csv
    del encoded_test
    del encoded_train

    reloaded = pl.read_parquet(TRAIN_PATH)
    print(f"TRAIN: RAM: {reloaded.estimated_size('mb'):.1f} MB, shape: {reloaded.shape}")

    reloaded = pl.read_parquet(TEST_PATH)
    print(f"TEST: RAM: {reloaded.estimated_size('mb'):.1f} MB, shape: {reloaded.shape}")

    train_schema = {k: v for k, v in pl.read_parquet_schema(TRAIN_PATH).items() if k != "target"}
    test_schema = dict(pl.read_parquet_schema(TEST_PATH))
    assert train_schema == test_schema

if __name__ == '__main__':
    convert_data_to_parquet()