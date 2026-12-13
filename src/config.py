from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1].resolve()

ASSIGNMENT_DIR = PROJECT_ROOT / "assignments_files"
DATA_PATH = PROJECT_ROOT / "data"
FEATURES_DIR = DATA_PATH / "features"
OOF_DIR = DATA_PATH / "oof"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

TRAIN_CSV_PATH = ASSIGNMENT_DIR / "train.csv.gz"
TEST_CSV_PATH = ASSIGNMENT_DIR / "test.csv.gz"
SAMPLE_SUBMISSION_PATH = ASSIGNMENT_DIR / "sample_submission.csv"

TRAIN_PATH = DATA_PATH / "train.parquet"
TEST_PATH = DATA_PATH / "test.parquet"

ITEM_ID_MAP_PATH = DATA_PATH / "item_id_map.parquet"
SEARCH_ID_MAP_PATH = DATA_PATH / "search_id_map.parquet"
QUERIES_PATH = DATA_PATH / "queries.parquet"
TITLES_PATH = DATA_PATH / "titles.parquet"
