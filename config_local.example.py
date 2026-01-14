from config import *  # noqa: F403

# Optional: switch profile with ONE line.
# - "sample": uses repo demo data in `sample_data/`
# - "personal": uses `Account.csv`, `Stock_info.csv`, `my_stock_data/` (all gitignored)
DATA_PROFILE = "sample"
_paths = resolve_data_profile(DATA_PROFILE)  # noqa: F405
TRANSACTIONS_FILE_PATH = _paths["TRANSACTIONS_FILE_PATH"]
STOCK_INFO_FILE_PATH = _paths["STOCK_INFO_FILE_PATH"]
DATA_FOLDER = _paths["DATA_FOLDER"]

# Example local overrides:
# TRANSACTIONS_FILE_PATH = r"C:\Users\yourname\Downloads\Account.csv"
# STOCK_INFO_FILE_PATH = "Stock_info.csv"
# DATA_FOLDER = "my_stock_data"
# DASH_PORT = 5058
