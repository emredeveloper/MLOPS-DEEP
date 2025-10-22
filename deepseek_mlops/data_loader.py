import logging  # Added import for logging
from typing import Optional

from deepseek_mlops.pandas_compat import pd
from sklearn.datasets import load_iris

from deepseek_mlops.utils import log


def load_data(data_path: Optional[str] = None):
    """Loads the Iris dataset or a dataset from the provided path."""
    try:
        if data_path:
            log(f"[INFO] Loading dataset from {data_path}.")
            df = pd.read_csv(data_path)
        else:
            iris = load_iris()
            df = pd.DataFrame(iris.data, columns=iris.feature_names)
            df['target'] = iris.target
            log("[INFO] Iris dataset loaded successfully.")
        return df
    except Exception as e:
        log(f"[ERROR] Error loading data: {e}", level=logging.ERROR)
        return None
