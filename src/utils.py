import logging
from typing import List
import pandas as pd

logging.basicConfig(format="%(asctime)s [%(filename)s:%(lineno)d] [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler()])
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def move_cols(df: pd.DataFrame, preceding_col: str, cols_to_move: List[str]) -> pd.DataFrame:
    """
    Helper function to move cols_to_move to the right of df[preceding_col]
    :param df: pd.DataFrame
    :param preceding_col: str
    :param cols_to_move: List[str]
    :return: pd.DataFrame
    """
    if preceding_col not in df.columns:
        raise ValueError(f"Missing preceding column {preceding_col} in df: {df.columns}")

    missing_cols = set(cols_to_move) - set(df.columns)
    if len(missing_cols) > 0:
        logger.warning(f"Tried to move columns that are missing in df: {missing_cols}")
        cols_to_move = [col for col in cols_to_move if col not in missing_cols]

    col_list = df.columns.tolist()
    preceding_index = col_list.index(preceding_col)

    # remove columns from col_list first
    for col in cols_to_move:
        col_list.pop(col_list.index(col))

    # then insert in correct position
    for i, col in enumerate(cols_to_move):
        col_list.insert(preceding_index + 1 + i, col)

    return df[col_list]
