import os
import sys
import pandas as pd
from tqdm import tqdm
from typing import Dict, List
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import re
import polars as pl

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils
import src.llm_utils as llm_utils


def load_posts(posts_filepath: str, comments_filepath: str) -> pd.DataFrame:
    """
    Load all posts, derive # comments per post, and add that as a column
    :param posts_filepath: str
    :param comments_filepath: str
    :return: pd.DataFrame
    """
    utils.logger.info(f"Deriving # comments per post")
    q = (pl.read_excel(comments_filepath)
         .lazy()
         .group_by("post_id")
         .agg(pl.col("comment_id").count().alias("# Comments"))
         )
    df_counts = q.collect()

    utils.logger.info("Now merging with all posts")
    df_posts = (pl.read_excel(posts_filepath)
                .join(df_counts, on='post_id', how='left')
                .with_columns(pl.col("# Comments").fill_null(0).alias("# Comments"))
                .to_pandas()
                )

    return df_posts


def classify_spam_keyword(df_posts: pd.DataFrame) -> pd.DataFrame:
    """
    Use high-precision keywords to classify posts as spam
    :param df_posts: pd.DataFrame
    :return: pd.DataFrame
    """
    spam_keywords = ['gift card', 'crypto', 'coupon', 'code']
    utils.logger.info(f"Using following keywords for spam classification: {spam_keywords}")

    df_posts['keyword_spam'] = False
    df_posts.loc[(df_posts['title'].notnull())
                 & (df_posts['title'].str.lower().str.contains("|".join(spam_keywords))),
                 'keyword_spam'] = True

    utils.logger.info(f"Found {np.round(100 * df_posts['keyword_spam'].mean(), 1)}% posts as spam using keywords")

    return df_posts


def classify_spam_llm(df_posts: pd.DataFrame) -> pd.DataFrame:
    """

    :param df_posts:
    :return:
    """
    utils.logger.info("Deriving prompt for LLM spam classification")
    df_posts['llm_spam_prompt'] = (
            "Post Title: ```"
            + df_posts['title'].str.strip().str[:100]
            + "``` "
    )

    df_posts.loc[df_posts['text'].notnull(), 'llm_spam_prompt'] += (
            "Post Text: ```"
            + df_posts.loc[df_posts['text'].notnull(), 'text'].str.strip().str[:100]
            + "``` "
    )

    df_posts['llm_spam_prompt'] += "Is this a spam post, such as someone selling a product? Respond 1 if yes, 0 if not."

    for model_type in ['qwen']:
        utils.logger.info(f"Classifying posts as spam using {model_type} LLM")
        llm_col = f'llm_{model_type}_spam'
        df_posts[llm_col] = llm_utils.query_llm_all(model_type,
                                                    system_prompt="You are an expert Reddit moderator.",
                                                    all_prompts=df_posts['llm_spam_prompt'],
                                                    batch_size=100,
                                                    )
        df_posts[llm_col] = np.where(df_posts[llm_col] == 0, False, True)
        utils.logger.info(f"Found {np.round(100 * df_posts[llm_col].mean(), 1)}% posts as spam using {model_type} "
                          f"LLM.")

    return df_posts


def classify_spam():
    df_posts = load_posts(f'{base_dir}data/derived/leafs_posts_sentiment_2023-07-01_2024-06-30 v02.xlsx',
                          f'{base_dir}data/derived/leafs_comments_sentiment_2023-07-01_2024-06-30 v02.xlsx')
    df_posts = classify_spam_keyword(df_posts)
    df_posts = classify_spam_llm(df_posts)

    # empirically-derived threshold for low engagement score
    utils.logger.info(f"Tagging spam posts as those with a matching high-precision spam keyword OR low-engagement "
                      f"score + LLM spam classification")
    df_posts['spam'] = False
    df_posts.loc[((df_posts['score'] <= 1) & df_posts['llm_qwen_spam'] & (df_posts['# Comments'] < 3))
                 | df_posts['keyword_spam'], 'spam'] = True
    utils.logger.info(f"Found {np.round(100 * df_posts['spam'].mean(), 1)}% posts as spam using hybrid algorithm.")

    df_posts.to_excel(f'{base_dir}data/derived/leafs_posts_sentiment_2023-07-01_2024-06-30 v03.xlsx', index=False)


if __name__ == "__main__":
    classify_spam()
