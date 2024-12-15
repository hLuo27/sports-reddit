import os
import sys
import pandas as pd
import numpy as np
import polars as pl

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils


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


def classify_irrelevant() -> pd.DataFrame:
    """
    Metadata-based classification for irrelevant posts
    :return: pd.DataFrame
    """
    df_posts = load_posts(f'{base_dir}data/derived/leafs_posts_sentiment_2023-07-01_2024-06-30 v04.xlsx',
                          f'{base_dir}data/derived/leafs_comments_sentiment_2023-07-01_2024-06-30 v02.xlsx')
    df_relevance_input = df_posts[['title', 'post_id', 'text', 'score', 'upvote_ratio', '# Comments']].copy()

    low_engagement_posts = (df_relevance_input['score'] <= 1) & (df_relevance_input['# Comments'] <= 1)
    utils.logger.info(f"Found {np.round(100 * low_engagement_posts.sum() / df_relevance_input.shape[0], 1)}% "
                      f"low-engagement posts")

    downvoted_posts = df_relevance_input['upvote_ratio'] < 0.3
    utils.logger.info(f"Found {np.round(100 * downvoted_posts.sum() / df_relevance_input.shape[0], 1)}% "
                      f"highly-downvoted posts")

    df_relevant = df_relevance_input.loc[~ (low_engagement_posts | downvoted_posts)].copy()
    utils.logger.info(f"Found {np.round(100 * df_relevant.shape[0] / df_relevance_input.shape[0], 1)}% "
                      f"relevant posts")

    return df_relevant


if __name__ == "__main__":
    classify_irrelevant()
