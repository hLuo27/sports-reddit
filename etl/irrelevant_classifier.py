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


def classify_irrelevant(df_posts: pd.DataFrame, df_comments: pd.DataFrame) -> [pd.DataFrame, pd.DataFrame]:
    """
    Metadata-based classification for irrelevant posts
    :param df_posts: pd.DataFrame
    :param df_comments: pd.DataFrame
    :return: pd.DataFrame, pd.DataFrame
    """
    utils.logger.info(f"Deriving # comments per post")
    q = (pl.from_pandas(df_comments)
         .lazy()
         .group_by("post_id")
         .agg(pl.col("comment_id").count().alias("# Comments"))
         )
    df_counts = q.collect()

    utils.logger.info("Now merging with all posts")
    df_posts = (pl.from_pandas(df_posts)
                .join(df_counts, on='post_id', how='left')
                .with_columns(pl.col("# Comments").fill_null(0).alias("# Comments"))
                .to_pandas()
                )

    df_relevance_input = df_posts[['title', 'post_id', 'text', 'score', 'upvote_ratio', '# Comments']].copy()

    low_engagement_posts = (df_relevance_input['score'] <= 1) & (df_relevance_input['# Comments'] <= 1)
    utils.logger.info(f"Found {np.round(100 * low_engagement_posts.sum() / df_relevance_input.shape[0], 1)}% "
                      f"low-engagement posts")

    downvote_threshold = df_relevance_input['upvote_ratio'].quantile(0.1)
    downvoted_posts = df_relevance_input['upvote_ratio'] < downvote_threshold
    utils.logger.info(f"Found {np.round(100 * downvoted_posts.sum() / df_relevance_input.shape[0], 1)}% "
                      f"highly-downvoted posts using threshold {downvote_threshold}")

    df_relevant = df_relevance_input.loc[~ (low_engagement_posts | downvoted_posts)].copy()
    utils.logger.info(f"Found {np.round(100 * df_relevant.shape[0] / df_relevance_input.shape[0], 1)}% "
                      f"relevant posts")

    df_comments_relevant = df_comments.loc[df_comments['post_id'].isin(df_relevant['post_id'].unique())].copy()
    utils.logger.info(f"Found {np.round(100 * df_comments_relevant.shape[0] / df_comments.shape[0], 1)}% "
                      f"comments belonging to a relevant post")

    return df_relevant, df_comments_relevant


if __name__ == "__main__":
    df_posts_all = pd.read_excel(f'{base_dir}data/derived/leafs_posts_sentiment_2023-07-01_2024-06-30 v04.xlsx')
    df_comments_all = pd.read_excel(f'{base_dir}data/derived/leafs_comments_sentiment_2023-07-01_2024-06-30 v02.xlsx')
    classify_irrelevant(df_posts_all, df_comments_all)
