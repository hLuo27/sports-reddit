import os
import sys
import polars as pl
import pandas as pd
from typing import Dict

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils


def aggregate_posts(df_posts: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate posts dataframe by date
    :param df_posts: pl.DataFrame
    :return: pl.DataFrame
    """
    utils.logger.info(f"Aggregating {df_posts.shape[0]} posts...")

    q = (df_posts.lazy()
         .group_by('created_et_date')
         .agg([pl.col('post_id').n_unique().alias('# Posts'),
               pl.col('# Comments').sum().alias('# Comments'),
               pl.col('author').n_unique().alias('# Unique Posting Users'),
               pl.col('score').mean().alias('Average # Upvotes/Post'),
               pl.col('upvote_ratio').mean().alias('Average Upvote Ratio/Post'),
               ]
              + [pl.col(f'roberta_{content_type}_sentiment').mean()
              .alias(f'Average Post {content_type.title()} Sentiment')
                 for content_type in ['title', 'text']
                 ]
              + [((pl.col(f'roberta_{content_type}_sentiment') * pl.col('# Comments')).sum()
                  / pl.col('# Comments').sum()
                  ).alias(f'Engagement Weighted Average Post {content_type.title()} Sentiment')
                 for content_type in ['title', 'text']
                 ]
              + [((pl.col(f'roberta_{content_type}_sentiment') * pl.col('score')).sum() / pl.col('score').sum()
                  ).alias(f'Agreement Weighted Average Post {content_type.title()} Sentiment')
                 for content_type in ['title', 'text']
                 ]
              )
         .with_columns(
        (pl.col('# Posts') / pl.col('# Comments')).alias('Average # Comments/Post')
    )
         .sort('created_et_date', descending=False)
         )

    df_agg_posts = q.collect()
    utils.logger.info(f"Successfully aggregated engagement + sentiment metrics into {df_agg_posts.shape[0]} rows")

    return df_agg_posts


def aggregate_comments(df_posts: pl.DataFrame, df_comments: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate comments dataframe by date
    :param df_posts: pl.DataFrame
    :param df_comments: pl.DataFrame
    :return: pl.DataFrame
    """
    # derive comment date in ET
    df_comments = (df_comments.with_columns(
        pl.from_pandas(utils.convert_utc(df_comments.to_pandas()['created_utc'])).alias('created_et')
    ).with_columns(
        pl.col('created_et').dt.strftime('%Y-%m-%d').alias('created_et_date')
    )
    )

    # Note: Need to add post author to comment data
    df_comments = (df_posts[['post_id', 'author']]
                   .rename({'author': 'author_post'})
                   .join(df_comments[['post_id', 'comment_id', 'created_et_date', 'author', 'text', 'is_op',
                                      'score', 'permalink', 'comment_level',
                                      'roberta_text_sentiment',
                                      ]],
                         on='post_id',
                         how='inner',
                         )
                   )

    assert df_comments.shape[0] <= df_comments.shape[0], "Post IDs were not unique when merging comments/posts"
    utils.logger.info(f"Aggregating {df_comments.shape[0]} comments...")

    q = (df_comments.lazy()
         .group_by('created_et_date')
         .agg([pl.col('author').n_unique().alias('# Unique Commenting Users'),
               (pl.col("author_post").append(pl.col("author"))).n_unique().alias("# Unique Involved Users"),
               # post OR comment
               pl.col('score').mean().alias('Average # Upvotes/Comment'),
               pl.col(f'roberta_text_sentiment').mean().alias(f'Average Comment Text Sentiment'),
               ((pl.col(f'roberta_text_sentiment') * pl.col('score')).sum() / pl.col('score').sum()
                ).alias(f'Agreement Weighted Average Comment Text Sentiment'),
               ]
              )
         .sort('created_et_date', descending=False)
         )

    df_agg_comments = q.collect()
    assert (df_agg_comments['# Unique Involved Users'] >= df_agg_comments['# Unique Commenting Users']).all()
    utils.logger.info(f"Successfully aggregated engagement + sentiment metrics into {df_agg_comments.shape[0]} rows")

    return df_agg_comments


def aggregate_all(dict_sentiment: Dict[str, pd.DataFrame]) -> pl.DataFrame:
    """
    Wrapper function around aggregating all posts/comments
    :param dict_sentiment: Dict
    :return: pl.DataFrame
    """
    df_posts, df_comments = pl.from_pandas(dict_sentiment['posts']), pl.from_pandas(dict_sentiment['comments'])
    df_agg_posts = aggregate_posts(df_posts)
    df_agg_comments = aggregate_comments(df_posts, df_comments)

    df_agg = df_agg_posts.join(df_agg_comments,
                               on='created_et_date',
                               how='full',
                               coalesce=True,
                               )
    utils.logger.info(f"Successfully aggregated posts/comments, resulting in {df_agg.shape[0]} rows")

    return df_agg
