import os
import sys
import polars as pl
import pandas as pd
from typing import Dict
from tqdm import tqdm

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils


def preprocess_aggregate(df_schedule: pl.DataFrame, dict_sentiment: Dict[str, pl.DataFrame],
                         ) -> [pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Process schedule, posts, and comments prior to aggregation
    :param df_schedule: pl.DataFrame
    :param dict_sentiment: dict
    :return: pl.DataFrame, pl.DataFrame, pl.DataFrame
    """
    utils.logger.info("Processing schedule prior to aggregation...")
    # Derive 24h window after each game
    df_schedule = (df_schedule.with_columns(
        pl.col('Datetime (ET)').str.to_datetime().dt.convert_time_zone('America/Toronto').alias('Datetime (ET)'),
        ((pl.lit(60) * (pl.col('Duration').str.split(":").list.get(0).str.to_integer())
          + pl.col('Duration').str.split(":").list.get(1).str.to_integer())
         * 60 * 1_000_000).cast(pl.Duration).alias("Duration (Timedelta)")  # mins to nanoseconds prior to casting
    )
        .with_columns(
        (pl.col('Datetime (ET)') + pl.col('Duration (Timedelta)')).alias('Event Window Start'),
        (pl.col('Datetime (ET)').shift(-1).alias('Next Event Datetime (ET)')),
    )
        .with_columns(
        (pl.col('Event Window Start').dt.offset_by("1d")).alias('Event Window End')
    )
        .with_columns(
        # Set event window end to be start of next game if within 24 hours
        (pl.when(pl.col('Event Window End') > pl.col('Next Event Datetime (ET)'))
         .then(pl.col('Next Event Datetime (ET)'))
         .otherwise(pl.col('Event Window End'))).alias('Event Window End'),
    )
    )

    df_posts, df_comments = pl.from_pandas(dict_sentiment['posts']), pl.from_pandas(dict_sentiment['comments'])

    utils.logger.info("Processing posts prior to aggregation...")
    df_posts = df_posts.with_columns(
        pl.col('created_et').dt.replace_time_zone('America/Toronto', ambiguous='earliest').alias('created_et')
    )

    assert dict_sentiment['posts'].shape[0] == df_posts.shape[0], \
        "Missing Reddit data for some posts where we got sentiment scores"

    df_posts = add_boxscore_index(df_posts, df_schedule)

    utils.logger.info("Processing comments prior to aggregation...")
    df_comments = (df_comments.with_columns(
        pl.from_pandas(utils.convert_utc(df_comments.to_pandas()['created_utc'])).alias('created_et')
    ).with_columns(
        pl.col('created_et').dt.replace_time_zone('America/Toronto', ambiguous='earliest').alias('created_et'),
        pl.col('created_et').dt.strftime('%Y-%m-%d').alias('created_et_date')
    )
    )

    # Note: Need to add post author to comment data
    df_comments = (df_posts[['post_id', 'author']]
        .rename({'author': 'author_post'})
        .join(
        df_comments[['post_id', 'comment_id', 'created_et', 'created_et_date', 'author', 'text', 'is_op',
                     'score', 'permalink', 'comment_level',
                     'roberta_text_sentiment',
                     ]],
        on='post_id',
        how='inner',
    )
    )

    assert df_comments.shape[0] <= df_comments.shape[0], "Post IDs were not unique when merging comments/posts"

    df_comments = add_boxscore_index(df_comments, df_schedule)

    return df_schedule, df_posts, df_comments


def add_boxscore_index(df: pl.DataFrame, df_schedule: pl.DataFrame) -> pl.DataFrame:
    """
    Assign each post or comment in df to the 24h period after a game
    :param df: pl.DataFrame
    :param df_schedule: pl.DataFrame
    :return: pl.DataFrame
    """
    utils.logger.info("Assigning each post or comment to a game...")
    df = df.with_columns(
        pl.lit(None).alias('boxscore_index')
    )
    for row in tqdm(df_schedule.to_dicts()):
        df = df.with_columns(
            pl.when(pl.col('created_et').is_between(row['Event Window Start'], row['Event Window End']))
                .then(pl.lit(row['boxscore_index'])).otherwise(pl.col('boxscore_index')).alias('boxscore_index'),
        )

    return df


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


def aggregate_all(df_schedule: pl.DataFrame, dict_sentiment: Dict[str, pd.DataFrame]) -> pl.DataFrame:
    """
    Wrapper function around aggregating all posts/comments
    :param df_schedule: pl.DataFrame
    :param dict_sentiment: Dict
    :return: pl.DataFrame
    """
    df_schedule, df_posts, df_comments = preprocess_aggregate(df_schedule, dict_sentiment)
    df_agg_posts = aggregate_posts(df_posts)
    df_agg_comments = aggregate_comments(df_posts, df_comments)

    df_agg = df_agg_posts.join(df_agg_comments,
                               on='created_et_date',
                               how='full',
                               coalesce=True,
                               )
    utils.logger.info(f"Successfully aggregated posts/comments, resulting in {df_agg.shape[0]} rows")

    return df_agg
