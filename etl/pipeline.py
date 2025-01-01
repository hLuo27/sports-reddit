import os
import sys
import pandas as pd
from tqdm import tqdm

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.config as cfg
import src.utils as utils
from etl.reddit import pull_reddit
from etl.irrelevant_classifier import classify_irrelevant
from etl.sentiment import calculate_sentiment_pipeline
from etl.aggregation import aggregate_all

all_sentiment_modes = ['posts', 'comments']


def processing_pipeline(subreddit_name: str, start_date: str, end_date: str):
    df_posts, df_comments = pull_reddit(subreddit_name, start_date, end_date)
    df_posts_relevant, df_comments_relevant = classify_irrelevant(df_posts, df_comments)

    dict_sentiment = calculate_sentiment_pipeline(subreddit_name, start_date, end_date,
                                                  dict_input={'posts': df_posts_relevant,
                                                              'comments': df_comments_relevant,
                                                              },
                                                  )
    df_agg = aggregate_all(dict_sentiment)


if __name__ == "__main__":
    # post-COVID season 2023-24 is [2023-07-01, 2024-06-30]
    processing_pipeline(subreddit_name="leafs", start_date="2023-07-01", end_date="2024-06-30")
