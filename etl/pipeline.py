import os
import sys
import pickle

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils
from etl.reddit import pull_reddit
from etl.irrelevant_classifier import classify_irrelevant
from etl.sentiment import calculate_sentiment_pipeline
from etl.aggregation import aggregate_all
from etl.schedule import pull_sportsipy_nhl, process_sportsipy_nhl

all_sentiment_modes = ['posts', 'comments']


def processing_pipeline(subreddit_name: str, sportsipy_team: str, start_date: str, end_date: str) -> None:
    """
    Pipeline to pull, process, and analyze Reddit + schedule data
    :param subreddit_name: str
    :param sportsipy_team: str
    :param start_date: str
    :param end_date: str
    :return: None
    """
    df_posts, df_comments = pull_reddit(subreddit_name, start_date, end_date)
    df_posts_relevant, df_comments_relevant = classify_irrelevant(df_posts, df_comments)

    dict_sentiment = calculate_sentiment_pipeline(subreddit_name, start_date, end_date,
                                                  dict_input={'posts': df_posts_relevant,
                                                              'comments': df_comments_relevant,
                                                              },
                                                  )
    df_schedule = pull_sportsipy_nhl(sportsipy_team)
    df_schedule = process_sportsipy_nhl(sportsipy_team, df_schedule)
    dict_agg = aggregate_all(df_schedule, dict_sentiment)

    aggregated_filename = f'{base_dir}data/derived/aggregation_{sportsipy_team}.pkl'
    utils.logger.info(f"Writing aggregated dictionary to {aggregated_filename}")
    with open(aggregated_filename, "wb") as file:
        pickle.dump(dict_agg, file)


if __name__ == "__main__":
    # post-COVID season 2023-24 is [2023-07-01, 2024-06-30]
    processing_pipeline(subreddit_name="SanJoseSharks",
                        sportsipy_team="SJS",
                        start_date="2023-07-01",
                        end_date="2024-06-30",
                        )
