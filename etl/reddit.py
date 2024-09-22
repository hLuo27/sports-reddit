import os
import sys
import praw
import numpy as np
import pandas as pd
from tqdm import tqdm
import pytz
import time

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.config as cfg
import src.utils as utils

reddit = praw.Reddit(
    client_id=cfg.REDDIT_CLIENT_ID,
    client_secret=cfg.REDDIT_KEY,
    user_agent=cfg.USER_AGENT,
)

utils.logger.info(f"Successfully connected to Reddit in read-only mode={reddit.read_only}")


def get_posts(subreddit_name: str, num_posts: int) -> pd.DataFrame:
    """
    Get posts in a specific subreddit
    :param subreddit_name: str
    :param num_posts: int
    :return: pd.DataFrame
    """
    if num_posts > 900:
        utils.logger.warning(f"Reddit limits the number of queries to <1k")

    subreddit = reddit.subreddit(subreddit_name)
    utils.logger.info(f"Querying latest posts in subreddit at {subreddit.url}")

    df_posts = []
    for submission in tqdm(subreddit.new(limit=num_posts), total=num_posts):
        try:
            if submission.author is None:
                raise AttributeError("Author deleted their account")
            post_author = submission.author.id  # if they were banned, they won't have a value for 'id'
        except AttributeError:
            post_author = np.nan

        # Documentation: https://praw.readthedocs.io/en/stable/code_overview/models/submission.html#praw.models.Submission
        df_posts += [{'title': submission.title,
                      'post_id': submission.id,
                      'url': submission.url,
                      'author': post_author,
                      'created_utc': submission.created_utc,  # in Unix Time
                      'selfpost': submission.is_self,  # self-post is text the user wrote - other option is a link post
                      'original_content': submission.is_original_content,
                      # has submission been set as original content?
                      'score': submission.score,  # number of upvotes
                      'upvote_raio': submission.upvote_ratio,  # % of upvotes from all votes on the post
                      'flair': submission.link_flair_text,  # topic classification
                      'text': submission.selftext,
                      }]

        time.sleep(1)  # avoid 429 too many requests

    df_posts = pd.DataFrame(df_posts)
    if len(df_posts) == 0:
        raise ValueError(f"No posts found in {subreddit_name} subreddit")

    utils.logger.info(f"Successfully queried {subreddit_name} subreddit for {df_posts.shape[0]} posts. Now processing")

    # Add column for when post was created in ET
    df_posts['created_et'] = (pd.to_datetime(df_posts['created_utc'], unit='s')
                              .dt.tz_localize(pytz.utc)
                              .dt.tz_convert(pytz.timezone('US/Eastern'))
                              .dt.tz_localize(None)  # remove time zone so we can export to Excel
                              )
    df_posts = utils.move_cols(df_posts, 'created_utc', ['created_et'])

    utils.logger.info(f"Successfully finished processing posts for {subreddit_name} subreddit.")

    return df_posts
