import os
import sys
import praw
import numpy as np
import pandas as pd
from tqdm import tqdm
import requests
import time
import pendulum
from datetime import datetime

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


def parse_post_submission(submission: praw.models.reddit.submission.Submission) -> dict:
    try:
        if submission.author is None:
            raise AttributeError("Author deleted their account")
        post_author = submission.author.name  # if they were banned, they won't have a value for 'name'
    except AttributeError:
        post_author = np.nan

    # Warning: is_self, is_original_content, and link_flair_text are self-reported and inconsistent. For example, many
    # "link posts" actually contain text the user wrote. Example: https://v.redd.it/2f44thc3br9d1
    # Documentation: https://praw.readthedocs.io/en/stable/code_overview/models/submission.html#praw.models.Submission
    return {'title': submission.title,
            'post_id': submission.id,
            'author': post_author,
            'created_utc': submission.created_utc,  # in Unix Time
            'score': submission.score,  # number of upvotes
            'upvote_ratio': submission.upvote_ratio,  # % of upvotes from all votes on the post
            'text': submission.selftext,
            'permalink': submission.permalink,  # permanent location on reddit
            'url': submission.url,  # may be a link to a non-reddit URL
            }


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

    post_counter = 1  # for display purposes in log if we encounter an error
    df_posts = []
    for p in tqdm(subreddit.new(limit=num_posts), total=num_posts):
        p_parsed = utils.safe_execute(parse_post_submission, log_id=f'POST {post_counter}', max_retries=5,
                                      sleep_time=60, submission=p)
        if p_parsed is None:
            utils.logger.warning(f"Max retries exceeded so skipping post {post_counter}")
        else:
            df_posts += [p_parsed]

        time.sleep(1)  # avoid 429 too many requests
        post_counter += 1

    df_posts = pd.DataFrame(df_posts)
    if len(df_posts) == 0:
        raise ValueError(f"No posts found in {subreddit_name} subreddit")

    utils.logger.info(f"Successfully queried {subreddit_name} subreddit for {df_posts.shape[0]} posts. Now processing")

    # Add column for when post was created in ET
    df_posts['created_et'] = utils.convert_utc(df_posts['created_utc'])
    df_posts = utils.move_cols(df_posts, 'created_utc', ['created_et'])

    utils.logger.info(f"Successfully finished processing posts for {subreddit_name} subreddit.")

    return df_posts


def query_arctic_shift(subreddit_name: str, timestamp_utc: int) -> pd.DataFrame:
    """
    Wrapper around querying arctic shift as input into safe execution
    :param subreddit_name: str
    :param timestamp_utc: int
    :return: pd.DataFrame
    """
    # limit for # requests must be in [1, 100]. Search for all posts AFTER timestamp_utc
    query_url = f"https://arctic-shift.photon-reddit.com/api/posts/search?sort=asc&after={timestamp_utc}&subreddit={subreddit_name}&limit=100"

    r = requests.get(query_url, headers={'User-Agent': cfg.USER_AGENT})
    if r.status_code == 200 and 'data' in r.json().keys():
        return pd.DataFrame(r.json()['data'])
    elif r.status_code == 200:
        raise ValueError(f"Invalid JSON returned without 'data' key: {r.json()}")
    else:
        raise Exception(f"Got API error code {r.status_code}: {r.reason}")


def get_posts_historical(subreddit_name: str, timestamp_utc: int) -> pd.DataFrame:
    """
    Use Arctic Shift API to get historical posts from subreddit_name
    :param subreddit_name: str
    :param timestamp_utc: str
    :return: pd.DataFrame
    """
    df_posts = utils.safe_execute(query_arctic_shift, log_id=f'SUBREDDIT {subreddit_name} @ {timestamp_utc}',
                                  max_retries=5, sleep_time=60, subreddit_name=subreddit_name,
                                  timestamp_utc=timestamp_utc)

    if isinstance(df_posts, pd.DataFrame):
        post_cols_arcticshift = ['title', 'id', 'author', 'created_utc', 'score', 'upvote_ratio',
                                 'selftext', 'permalink', 'url']

        # rename to align with results from Reddit API
        rename_dict = {'id': 'post_id',
                       'selftext': 'text',
                       }

        missing_cols = set(post_cols_arcticshift) - set(df_posts.columns)
        if len(missing_cols) > 0:
            utils.logger.warning(f"Missing columns present in Reddit's API: {missing_cols}")
            post_cols_arcticshift = [col for col in post_cols_arcticshift if col not in missing_cols]  # maintain order

        df_posts = df_posts[post_cols_arcticshift].rename(rename_dict, axis=1)

        # Add column for when post was created in ET
        df_posts['created_et'] = utils.convert_utc(df_posts['created_utc'])
        df_posts = utils.move_cols(df_posts, 'created_utc', ['created_et'])
        return df_posts
    else:
        utils.logger.error(f"Max retires exceeded so skipping all future posts in {subreddit_name} subreddit")


def get_comments(df_posts: pd.DataFrame) -> pd.DataFrame:
    """
    Get all comments for requested posts
    :param df_posts: pd.DataFrame
    :return: pd.DataFrame
    """
    utils.logger.info(f"Querying all comments for {df_posts.shape[0]} posts")

    df_comments = []
    for post_id in tqdm(df_posts['post_id'].unique()):
        p = reddit.submission(post_id)
        p.comment_sort = "top"  # https://www.reddit.com/dev/api#POST_api_set_suggested_sort

        # needed to ensure .list() is a list of just comments. This requires multiple API calls
        try:
            utils.safe_execute(lambda: p.comments.replace_more(limit=None), log_id=f'POST {post_id}', max_retries=5,
                               sleep_time=60)
        except utils.MaxRetriesExceededError as e:
            utils.logger.warning(f"Max retries exceeded with error {e} so skipping post")

        for c in p.comments.list():
            try:
                if c.author is None:
                    raise AttributeError("Author deleted their account")
                comment_author = c.author.name  # if they were banned, they won't have a value for 'name'
            except AttributeError:
                comment_author = np.nan

            # Documentation: https://praw.readthedocs.io/en/stable/code_overview/models/comment.html#praw.models.Comment
            df_comments += [{'post_id': post_id,
                             'comment_id': c.id,
                             'author': comment_author,
                             'created_utc': c.created_utc,  # in Unix Time
                             'text': c.body,
                             'is_op': c.is_submitter,
                             'score': c.score,
                             'permalink': c.permalink,
                             'parent_id': c.parent_id,
                             }]

        time.sleep(1)  # avoid 429 too many requests

    df_comments = pd.DataFrame(df_comments)
    if len(df_comments) == 0:
        raise ValueError("No comments found in any posts")

    df_comments['parent_id'] = df_comments['parent_id'].str.split("_").str.get(-1)

    df_comments['comment_level'] = np.nan
    df_comments.loc[df_comments['post_id'] == df_comments['parent_id'], 'comment_level'] = 1
    num_unassigned_comments = df_comments['comment_level'].isna().sum()
    utils.logger.info(f"{num_unassigned_comments}/{df_comments.shape[0]} unassigned comments after assigning "
                      f"comment_level=1")

    comment_level = 2
    while num_unassigned_comments > 0:
        # parent posts for this comment level
        parent_ids = df_comments.loc[df_comments['comment_level'] == comment_level - 1, 'comment_id']
        df_comments.loc[df_comments['parent_id'].isin(parent_ids), 'comment_level'] = comment_level
        num_unassigned_comments = df_comments['comment_level'].isna().sum()
        utils.logger.info(f"{num_unassigned_comments}/{df_comments.shape[0]} unassigned comments after assigning "
                          f"comment_level={comment_level}")
        comment_level += 1

    return df_comments


def pull_reddit(subreddit_name: str, start_date: str, end_date: str) -> [pd.DataFrame, pd.DataFrame]:
    """
    Pull all Reddit posts + comments for a subreddit in [start_date, end_date]
    :param subreddit_name: str
    :param start_date: str
    :param end_date: str
    :return: pd.DataFrame, pd.DataFrame
    """
    post_filepath = f"{base_dir}data/reddit/{subreddit_name}_posts_{start_date}_{end_date}.xlsx"
    comment_filepath = f"{base_dir}data/reddit/{subreddit_name}_comments_{start_date}_{end_date}.xlsx"

    if not os.path.exists(post_filepath) or not os.path.exists(comment_filepath):
        run_date = pendulum.today('America/Toronto').strftime('%Y-%m-%d')

        if (datetime.strptime(run_date, '%Y-%m-%d') - datetime.strptime(end_date, '%Y-%m-%d')).days > 90:
            utils.logger.info("End date has been over a quarter ago so we will only use historical archive")
            df_posts_latest = pd.DataFrame()
            end_date_historical = end_date
        else:
            # Most recent posts can be retrieved using Reddit's API
            df_posts_latest = get_posts(subreddit_name, num_posts=1000)
            end_date_historical = pd.to_datetime(df_posts_latest['created_et']).dt.strftime('%Y-%m-%d').max()
            utils.logger.info(f"Pulled {df_posts_latest.shape[0]} most recent posts from r/{subreddit_name} subreddit "
                              f"starting from {end_date_historical} to today.")

        # If we need to fill in missing historical posts
        if start_date < end_date_historical:
            utils.logger.info(f"Need to backfill historical Reddit posts using Arctic Shift in range [{start_date}, "
                              f"{end_date_historical}]")

            timestamp_start = utils.convert_to_utc_timestamp(start_date)
            timestamp_end = utils.convert_to_utc_timestamp(end_date_historical)

            df_posts_historical = []
            counter = 0
            with tqdm() as pbar:
                while timestamp_start < timestamp_end:
                    if counter % 100 == 0:
                        utils.logger.info(f"Iteration {counter}: Querying {subreddit_name} subreddit for posts after "
                                          f"{timestamp_start}")

                    df_posts_q = get_posts_historical(subreddit_name, timestamp_start)
                    timestamp_start = df_posts_q['created_utc'].max()
                    df_posts_historical += [df_posts_q]

                    pbar.update(1)
                    time.sleep(1)
                    counter += 1

            if len(df_posts_historical) > 0:
                df_posts_historical = pd.concat(df_posts_historical, axis=0)
            else:
                df_posts_historical = pd.DataFrame()

            df_posts_all = (pd.concat([df_posts_latest, df_posts_historical], axis=0)
                            .sort_values('created_et', ascending=False)
                            .drop_duplicates(subset=['post_id'])
                            )

            df_posts_all['created_et_date'] = pd.to_datetime(df_posts_all['created_et']).dt.strftime('%Y-%m-%d')
            df_posts_all = df_posts_all.loc[(start_date <= df_posts_all['created_et_date'])
                                            & (df_posts_all['created_et_date'] <= end_date)].copy()
        else:
            utils.logger.info("All posts already recently covered")
            df_posts_all = df_posts_latest.copy()

        if df_posts_all.empty:
            raise ValueError(f"No posts found in range [{start_date}, {end_date}] for r/{subreddit_name}")
        df_posts_all.to_excel(post_filepath, index=False)

        df_comments = get_comments(df_posts_all)
        if df_comments.empty:
            raise ValueError(f"No comments found in range [{start_date}, {end_date}] for r/{subreddit_name}")
        df_comments.to_excel(comment_filepath, index=False)

    utils.logger.info(f"Loading cached posts and comments from {post_filepath} and {comment_filepath}")
    return pd.read_excel(post_filepath), pd.read_excel(comment_filepath)


if __name__ == "__main__":
    # post-COVID season 2023-24 is [2023-07-01, 2024-06-30]
    pull_reddit(subreddit_name="leafs", start_date="2023-07-01", end_date="2024-06-30")
