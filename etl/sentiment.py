import os
import sys
import pandas as pd
from tqdm import tqdm
from typing import Dict
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
from textblob import TextBlob

# Pre-requisites for sentiment analysis/sentence tokenizer
# import nltk
# nltk.download('vader_lexicon')
# nltk.download('punkt_tab')

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils

all_sentiment_modes = ['posts', 'comments']
nltk_sent_analyer = SentimentIntensityAnalyzer()


def nltk_sentiment(p: str, col: str) -> float:
    """
    Calculate sentiment for paragraph p using NLTK. If title, return the overall sentiment. Otherwise, return average
    sentiment across each sentence
    :param p: str
    :param col: str
    :return: float
    """
    # derive sentiment directly if it's the title
    if 'title' in col:
        return nltk_sent_analyer.polarity_scores(p)['compound']

    # otherwise tokenize paragraph into sentences and get the average
    sentences = sent_tokenize(p)  # tokenize paragraph into sentences
    if len(sentences) > 0:
        # compound combines positive, neutral, and negative scores
        return np.nanmean([nltk_sent_analyer.polarity_scores(s)['compound'] for s in sentences])

    # no sentences in paragraph
    return np.nan


def textblob_sentiment(p: str) -> Dict[str, float]:
    """
    Calculate sentiment polarity/subjectivity for paragraph p using TextBlob
    :param p: str
    :return: float
    """
    p = TextBlob(p)
    return {'polarity': p.sentiment.polarity, 'subjectivity': p.sentiment.subjectivity}


def calculate_sentiment(subreddit_name: str, sentiment_mode: str) -> None:
    """
    Calculate all sentiment scores for either posts or comments in subreddit_name
    :param subreddit_name: str
    :param sentiment_mode: str
    :return: None
    """
    cache_filepath = f'{base_dir}data/reddit/{subreddit_name}_{sentiment_mode}_2023-07-01_2024-06-30.xlsx'
    utils.logger.info(f"Reading {sentiment_mode} in subreddit {subreddit_name} from {cache_filepath}")
    df_sentiment = pd.read_excel(cache_filepath)

    if sentiment_mode == 'posts':
        sentiment_cols = ['title', 'text']
    elif sentiment_mode == 'comments':
        sentiment_cols = ['text']
    else:
        raise ValueError(f"Expected sentiment mode in {all_sentiment_modes} - got {sentiment_mode} instead")

    for col in tqdm(sentiment_cols):
        utils.logger.info(f"Deriving NLTK sentiment scores for column '{col}'")
        col_notnull = df_sentiment[col].notnull()
        df_sentiment.loc[col_notnull, f'nltk_{col}_sentiment'] = (df_sentiment.loc[col_notnull, col]
                                                                  .apply(lambda p: nltk_sentiment(p, col))
                                                                  )

        utils.logger.info(f"Deriving TextBlob sentiment scores for column '{col}'")
        df_sentiment.loc[col_notnull, f'textblob_{col}_sentiment'] = df_sentiment.loc[col_notnull, col].apply(
            lambda p: textblob_sentiment(p))
        df_sentiment = pd.concat([df_sentiment,
                                  pd.json_normalize(df_sentiment[f'textblob_{col}_sentiment'])
                                 .rename({'polarity': f'textblob_{col}_polarity',
                                          'subjectivity': f'textblob_{col}_subjectivity',
                                          }, axis=1),
                                  ], axis=1)

    utils.logger.info("Saving all sentiment scores to Excel...")
    df_sentiment.to_excel(
        f'{base_dir}data/derived/{subreddit_name}_{sentiment_mode}_sentiment_2023-07-01_2024-06-30 v02.xlsx',
        index=False)


if __name__ == "__main__":
    calculate_sentiment("leafs", sentiment_mode="posts")
