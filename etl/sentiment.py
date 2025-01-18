import os
import sys
import pandas as pd
from tqdm import tqdm
from typing import Dict
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
from textblob import TextBlob
import torch
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from typing import List
from transformers import logging
import gc
from sklearn.preprocessing import MinMaxScaler
import polars as pl

# Pre-requisites for sentiment analysis/sentence tokenizer
# import nltk
# nltk.download('vader_lexicon')
# nltk.download('punkt_tab')

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.config as cfg
import src.utils as utils
import src.llm_utils as llm_utils

all_sentiment_modes = ['posts', 'comments']
nltk_sent_analyer = SentimentIntensityAnalyzer()
all_bert_models = ["roberta", "bert"]

logging.set_verbosity_error()  # hide warning on RoBERTa model
assert torch.cuda.is_available(), "Not on GPU"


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


def get_cuda_usage() -> None:
    """
    Helper function to display current CUDA memory usage
    :return: None
    """
    usage_pct = torch.cuda.memory_allocated(0) / torch.cuda.memory_reserved(0)
    utils.logger.warning(f"CUDA memory usage is {np.round(100 * usage_pct, 1)}% of allocated")


def query_bert(model_type: str, all_texts: List[str]) -> List[float]:
    """
    Query BERT for sentiment scores. Split paragraph by sentences, get sentiment for each sentence, and then average
    :param model_type: str
    :param all_texts: List[str]
    :return: List[float]
    """
    if model_type == "roberta":
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        weights = torch.tensor([-1., 0, 1.]).to(cfg.device)  # returns negative, neutral, positive labels
    elif model_type == "bert":
        model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
        weights = torch.tensor([-1, -0.5, 0, 0.5, 1]).to(cfg.device)  # returns [1, 5] labels
    else:
        raise ValueError(f"Expected model name in {all_bert_models} - got '{model_type}' instead")

    model = AutoModelForSequenceClassification.from_pretrained(model_name, device_map=cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    sentiment_scores = []
    for p in tqdm(all_texts):
        if len(p.strip()) == 0:
            sentiment_scores += [np.nan]
            continue

        sentences = sent_tokenize(p)
        sentiment_scores_p = []
        try:
            encoded_input = tokenizer(sentences, return_tensors='pt', max_length=512,
                                      padding=True, truncation=True).to(cfg.device)
            with torch.no_grad():
                output = model(**encoded_input)
            softmax = torch.nn.Softmax(dim=1)
            sentiment_scores_p = torch.tensordot(softmax(output[0]).detach(), weights, dims=1).cpu().numpy()
        except torch.OutOfMemoryError:
            get_cuda_usage()
            utils.logger.warning(f"Got Torch out of memory error. Now moving model off GPU and clearing cache.")
            model.to('cpu')
            del model, tokenizer, encoded_input
            gc.collect()
            torch.cuda.empty_cache()

            get_cuda_usage()
            utils.logger.info("Cleared cache and now re-creating model...")

            model = AutoModelForSequenceClassification.from_pretrained(model_name, device_map=cfg.device)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            get_cuda_usage()
            utils.logger.ifno(f"Re-created model and now calling it one sentence at a time...")

            sentiment_scores_p = []  # list of all sentiment for each sentence
            for s in sentences:
                encoded_input = tokenizer(s, return_tensors='pt', max_length=512).to(cfg.device)
                with torch.no_grad():
                    output = model(**encoded_input)
                softmax = torch.nn.Softmax(dim=0)
                score_s = torch.dot(weights, softmax(output[0][0]).detach()).cpu().numpy()
                sentiment_scores_p += [float(score_s)]
        finally:
            # always executed regardless of try/except being triggered
            if len(sentiment_scores_p) > 0:
                sentiment_scores += [np.mean(sentiment_scores_p)]
            else:
                sentiment_scores += [np.nan]

    return sentiment_scores


def calculate_sentiment_all(subreddit_name: str, sentiment_mode: str, start_date: str, end_date: str) -> None:
    """
    Calculate all sentiment scores for either posts or comments in subreddit_name
    :param subreddit_name: str
    :param sentiment_mode: str
    :param start_date: str
    :param end_date: str
    :return: None
    """
    input_filepath = f'{base_dir}data/reddit/{subreddit_name}_{sentiment_mode}_{start_date}_{end_date}.feather'
    utils.logger.info(f"Reading {sentiment_mode} in subreddit {subreddit_name} from {input_filepath}")
    df_sentiment = pd.read_feather(input_filepath)

    if sentiment_mode == 'posts':
        sentiment_cols = ['title', 'text']
        all_model_types = ['qwen', 'llama']
    elif sentiment_mode == 'comments':
        sentiment_cols = ['text']
        all_model_types = ['llama']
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

        utils.logger.info(f"Deriving LLM scores for column '{col}'")
        # For posts, 75th percentile of title length is 90, 75th percentile of text length is 707
        if col == 'text':
            batch_size = 10
            max_length = 1000
        else:
            batch_size = 100
            max_length = 100
        df_sentiment.loc[col_notnull, f'llm_{col}_prompt'] = (
                "Fan Comment: ```"
                + df_sentiment.loc[col_notnull, col].str.strip().str[:max_length]
                + "``` Rate this fan's sentiment on a scale of 0 (very negative) to 10 (very positive). 5 is neutral. Return only the score without explanation."
        )
        for model_type in all_model_types:
            df_sentiment.loc[col_notnull, f'llm_{model_type}_{col}_sentiment'] \
                = llm_utils.query_llm_all(model_type,
                                          system_prompt="You are a knowledgable reporter of the Toronto Maple Leafs. Your job is to evaluate fan sentiment.",
                                          all_prompts=df_sentiment.loc[col_notnull, f'llm_{col}_prompt'],
                                          batch_size=batch_size)

        utils.logger.info(f"Deriving BERT scores for column '{col}'")
        for bert_model in all_bert_models:
            df_sentiment.loc[col_notnull, f'{bert_model}_{col}_sentiment'] \
                = query_bert(bert_model, df_sentiment.loc[col_notnull, col])

    scaler = MinMaxScaler(feature_range=(-1, 1))
    cols_to_rescale = [col for col in df_sentiment.columns if 'llm' in col and 'sentiment' in col]
    utils.logger.info(f"Rescaling columns to range [-1, 1]: {cols_to_rescale}")
    df_sentiment[cols_to_rescale] = pd.DataFrame(scaler.fit_transform(df_sentiment[cols_to_rescale]),
                                                 columns=cols_to_rescale)

    utils.logger.info("Saving all sentiment scores to Excel...")
    df_sentiment.to_feather(
        f'{base_dir}data/derived/{subreddit_name}_{sentiment_mode}_sentiment_{start_date}_{end_date} v05.feather')


def calculate_sentiment_pipeline(subreddit_name: str, start_date: str, end_date: str,
                                 dict_input: Dict[str, pd.DataFrame],
                                 ) -> Dict[str, pl.DataFrame]:
    """
    Calculate RoBERTa sentiment scores as part of final processing pipeline
    :param subreddit_name: str
    :param start_date: str
    :param end_date: str
    :param dict_input: dict
    :return: dict
    """
    dict_sentiment = {}
    for sentiment_mode in ['posts', 'comments']:
        cache_filepath = f'{base_dir}data/derived/{subreddit_name}_{sentiment_mode}_sentiment_{start_date}_{end_date}' \
                         f'.feather'
        if not os.path.exists(cache_filepath):
            if sentiment_mode == 'posts':
                sentiment_cols = ['title', 'text']
            elif sentiment_mode == 'comments':
                sentiment_cols = ['text']
            else:
                raise ValueError(f"Expected sentiment mode in {all_sentiment_modes} - got {sentiment_mode} instead")

            df_sentiment = dict_input[sentiment_mode]
            for col in sentiment_cols:
                col_notnull = df_sentiment[col].notnull()
                utils.logger.info(f"Deriving RoBERTa scores for column '{col}'")
                df_sentiment.loc[col_notnull, f'roberta_{col}_sentiment'] \
                    = query_bert('roberta', df_sentiment.loc[col_notnull, col])

            utils.logger.info(f"Saving sentiment scores to cached Excel at {cache_filepath}")
            df_sentiment.to_feather(cache_filepath)

        utils.logger.info(f"Reading sentiment scores from cached Excel at {cache_filepath}")
        dict_sentiment[sentiment_mode] = pl.read_ipc(cache_filepath)  # polars format for easier downstream aggregation

    return dict_sentiment


if __name__ == "__main__":
    for m in ['posts', 'comments']:
        calculate_sentiment_all("leafs", sentiment_mode=m, start_date="2023-07-01", end_date="2024-06-30")
