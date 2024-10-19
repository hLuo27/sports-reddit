import os
import sys
import pandas as pd
from tqdm import tqdm
from typing import Dict, List
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
from textblob import TextBlob
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import re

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


def batch_query_llm(prompts_batch: List[str], model: [transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM,
                                                      transformers.models.llama.modeling_llama.LlamaForCausalLM,
                                                      ],
                    tokenizer: [transformers.models.qwen2.tokenization_qwen2_fast.Qwen2TokenizerFast,
                                transformers.tokenization_utils_fast.PreTrainedTokenizerFast,
                                ],
                    ) -> List[float]:
    """
    Query LLM using specified model, tokenizer, and prompts
    :param prompts_batch: List[str]
    :param model: transformers model
    :param tokenizer: transformers tokenizer
    :return: List[float]
    """
    message_batch = [
        [{"role": "system",
          "content": "You are a knowledgable reporter of the Toronto Maple Leafs. Your job is to evaluate fan sentiment."},
         {"role": "user", "content": prompt}] for prompt in prompts_batch
    ]

    text_batch = tokenizer.apply_chat_template(
        message_batch,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs_batch = tokenizer(text_batch, return_tensors="pt", padding=True).to(model.device)

    generated_ids_batch = model.generate(
        **model_inputs_batch,
        max_new_tokens=16,
        temperature=1e-10,
    )
    generated_ids_batch = generated_ids_batch[:, model_inputs_batch.input_ids.shape[1]:]
    response_batch = tokenizer.batch_decode(generated_ids_batch, skip_special_tokens=True)

    return [llm_process(t) for t in response_batch]


def llm_process(t: str) -> [float, int]:
    """
    Find first integer in range [0, 10] from t
    :param t: str
    :return: float
    """
    match = re.search(r'\b([0-9]|10)\b', t)
    if match:
        return int(match.group(0))
    else:
        return np.nan


def llm_sentiment(model_type: str, all_prompts: List[str], batch_size: int) -> List[str]:
    """
    Query LLM for all prompts using specified LLM model_type
    :param model_type: str
    :param all_prompts: List[str]
    :param batch_size: int
    :return: List[str]
    """
    assert torch.cuda.is_available(), "Not on GPU"

    if model_type == 'qwen':
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    elif model_type == 'llama':
        model_name = "meta-llama/Llama-3.2-1B-Instruct"
    else:
        raise ValueError(f"Unexpected LLM model type: '{model_type}'")

    utils.logger.info(f"Loading LLM model {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="cuda"
    )

    # https://huggingface.co/docs/transformers/llm_tutorial#wrong-padding-side
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    num_batches = len(all_prompts) // batch_size + 1
    utils.logger.info(f"Found {len(all_prompts)} prompts - now querying {model_name} in {num_batches} batches of size "
                      f"{batch_size}")

    all_responses = []
    for batch_num in tqdm(range(num_batches)):
        prompts_batch = all_prompts[(batch_num * batch_size):((batch_num + 1) * batch_size)]

        if len(prompts_batch) == 0:
            continue

        try:
            response_batch = batch_query_llm(prompts_batch, model, tokenizer)
            all_responses += response_batch  # already of type list
        except RuntimeError as e:
            utils.logger.warning(f"Got Error {e} in batch {batch_num} - now processing one at a time for this batch...")
            for p in prompts_batch:
                all_responses = batch_query_llm([p], model, tokenizer)

        # clear cached responses each batch
        gc.collect()
        torch.cuda.empty_cache()

    return all_responses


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
                = llm_sentiment(model_type, df_sentiment.loc[col_notnull, f'llm_{col}_prompt'], batch_size)

    utils.logger.info("Saving all sentiment scores to Excel...")
    df_sentiment.to_excel(
        f'{base_dir}data/derived/{subreddit_name}_{sentiment_mode}_sentiment_2023-07-01_2024-06-30 v02.xlsx',
        index=False)


if __name__ == "__main__":
    for m in ['comments']:
        calculate_sentiment("leafs", sentiment_mode=m)
