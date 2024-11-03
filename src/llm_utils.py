import os
import sys
from tqdm import tqdm
from typing import List
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import re

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.config as cfg
import src.utils as utils


def batch_query_llm(prompts_batch: List[str], system_prompt: str,
                    model: [transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM,
                            transformers.models.llama.modeling_llama.LlamaForCausalLM,
                            ],
                    tokenizer: [transformers.models.qwen2.tokenization_qwen2_fast.Qwen2TokenizerFast,
                                transformers.tokenization_utils_fast.PreTrainedTokenizerFast,
                                ],
                    ) -> List[float]:
    """
    Query LLM using specified model, tokenizer, and prompts
    :param prompts_batch: List[str]
    :param system_prompt: str
    :param model: transformers model
    :param tokenizer: transformers tokenizer
    :return: List[float]
    """
    message_batch = [
        [{"role": "system",
          "content": system_prompt},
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


def query_llm_all(model_type: str, system_prompt: str, all_prompts: List[str], batch_size: int) -> List[str]:
    """
    Query LLM for all prompts using specified LLM model_type
    :param model_type: str
    :param system_prompt: str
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
        device_map=cfg.device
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
            response_batch = batch_query_llm(prompts_batch, system_prompt, model, tokenizer)
        except RuntimeError as e:
            utils.logger.warning(f"Got Error {e} in batch {batch_num} - now processing one at a time for this batch...")
            response_batch = []
            for p in prompts_batch:
                response_batch += batch_query_llm([p], system_prompt, model, tokenizer)

        all_responses += response_batch  # already of type list

        # clear cached responses each batch
        gc.collect()
        torch.cuda.empty_cache()

    return all_responses
