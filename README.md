# A Novel Framework for Engagement and Sentiment in NHL Communities Using Large-Scale Reddit Data

Code and data repository for:

> **Hubert Luo and Amanda Glazer**  
> *A Novel Framework for Engagement and Sentiment in NHL Communities Using Large-Scale Reddit Data*  
> *Journal of the Royal Statistical Society Series A: Statistics in Society*  
> DOI: [10.1093/jrsssa/qnag140](https://doi.org/10.1093/jrsssa/qnag140)

## Overview

This repository contains the data collection, cleaning, sentiment scoring (RoBERTa), and analysis pipeline used to measure post-game fan engagement, sentiment, and reactivity across all 32 NHL team subreddits during the 2023–24 season.

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{luo2026nhlreddit,
  author  = {Luo, Hubert and Glazer, Amanda},
  title   = {A Novel Framework for Engagement and Sentiment in NHL Communities Using Large-Scale Reddit Data},
  journal = {Journal of the Royal Statistical Society Series A: Statistics in Society},
  year    = {2026},
  doi     = {10.1093/jrsssa/qnag140}
}
```

## Install dependencies

```bash
pip install uv
uv pip install -r requirements.txt
```

First time running the code in a new repo:

```python
import nltk
nltk.download(['vader_lexicon', 'punkt_tab'])
```

## Run pipeline

Change parameters under main section of `etl/pipeline.py`

Requires an active user:

```bash
cd etl
python pipeline.py
```

Otherwise:

```bash
cd etl
nohup python pipeline.py &
ps aux | grep pipeline.py # check if script submitted correctly
tail -n 50 nohup.out # see last 50 lines in logs
```