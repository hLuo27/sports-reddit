# Sports Reddit Research

## Install dependencies

```commandline
pip install uv
uv pip install -r requirements.txt
```

First time running the code in a new repo:

``commandline
python
import nltk
nltk.download('vader_lexicon')
``

## Run pipeline

Change parameters under main section of `etl/pipeline.py`

```commandline
cd etl
python pipeline.py
```
