# Sports Reddit Research

## Install dependencies

```bash
pip install uv
uv pip install -r requirements.txt
```

First time running the code in a new repo:

```bash
python
import nltk
nltk.download(['vader_lexicon', 'punkt_tab'])
````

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