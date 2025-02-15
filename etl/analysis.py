import os
import sys
import polars as pl
import pickle

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils


def process_agg_schedule(sportsipy_team: str) -> pl.DataFrame:
    """
    Process aggregated cached data for each team
    :param sportsipy_team: str
    :return: pl.DataFrame
    """
    raw_filepath = f'{base_dir}data/derived/aggregation_{sportsipy_team}.pkl'
    utils.logger.info(f"Retrieving aggregated data from {raw_filepath}")
    with open(raw_filepath, "rb") as file:
        dict_agg = pickle.load(file)

    df_agg = (dict_agg['boxscore_index']
        .drop_nulls(subset=['boxscore_index'])
        .with_columns(
        (pl.col('Goals') - pl.col('Opponent Goals')).alias('Goal Differential'),
        (pl.col('Streak').cut([-2, 1], labels=['Losing Streak', 'Neutral', 'Winning Streak'])
         ).alias('Streak Bucket'),  # (-np.infty, -2]
        (pl.col('Points % Last 5 Games').cut([0.3, 0.6], labels=['<0.4', '0.4-0.6', '>0.6'])
         ).alias('Points % Last 5 Games Bucket'),  # (-np.infty, 0.3]
        (pl.col('Goals').cut([1, 3], labels=['0-1', '2-3', '>3'])
         ).alias('Goals Bucket'),  # (-np.infty, 1]
    )
        .with_columns(
        (pl.col('Goal Differential').cut([-2, 1],
                                         labels=['Loss by > 1 Goal', '+/- 1 Goal Result', 'Win by > 1 Goal'])
         ).alias('Goal Differential Bucket'),  # (-np.infty, -2]
    )
    )

    df_opponent_types = (df_agg.group_by('Opponent').len()
        .with_columns(
        pl.col('len').replace_strict({4: 'In-Division',
                                      3: 'In-Conference',
                                      2: 'Out of Conference',
                                      }, default=None).alias('Opponent Type')
    )[['Opponent', 'Opponent Type']])
    df_agg = df_agg.join(df_opponent_types, on='Opponent', how='left')

    # Derive % capacity for next home game
    df_agg = df_agg.with_columns(
        pl.col('Location').shift(-1).alias('Next Game Location'),
    ).with_columns(
        pl.when(
            pl.col("Next Game Location") == 'Home'
        )
            .then(pl.col('% Capacity').shift(-1))
            .otherwise(pl.lit(None))
            .alias("% Capacity Next Home Game")
    )

    return df_agg
