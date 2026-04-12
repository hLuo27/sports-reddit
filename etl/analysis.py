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
    if not os.path.exists(raw_filepath):
        utils.logger.warning(f"Aggregated data not found at {raw_filepath} - now returning empty data")
        return pl.DataFrame()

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


def analyze_team(sportsipy_team: str) -> pl.DataFrame:
    """
    Retrieve, process, and analyze metrics of a single team
    :param sportsipy_team: str
    :return: pl.DataFrame
    """
    df_agg = process_agg_schedule(sportsipy_team)
    if df_agg.is_empty():
        return pl.DataFrame()

    df_agg = df_agg.with_columns(
        [
            (pl.col('Result').replace_strict({'Win': 2, 'OTL': 1, 'Loss': 0}, default=None)
             ).alias('Points Earned'),
            (pl.col('# Unique Involved Users') / pl.col('# Unique Involved Users').mean()
             ).alias('Relative Engagement'),
        ]
    )

    # Will concat all other metrics to this horizontally
    df_analysis = [pl.DataFrame({
        'Team': [sportsipy_team],
        'Season Points Actual': [df_agg['Points'].sum()],
        'Average Home % Capacity': [df_agg.filter(pl.col('Location') == 'Home').select('% Capacity').mean().item()],
    })]
    y_cols = ['Relative Engagement',
              'Agreement Weighted Average Post Sentiment',
              'Agreement Weighted Average Comment Text Sentiment',
              ]

    # Get average metrics across the whole season. Average Relative Engagement is just 1
    df_analysis += [df_agg.mean()[['# Unique Involved Users']
                                  + [col for col in y_cols if col != 'Relative Engagement']]]

    # Get delta in average sentiment between a win and a loss
    q = (df_agg
         .lazy()
         .filter(pl.all_horizontal(pl.col('Result').is_not_null()))
         .group_by('Result')
         .agg([pl.col('boxscore_index').count().alias('Sample Size')]
              + [pl.col(col).mean() for col in y_cols])
         .sort('Sample Size', descending=True)
         )
    df_q = q.collect()

    # Delta between regulation wins vs losses
    df_regulation = df_q.filter(pl.col('Result') == 'Win')[y_cols] - df_q.filter(pl.col('Result') == 'Loss')[y_cols]
    df_regulation = df_regulation.rename({col: f'Win/Loss Delta - {col}' for col in y_cols})

    # Delta between regulation wins vs OTL
    df_extra_time = df_q.filter(pl.col('Result') == 'Win')[y_cols] - df_q.filter(pl.col('Result') == 'OTL')[y_cols]
    df_extra_time = df_extra_time.rename({col: f'Win/OTL Delta - {col}' for col in y_cols})

    df_analysis += [df_regulation, df_extra_time]

    for schedule_col in ['Streak', 'Points % Last 5 Games', 'Points % Season to Date', 'Goal Differential', 'PIM %',
                         '% Capacity Next Home Game', 'Points Earned',
                         ]:
        if df_agg[schedule_col].std() == 0:
            utils.logger.warning(f"All values of {schedule_col} for {sportsipy_team} are the same, now skipping")
            continue
        df_corr = (df_agg
                   .filter(pl.col(schedule_col).is_not_null())
                   .select([schedule_col] + y_cols)
                   .corr()
                   .head(1)  # correlation vs schedule_col
                   [y_cols]
                   .rename({col: f'Correlation - {schedule_col} | {col}' for col in y_cols})
                   )
        df_analysis += [df_corr]

    # Sample sizes when comparing W/L vs W/OTL
    df_counts = pl.DataFrame({
        'Total Wins': [(df_agg['Result'] == 'Win').sum()],
        'Total Losses': [(df_agg['Result'] == 'Loss').sum()],
        'Total OTLs': [(df_agg['Result'] == 'OTL').sum()],
    })
    df_analysis += [df_counts]

    df_analysis = pl.concat(df_analysis, how='horizontal')
    return df_analysis
