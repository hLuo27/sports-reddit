import os
import sys
import pandas as pd
from tqdm import tqdm
import sportsipy.nhl.schedule as nhl_schedule
import time
from typing import Dict, List
import polars as pl
import pytz
from datetime import datetime

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils

eastern_tz = pytz.timezone("America/Toronto")


def get_nhl_game_details(g: nhl_schedule.Game) -> Dict:
    """
    Get details for a single NHL game
    :param g: nhl_schedule.Game
    :return: dict
    """
    g_boxscore = g.boxscore
    dict_g = {'boxscore_index': g.boxscore_index,
              'Date': g.date,
              'Time': g_boxscore.time,
              'Duration': g_boxscore.duration,
              'Opponent': g.opponent_abbr,
              'Location': g.location,
              'Arena': g_boxscore.arena,
              'Attendance': g.boxscore.attendance,
              'Result': g.result,
              'Corsi %': g.corsi_for_percentage,
              'Fenwick %': g.fenwick_for_percentage,
              'PDO': g.pdo,
              'Goals': g.goals_scored,
              'Opponent Goals': g.goals_allowed,
              'Shots': g.shots_on_goal,
              'Opponent Shots': g.opp_shots_on_goal,
              'PIM': g.penalties_in_minutes,
              'Opponent PIM': g.opp_penalties_in_minutes,
              }
    return dict_g


def local_to_utc(date_local: str, time_local: str, timezone: str) -> [datetime, None]:
    """
    Convert local time in timezone to UTC
    :param date_local: str
    :param time_local: str
    :param timezone: str
    :return: datetime
    """
    datetime_local = datetime.strptime(f"{date_local} {time_local.lower()}", "%Y-%m-%d %I:%M %p")
    datetime_local = pytz.timezone(timezone).localize(datetime_local)

    return datetime_local.astimezone(pytz.utc)


def calculate_streak(all_scores: List[int]) -> List[int]:
    """
    Calculate win/loss streak based on game-by-game points earned in all_scores
    :param all_scores: list
    :return: list
    """
    utils.logger.info(f"Deriving Win/Loss streak for {len(all_scores)} games")
    streak = 0
    all_streaks = []
    for score in all_scores:
        if score == 2:  # Increment streak for a win
            streak = streak + 1 if streak >= 0 else 1
        else:  # Decrement streak for a loss
            streak = streak - 1 if streak <= 0 else -1
        all_streaks += [streak]
    return all_streaks


def pull_sportsipy_nhl(team_abbr: str) -> pl.DataFrame:
    """
    Pull hockey-reference schedule data for a specific team
    :param team_abbr: str
    :return: pl.DataFrame
    """
    cache_filepath_raw = f"{base_dir}data/sportsipy/nhl_{team_abbr}_2024.csv"
    if not os.path.exists(cache_filepath_raw):
        utils.logger.info(f"Cached sportsipy data not found at {cache_filepath_raw} - now re-pulling")
        all_games = utils.safe_execute(nhl_schedule.Schedule,
                                       log_id=f'SCHEDULE {team_abbr}',
                                       max_retries=5,
                                       sleep_time=60 * 30,  # retry after 30mins since we got a 429 retry after 60mins
                                       abbreviation=team_abbr,
                                       year=2024,
                                       )

        df_games = []
        for g in tqdm(all_games):
            dict_g = utils.safe_execute(get_nhl_game_details,
                                        log_id=f'GAME LOG {team_abbr} | GAME {list(all_games).index(g) + 1}',
                                        max_retries=5,
                                        sleep_time=60 * 30,  # retry after 30mins since we got a 429 retry after 60mins
                                        g=g,
                                        )
            time.sleep(10)
            df_games += [dict_g]

        df_games = pd.DataFrame(df_games)
        df_games.to_csv(cache_filepath_raw, index=False)

    utils.logger.info(f"Reading raw sportsipy data from {cache_filepath_raw}")
    df_games = pl.scan_csv(cache_filepath_raw).collect()
    return df_games


def process_sportsipy_nhl(team_abbr: str, df_games: pl.DataFrame) -> pl.DataFrame:
    """
    Process schedule
    :param team_abbr:
    :param df_games:
    :return:
    """
    cache_filepath = f"{base_dir}data/derived/nhl_{team_abbr}_2024.csv"
    if not os.path.exists(cache_filepath):
        utils.logger.info(f"Cached derived sportsipy data not found at {cache_filepath} - now re-processing")

        # Based on manual derivation in Schedule.ipynb
        df_teams = pd.read_excel(f'{base_dir}data/derived/nhl_teams.xlsx', sheet_name='Values')

        # keys are sportsipy name, values are wikipedia name
        sportsipy_arena_mapping = {'Madison Square Garden (IV)': 'Madison Square Garden',
                                   'PNC Arena': 'Lenovo Center',
                                   'Amerant Bank Arena': 'FLA Live Arena',
                                   'SAP Center at San Jose': 'SAP Center',
                                   }

        utils.logger.info("Deriving game metrics...")
        df_games_processed = (df_games
            .with_columns(
            (pl.col('Shots') - pl.col('Opponent Shots')).alias('Shot Differential'),
            (pl.col('PIM') + pl.col('Opponent PIM')).alias('Total PIM'),
            (pl.col('Arena').replace(sportsipy_arena_mapping).alias('Arena'))  # pre-requisite to merge
        )
            .with_columns(
            (pl.col('PIM') / pl.col('Total PIM')).alias('PIM %')
        )
        )

        utils.logger.info("Merging with arena capacities...")
        df_games_processed = df_games_processed.join(
            pl.from_pandas(df_teams).drop(['name', 'abbreviation']).rename({'arena': 'Arena', 'Location': 'City'}),
            on='Arena',
            how='left',
        )
        arenas_missing_capacities = (df_games_processed.filter(pl.col("Capacity").is_null())
                                     .select("Arena")
                                     .unique()
                                     .to_series()
                                     .to_list()
                                     )
        if len(arenas_missing_capacities) > 0:
            utils.logger.warning(f"Missing capacities for arenas: {arenas_missing_capacities}")
        else:
            utils.logger.info("All arenas successfully mapped")

        utils.logger.info("Deriving metrics based on capacities + time zones")
        df_games_processed = (df_games_processed.with_columns(
            (pl.col('Attendance') / pl.col('Capacity')).clip(upper_bound=1).alias('% Capacity'),
            (pl.col('Time Zone').replace({'ET': 'America/Toronto',
                                          'CT': 'America/Winnipeg',
                                          'MT': 'America/Edmonton',
                                          'PT': 'America/Vancouver',
                                          'Sweden': 'Europe/Stockholm',
                                          })).alias('Time Zone Python'),
            pl.col('Result').replace({'Win': 2,
                                      'Loss': 0,
                                      'OTL': 1,
                                      }).str.to_integer().alias('Points'),
        )
            .with_columns(
            pl.struct(["Date", "Time", "Time Zone Python"])
                .map_elements(lambda t: local_to_utc(t["Date"], t["Time"], t["Time Zone Python"]),
                              return_dtype=pl.Datetime,
                              skip_nulls=True,
                              )
                .dt.convert_time_zone('America/Toronto')
                .alias("Datetime (ET)"),
            (pl.col('Points').rolling_sum(window_size=5) / pl.lit(5 * 2)
             ).alias("Points % Last 5 Games"),  # % points earned in last 5 games
            (pl.when(pl.arange(0, df_games_processed.height) < 4).then(None)  # Set to None for first 5 games
             .otherwise(pl.col("Points").cum_sum() / (pl.col("Points").cum_count() * 2))
             ).alias("Points % Season to Date"),  # % points earned during the season so far
        )
        )

        all_streaks = calculate_streak(df_games_processed["Points"].to_list())
        df_games_processed = df_games_processed.with_columns(
            pl.Series(all_streaks).alias('Streak')
        )

        df_games_processed.write_csv(cache_filepath)

    utils.logger.info(f"Reading processed sportsipy data from {cache_filepath}")
    df_games_processed = pl.scan_csv(cache_filepath).collect()
    return df_games_processed


if __name__ == "__main__":
    nhl_team = "TOR"
    df_raw = pull_sportsipy_nhl(nhl_team)
    df_processed = process_sportsipy_nhl(nhl_team, df_raw)
