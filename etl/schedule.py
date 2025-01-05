import os
import sys
import pandas as pd
from tqdm import tqdm
import sportsipy.nhl.schedule as nhl_schedule
import time
from typing import Dict
import polars as pl

base_dir = (os.path.join(os.path.dirname(__file__), '../').replace("\\", "/").replace("src/../", "")
            .replace("etl/../", "")
            )
sys.path.insert(1, base_dir)

import src.utils as utils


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
              'Shots': g.shots_on_goal,
              'Opponent Shots': g.opp_shots_on_goal,
              'PIM': g.penalties_in_minutes,
              'Opponent PIM': g.opp_penalties_in_minutes,
              }
    return dict_g


def pull_sportsipy_nhl(team_abbr: str) -> pl.DataFrame:
    """
    Pull and process hockey-reference schedule data for a specific team
    :param team_abbr: str
    :return: pl.DataFrame
    """
    # Based on manual derivation in Schedule.ipynb
    df_teams = pd.read_excel(f'{base_dir}data/derived/nhl_teams.xlsx', sheet_name='Values')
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

    df_games_processed = (pl.from_pandas(df_games)
        .with_columns(
        (pl.col('Shots') - pl.col('Opponent Shots')).alias('Shot Differential'),
        (pl.col('PIM') + pl.col('Opponent PIM')).alias('Total PIM'),
        (pl.when(pl.col('Location') == 'Home').then(team_abbr).otherwise(pl.col('Opponent'))).alias('Home Team'),
        # TODO: Double check
    )
    )

    return df_games_processed
