import json
import os
from shutil import copy
from src.utils import get_repo_path

repo_path = get_repo_path()

data_path = repo_path + "/data/inference_data/individual_human_video/"

with open(repo_path + 'data_input/subject_and_seed_no_feedback.json', 'r') as f:
    mapping = json.load(f)

condition = 'human_no_feedback'

for game, game_mapping in mapping.items():
    game_path = repo_path + f'data_input/human_trajs/{condition}/{game}/'
    os.makedirs(game_path, exist_ok=True)
    for subject, seed in game_mapping['subject2seed'].items():
        copy(data_path + game + f'/{subject}traj.pkl', game_path + f"{seed}.pkl")

stop = 1