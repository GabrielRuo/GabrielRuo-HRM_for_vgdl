import numpy as np
import pickle
import json
import os
from src.game.rules import Rules
llama_descriptions = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/generated_llama/"

data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/from_openmind/"
study = 'ind_test'
study_path = data_path + study + '/'

games = [g for g in os.listdir(study_path) if 'extracted_res' not in g and '_bug' not in g and 'plot' not in g and '_old' not in g]

def get_theory_prompt(seed_path):
    with open(seed_path + 'params.json', 'r') as f:
        params = json.load(f)
    best_theory_path = seed_path + 'best_theory/'
    game_name = os.listdir(best_theory_path)[0]
    with open(best_theory_path + game_name + '/' + game_name.split('_')[0] + '.txt', 'r') as f:
        vgdl_script = f.read()
    rules = Rules(params, vgdl_script=vgdl_script)
    colors = dict()
    for key, v in params['true_game_info']['colors'].items():
        colors[key] = v.lower()
    theory_prompt = rules.str_llm(colors)
    return theory_prompt
def extract_descriptions():
    for game in games:
        print('\n\n', game)
        game_path = study_path + game + '/'
        for seed_folder in os.listdir(game_path):
            seed_path = game_path + seed_folder + '/'
            trial_id = int(seed_folder) % 100
            print('----')
            print(trial_id)
            theory_prompt = get_theory_prompt(seed_path)
            print(theory_prompt)
            description = extract_description(seed_path + 'theories_and_descriptions/')

            print(description)
            with open(llama_descriptions + game + f'_{trial_id}.txt', 'w') as f:
                f.write(description)
def extract_description(descriptions_path):
    files = os.listdir(descriptions_path)
    latest_file = (0, 0, 0)
    latest_f = None
    for f in files:
        life = int(f.split('_')[3])
        lvl = int(f.split('_')[5])
        envstep = int(f.split('_')[7].split('.')[0])
        if life > latest_file[0]:
            latest_file = (life, lvl, envstep)
            latest_f = f
        elif life == latest_file[0] and lvl > latest_file[1]:
            latest_file = (life, lvl, envstep)
            latest_f = f
        elif life == latest_file[0] and lvl == latest_file[1] and envstep > latest_file[2]:
            latest_file = (life, lvl, envstep)
            latest_f = f
    with open(descriptions_path + latest_f, 'r') as f:
        theory_and_descr = f.read()
    description = theory_and_descr.split('\n\n')[-1].strip()
    return description

if __name__ == '__main__':
    extract_descriptions()

