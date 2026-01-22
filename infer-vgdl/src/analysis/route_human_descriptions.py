import os
import json

def get_repo_path(one_above=True):
    if one_above:
        path = '/'.join(os.path.abspath(__file__).split('/')[:-3]) + '/'
    else:
        path = '/'.join(os.path.abspath(__file__).split('/')[:-2]) + '/'
    return path

repo_path = get_repo_path()
path = repo_path + "data/inference_data/human_no_msg.json"
description_name = 'human_individual'
description_path = repo_path + f'data_input/descriptions/{description_name}/'
os.makedirs(description_path, exist_ok=True)

with open(path, 'r') as f:
    data = json.load(f)

def find_seed(game, description):
    files = [f for f in os.listdir(description_path) if game in f]
    for file in files:
        with open(description_path + file, 'r') as f:
            description_file = f.read()
        if description == description_file:
            return int(file.split('_')[-1][:-4])
    return None

overwrite = False

if os.path.exists(repo_path + "data_input/subject_and_seed_no_feedback.json") and not overwrite:
    with open(repo_path + "data_input/subject_and_seed_no_feedback.json", 'r') as f:
        subject_and_seed = json.load(f)
else:
    subject_and_seed = dict()

descriptions = dict()
for game, game_data in data.items():
    if 'tutorial' not in game:
        game = game[5:-3]
        if game not in subject_and_seed.keys():
            subject_and_seed[game] = dict(subject2seed=dict(), seed2subject=dict())
        print('\n\n########\n#', game, '\n########\n')
        remaining_seeds = [str(seed) for seed in range(20)]
        for seed in subject_and_seed[game]['seed2subject']:
            remaining_seeds.remove(seed)

        for element in game_data:
            if element['subject'] not in subject_and_seed[game]['subject2seed'].keys():
                seed = remaining_seeds.pop()

                subject_and_seed[game]['subject2seed'][element['subject']] = seed
                subject_and_seed[game]['seed2subject'][seed] = element['subject']
                file_path = description_path + f"{game}_{seed}.txt"
                with open(file_path, 'w') as f:
                    f.write(element['description'])
                description = element['description'].replace('\n', '\n\t')
                print(f'### seed {seed}, subject {element["subject"]}:\nDescription: {description}')
                print('\n-----------------------------\n')
with open(repo_path + "data_input/subject_and_seed_no_feedback.json", 'w') as f:
    json.dump(subject_and_seed, f)
