import os
import pickle
import json
import matplotlib.pyplot as plt
import numpy as np

# data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/from_plafrim/"
data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/"
plot_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/results/plots/"

study = 'machine_chain'
chain_study = 'reset' in study or 'chain' in study
study_path = data_path + study + '/'
plot_path = plot_path + study + '/'
os.makedirs(plot_path, exist_ok=True)

# games = [g for g in os.listdir(study_path) if 'extracted_res' not in g and '_bug' not in g and 'plot' not in g and '_old' not in g]
games = [g for g in os.listdir(study_path) if any([w in g for w in ['portal', 'pushBo', 'bees', 'plaque', 'relational']])]
with_median = True

# if os.path.exists(study_path + 'extracted_res.pkl'):
#     with open(study_path + 'extracted_res.pkl', 'rb') as f:
#         results = pickle.load(f)
# else:
results = dict()

figsize = (10, 7)
linewidth = 4
colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098], [0.466, 0.674, 0.188], [0.929, 0.694, 0.125],
          [0.494, 0.1844, 0.556], [0.3010, 0.745, 0.933], [0.635, 0.078, 0.184], 'deeppink', 'dimgray', 'teal']
plt.rcParams['axes.linewidth'] = 2  # Change the linewidth value as desired
plt.rcParams.update({'font.size': 16})  # Change the font size value as desired

def get_gen(filename):
    return int(filename.split('generation_')[1].split('_life')[0])

def get_life(filename):
    return int(filename.split('_life_')[1].split('_lvl')[0])

def extract_seed(seed_path):
    # with open(seed_path + 'dumps/thinking_output.pkl', 'rb') as f:
    #     thinking = pickle.load(f)
    # with open(seed_path + 'dumps/planning_output.pkl', 'rb') as f:
    #     planning = pickle.load(f)
    with open(seed_path + 'params.json', 'r') as f:
        params = json.load(f)
    n_lives_per_gen = params['exp_params']['n_lives_per_gen']
    file_names = os.listdir(seed_path + 'dumps/interaction_data/')
    n_gens = len(file_names)
    data = dict()
    gen_lives = dict()
    for file_name in file_names:
        gen = get_gen(file_name)
        life = get_life(file_name)
        total_life = gen * n_lives_per_gen + life

        if chain_study:
            if gen not in gen_lives.keys():
                gen_lives[gen] = life
            if life >= gen_lives[gen]:
                with open(seed_path + f'dumps/interaction_data/{file_name}', 'rb') as f:
                    data[gen] = pickle.load(f)
        else:
            with open(seed_path + f'dumps/interaction_data/{file_name}', 'rb') as f:
                data[total_life] = pickle.load(f)


    thinking_metrics = dict()

    keys_to_track = ['episodes', 'env_steps', 'actions', 'life', 'gen', 'n_levels_solved']
    episode_metrics = dict(zip(keys_to_track, [[] for _ in range(len(keys_to_track))]))
    episode_metrics['reward'] = []
    for i in sorted(list(data.keys())):
        episode = data[i]
        for k in keys_to_track:
            episode_metrics[k].append(episode[k])
        # episode_metrics['reward'] = [sum(ep['reward']) for ep in episode['traj_episode']]
    return episode_metrics, thinking_metrics

def extract_results(study_path=study_path):
    res = dict()
    for game in games:
        # game = 'portals'
        print(f'> extracting results for game {game}')
        game_str = game
        game_path = study_path + game + '/'
        seeds = os.listdir(game_path)
        res[game_str] = dict()
        for seed in seeds:
            # seed = '14'
            print(f'  > extracting seed {seed}')
            seed_path = game_path + seed + '/'
            if seed not in res[game_str].keys():
                try:
                    episode_metrics, thinking_metrics = extract_seed(seed_path)
                    levels = episode_metrics['n_levels_solved']
                    traj_str = f"LEVELS: {levels}\n\n"
                    for i_gen in range(len(levels)):
                        try:
                            with open(seed_path + f'theories_and_descriptions/theory_gen_{i_gen}.txt', 'r') as f:
                                theory_str = f.read()
                            with open(seed_path + f'theories_and_descriptions/description_gen_{i_gen}.txt', 'r') as f:
                                description = f.read()
                            traj_str += (f"#################################################################\n"
                                         f"# GENERATION {i_gen} (solved {levels[i_gen]} levels)\n\n "
                                         f"THEORY\n"
                                         f"{theory_str}\n\n"
                                         f"DESCRIPTION\n"
                                         f"{description}\n\n"
                                         f"LEVELS SOLVED: {levels[i_gen]}\n\n\n")
                        except:
                            pass
                    with open(seed_path + 'traj.txt', 'w') as f:
                        f.write(traj_str)
                    with open(f"/home/cedric/Documents/Research/Scratch/infer-vgdl/results/chain_analysis/{game}_{seed}.txt", 'w') as f:
                        f.write(traj_str)
                    stop = 1
                except:
                    print('    > failed')
                    stop = 1
                    pass

            stop = 1
    return res



if __name__ == '__main__':
    results = extract_results(study_path)
