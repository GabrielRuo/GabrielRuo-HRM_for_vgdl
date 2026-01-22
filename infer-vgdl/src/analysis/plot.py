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
games = [g for g in os.listdir(study_path) if any([w in g for w in ['portal', 'pushBo', 'bees', 'plaque', 'relational']]) and 'old' not in g and 'noisy' not in g and 'err' not in g]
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

    # keys_to_track = ['gen', 'life', 'episode', 'env_step', 'actions', 'smc_step', 'mcmc_step', 'loglikelihood', 'n_theories_evaluated',
    #                  'logprior', 'logjoint', 'loglikelihood_int', 'loglikelihood_lang' ,
    #                  'ground_truth_loglikelihood', 'ground_truth_loglikelihood_lang', 'ground_truth_loglikelihood_int', 'ground_truth_logprior', 'ground_truth_logjoint'
    #                  ]
    # thinking_metrics = dict(zip(keys_to_track, [[] for _ in range(len(keys_to_track))]))
    # for think in thinking:
    #     for k in keys_to_track:
    #         thinking_metrics[k].append(think[k])
    thinking_metrics = dict()

    keys_to_track = ['episodes', 'env_steps', 'actions', 'life', 'gen', 'n_levels_solved']
    episode_metrics = dict(zip(keys_to_track, [[] for _ in range(len(keys_to_track))]))
    episode_metrics['reward'] = []
    for i in sorted(list(data.keys())):#[:-1]:  #TODO remove here
        episode = data[i]
        for k in keys_to_track:
            episode_metrics[k].append(episode[k])
        # episode_metrics['reward'] = [sum(ep['reward']) for ep in episode['traj_episode']]
    return episode_metrics, thinking_metrics

def extract_results(study_path=study_path):
    total = 0
    for game in games:
        # game = 'portals'
        print(f'> extracting results for game {game}')
        game_str = game
        game_path = study_path + game + '/'
        seeds = os.listdir(game_path)
        if game_str not in results.keys():
            results[game_str] = dict()
        n_valid_seeds = 0
        for seed in seeds:
            # seed = '4'
            # if int(seed) > 9:
            #     continue
            print(f'  > extracting seed {seed}')
            seed_path = game_path + seed + '/'
            if seed not in results[game_str].keys():
                try:
                    episode_metrics, thinking_metrics = extract_seed(seed_path)
                    total += len(episode_metrics['gen'])
                    if not chain_study:
                        if len(episode_metrics['gen']) < 15 and not episode_metrics['n_levels_solved'][-1] == 4:
                            print('    > incomplete')
                        else:
                            print('    > success')
                    results[game_str][seed] = dict(episode_metrics=episode_metrics, thinking_metrics=thinking_metrics)
                    with open(study_path + 'extracted_res.pkl', 'wb') as f:
                        pickle.dump(results, f)
                except:
                    print('    > failed')
                    stop = 1
                    pass

            stop = 1
    print(f'Experiments: {int(total / (20 * 5 * 10) * 100)}%')
    return results

def plot_results(results):

    games = list(results.keys())
    # x_keys = ['generation']
    y_keys = ['n_levels_solved']
    labels = dict(generation='generation',
                  n_levels_solved='levels solved')
    n_lives = 10
    for y_key in y_keys:
        for game in games:
            fig_created = False
            # try:
            i_color = 0
            seeds = sorted(list(results[game].keys()))
            legends = []
            all_data = np.zeros([len(seeds), n_lives + 1])
            all_data.fill(np.nan)
            for i_seed, seed in enumerate(seeds):
                # if int(seed) > 9:
                #     continue
                legends.append(seed)
                metrics = results[game][seed]
                print(game, seed, len(metrics['episode_metrics']['gen']))
                if len(metrics['episode_metrics']['gen']) > 0 and not fig_created:
                    plt.figure(figsize=figsize)
                    fig_created = True
                if len(metrics['episode_metrics']['gen']) > 0:
                    if chain_study:
                        y = metrics['episode_metrics'][y_key]
                    else:
                        y = [0] + metrics['episode_metrics'][y_key]
                    if len(y) == 0:
                        stop = 1
                    if y[-1] == 4 and len(y) < n_lives + 1 and not chain_study:
                        y += [4] * ((n_lives + 1) - len(y))
                    all_data[i_seed, :len(y)] = y[:n_lives + 1]
                    y = np.array(y).astype(float)
                    y += np.random.rand(len(y)) * 0.05
                    if not chain_study:
                        y[0] = 0
                    if chain_study:
                        x = np.arange(1, len(y) + 1)
                    else:
                        x = np.arange(len(y))
                    if game == 'portals' and int(seed) == 4:
                        stop = 1
                    plt.plot(x, y, linewidth=linewidth, color=colors[i_color % len(colors)], label=seed)
                    i_color += 1

            if fig_created:
                if chain_study:
                    range_x = np.arange(1, n_lives + 1)
                else:
                    range_x = np.arange(n_lives + 1)
                if with_median:
                    y = np.nanmedian(all_data, axis=0)
                    if chain_study:
                        x = np.arange(1, len(y) + 1)
                    else:
                        x = np.arange(len(y))
                    plt.plot(x, y, linewidth=7, linestyle='--', color='k')

                if chain_study:
                    plt.xlabel('generation', fontweight='bold')
                else:
                    plt.xlabel('life', fontweight='bold')
                plt.ylabel(labels[y_key], fontweight='bold')
                # plt.legend(legends)
                if y_key == 'n_levels_solved':
                    plt.ylim([-0.04, 4.12])
                    plt.yticks([0, 1, 2, 3, 4], fontweight='bold')
                    plt.xticks(range_x, fontweight='bold')
                else:
                    plt.yticks(fontweight='bold')
                if chain_study:
                    plt.xlim([0.96, n_lives + .02])

                else:
                    plt.xlim([-0.04, n_lives + .02])
                plt.legend()
                plt.yticks(fontweight='bold')
                plt.tick_params(axis='both', which='major', width=2, length=8)
                plt.tick_params(axis='both', which='minor', width=2, length=8)
                plt.title(game, fontweight='bold')
                fig_id = f"{game}_{y_key}.png"
                plt.tight_layout()
                plt.savefig(plot_path + fig_id)
                plt.close('all')
            # except:
            #     stop = 1

    stop = 1



if __name__ == '__main__':
    results = extract_results(study_path)
    plot_results(results)
    stop = 1
