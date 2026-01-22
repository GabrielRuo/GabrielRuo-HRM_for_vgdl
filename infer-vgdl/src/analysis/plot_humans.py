import os
import pickle
import json
import matplotlib.pyplot as plt
import numpy as np

data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/"
plot_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/results/plots/"
human_no_msg_path = data_path + "human_no_msg.json"
human_machine_msg_path = data_path + "human_machine_msg.json"
human_human_msg_path = data_path + "human_human_msg.json"
human_chain_path = data_path + 'human_chains.json'
data_path = human_chain_path

study = 'human_chain'
chain_study = 'chain' in study
plot_path = plot_path + study + '/'
os.makedirs(plot_path, exist_ok=True)

with_median = True

figsize = (10, 7)
linewidth = 4
colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098], [0.466, 0.674, 0.188], [0.929, 0.694, 0.125],
          [0.494, 0.1844, 0.556], [0.3010, 0.745, 0.933], [0.635, 0.078, 0.184], 'deeppink', 'dimgray', 'teal']
plt.rcParams['axes.linewidth'] = 2  # Change the linewidth value as desired
plt.rcParams.update({'font.size': 16})  # Change the font size value as desired
max_lives = 15
if chain_study:
    max_lives = 10

def get_gen(filename):
    return int(filename.split('generation_')[1].split('_life')[0])

def get_life(filename):
    return int(filename.split('_life_')[1].split('_lvl')[0])


def extract_results(data_path):
    import json

    with open(data_path, 'r') as f:
        data = json.load(f)

    results = dict()
    for game, game_data in data.items():

        if 'tutorial' not in game:
            game_str = game[5:-3]
            print(f'> extracting results for game {game}')
            if game_str not in results.keys():
                results[game_str] = dict()
            for element in game_data:
                seed = element['description_received_seed']
                if seed not in results[game_str].keys():
                    print(f'  > extracting seed {seed}')
                    results[game_str][seed] = dict(n_levels_solved=[None] * max_lives,
                                                   lvl_players=[None] * max_lives)
                if chain_study:
                    if results[game_str][seed]['n_levels_solved'][element['generation']] is not None:
                        results[game_str][seed]['n_levels_solved'][element['generation']] = max(element['level'] + int(element['won']), results[game_str][seed]['n_levels_solved'][element['generation']])
                    else:
                        results[game_str][seed]['n_levels_solved'][element['generation']] = element['level'] + int(element['won'])
                else:
                    if element['life'] <= max_lives:
                        if results[game_str][seed]['n_levels_solved'][element['life'] - 1] is not None:
                            results[game_str][seed]['n_levels_solved'][element['life'] - 1] = max(element['level'] + int(element['won']), results[game_str][seed]['n_levels_solved'][element['life'] - 1])
                        else:
                            results[game_str][seed]['n_levels_solved'][element['life'] - 1] = element['level'] + int(element['won'])
                        if element['won'] and element['level'] == 3:
                            results[game_str][seed]['n_levels_solved'][element['life']:] = [4] * (max_lives - element['life'])

    return results

def plot_results(results):

    games = list(results.keys())
    # x_keys = ['generation']
    y_keys = ['n_levels_solved']
    labels = dict(generation='generation',
                  n_levels_solved='levels solved')
    for y_key in y_keys:
        for game in games:
            fig_created = False
            try:
                i_color = 0
                seeds = sorted(list(results[game].keys()))
                legends = []
                all_data = np.zeros([len(seeds), max_lives + 1])
                all_data.fill(np.nan)
                for i_seed, seed in enumerate(seeds):
                    legends.append(seed)
                    res = results[game][seed]
                    print(game, seed, len(res['n_levels_solved']))
                    if len(res['n_levels_solved']) > 0 and not fig_created:
                        plt.figure(figsize=figsize)
                        fig_created = True
                    if fig_created:
                        if chain_study:
                            y = res[y_key]
                            x = np.arange(1, len(y) + 1)
                            # y = [0] + res[y_key]
                            # x = np.arange(0, len(y))
                        else:
                            y = [0] + res[y_key]
                            if y[-1] == 4 and len(y) < max_lives + 1 and not chain_study:
                                y += [4] * ((max_lives + 1) - len(y))
                            x = np.arange(len(y))
                        all_data[i_seed, :len(y)] = y
                        y = np.array(y).astype(float)
                        y += np.random.rand(len(y)) * 0.05
                        if not chain_study:
                            y[0] = 0
                        plt.plot(x, y, linewidth=linewidth, color=colors[i_color % len(colors)])
                        i_color += 1

                if fig_created:
                    if with_median:
                        y = np.nanmedian(all_data, axis=0)
                        if chain_study:
                            # x = range(0, len(y))
                            x = range(1, len(y) + 1)
                        else:
                            x = range(len(y))
                        plt.plot(x, y, linewidth=linewidth, linestyle='--', color='k')

                    if chain_study:
                        plt.xlabel('generation', fontweight='bold')
                    else:
                        plt.xlabel('life', fontweight='bold')
                    plt.ylabel(labels[y_key], fontweight='bold')
                    plt.legend(legends)
                    if y_key == 'n_levels_solved':
                        plt.ylim([-0.04, 4.12])
                        plt.yticks([0, 1, 2, 3, 4], fontweight='bold')
                        plt.xticks(range(max_lives + 1), fontweight='bold')
                    else:
                        plt.yticks(fontweight='bold')
                    if chain_study:
                        plt.xlim([0.96, max_lives + .02])
                        # plt.xlim([-0.04, max_lives + .02])
                    else:
                        plt.xlim([-0.04, max_lives + .02])

                    plt.yticks(fontweight='bold')
                    plt.tick_params(axis='both', which='major', width=2, length=8)
                    plt.tick_params(axis='both', which='minor', width=2, length=8)
                    plt.title(game, fontweight='bold')
                    fig_id = f"{game}_{y_key}.png"
                    plt.tight_layout()
                    plt.savefig(plot_path + fig_id)
                    plt.close('all')
            except:
                stop = 1

    stop = 1



if __name__ == '__main__':
    results = extract_results(data_path)
    plot_results(results)
    stop = 1
