import os
import pickle
import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from scipy import integrate
from src.utils import get_repo_path

repo_path = get_repo_path()
data_path = repo_path + "/data/inference_data/"
plot_path = repo_path + "/results/plots/"
os.makedirs(plot_path, exist_ok=True)

human_no_msg_path = data_path + "human_no_msg.json"
subject_to_seed_no_feedback_path = repo_path + "data_input/subject_and_seed_no_feedback.json"
# human_gpt_msg_path = data_path + "human_gpt_msg.json"
# human_human_msg_path = data_path + "human_human_msg.json"

games = [
    "avoidGeorge",    # ok
    "beesAndBirds",   # ok
    "preconditions",  # ok
    "portals",        # ok
    "pushBoulders",
    "relational",     # ok
    "plaqueAttack",   # ok
    "aliens",
    "missile_command",
    "jaws"
]

conditions = ['machine_human_feedback']

overwrite = False
figsize = (12, 7)
linewidth = 4
colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098], [0.466, 0.674, 0.188], [0.929, 0.694, 0.125],
          [0.494, 0.1844, 0.556], [0.3010, 0.745, 0.933], [0.635, 0.078, 0.184], 'deeppink', 'dimgray', 'teal']
plt.rcParams['axes.linewidth'] = 2  # Change the linewidth value as desired
plt.rcParams.update({'font.size': 16})  # Change the font size value as desired

def get_gen(filename):
    return int(filename.split('generation_')[1].split('_life')[0])

def get_life(filename):
    return int(filename.split('_life_')[1].split('_lvl')[0])

llm_msg_rankings = dict(avoidGeorge=[[1, 3, 0, 5, 4, 2, 6, 7, 8, 9],
                                 [1, 3, 5, 0, 4, 2, 7, 6, 9, 8],
                                 [1, 3, 5, 4, 2, 0, 6, 7, 8, 9]],
                    beesAndBirds=[[9, 2, 3, 8, 1, 7, 4, 5, 0, 6],
                                  [9, 2, 3, 8, 1, 7, 4, 5, 0, 6],
                                  [9, 2, 3, 8, 1, 4, 7, 5, 0, 6]],
                    preconditions=[[5, 9, 8, 0, 2, 1, 3, 7, 6, 4],
                                   [5, 9, 8, 2, 0, 1, 3, 7, 6, 4],
                                   [5, 9, 8, 0, 2, 1, 3, 7, 6, 4]],
                    portals=[[9, 5, 6, 3, 8, 7, 0, 1, 2, 4],
                             [9, 5, 6, 3, 7, 8, 0, 1, 2, 4],
                             [9, 5, 6, 3, 8, 7, 1, 0, 2, 4]],
                    pushBoulders=[[0, 7, 5, 1, 8, 6, 2, 9, 3, 4],
                                  [0, 5, 7, 8, 1, 2, 6, 9, 3, 4],
                                  [0, 5, 7, 1, 8, 2, 6, 9, 3, 4]],
                    relational=[[2, 9, 5, 4, 7, 1, 0, 3, 6, 8],
                                [2, 9, 4, 5, 7, 1, 3, 6, 0, 8],
                                [9, 5, 2, 4, 7, 1, 3, 6, 0, 8]],
                    plaqueAttack=[[8, 0, 5, 3, 7, 2, 1, 4, 9, 6],
                                  [0, 5, 8, 3, 4, 7, 1, 2, 6, 9],
                                  [0, 5, 8, 4, 3, 7, 1, 2, 6, 9]],
                    aliens=[[9, 5, 7, 1, 0, 3, 8, 6, 2, 4],
                            [9, 5, 7, 1, 0, 3, 8, 6, 2, 4],
                            [9, 5, 7, 1, 3, 0, 8, 2, 6, 4]],
                    missile_command=[[5, 0, 9, 3, 6, 7, 2, 8, 1, 4],
                                     [5, 0, 2, 3, 6, 7, 9, 8, 1, 4],
                                     [5, 0, 9, 3, 6, 2, 7, 8, 1, 4]],
                    jaws=[[0, 5, 7, 4, 8, 2, 1, 9, 3, 6],
                          [0, 5, 7, 8, 4, 2, 1, 9, 3, 6],
                          [0, 5, 7, 4, 8, 2, 1, 9, 3, 6]])

def extract_seed(seed_path):
    with open(seed_path + 'params.json', 'r') as f:
        params = json.load(f)
    n_lives_per_gen = params['exp_params']['n_lives_per_gen']
    file_names = os.listdir(seed_path + 'dumps/interaction_data/')
    n_gens = len(file_names)
    data = dict()
    for file_name in sorted(file_names):
        gen = get_gen(file_name)
        life = get_life(file_name)
        total_life = gen * n_lives_per_gen + life
        with open(seed_path + f'dumps/interaction_data/{file_name}', 'rb') as f:
            data[total_life] = pickle.load(f)

    keys_to_track = ['episodes', 'env_steps', 'actions', 'life', 'gen', 'n_levels_solved']
    episode_metrics = dict(zip(keys_to_track, [[] for _ in range(len(keys_to_track))]))
    episode_metrics['reward'] = []
    for i_life in sorted(list(data.keys())):
        episode = data[i_life]
        for k in keys_to_track:
            episode_metrics[k].append(episode[k])


    return episode_metrics


def extract_results(data_path, overwrite=True):
    if os.path.exists(data_path + 'extracted_res.pkl') and not overwrite:
        with open(data_path + 'extracted_res.pkl', 'rb') as f:
            results = pickle.load(f)
    else:
        results = dict()
    with open(human_no_msg_path, 'r') as f:
        human_no_msg_data = json.load(f)
    for game in games:
        game_str = game
        if game_str not in results.keys():
            results[game_str] = dict()
        print(f'> extracting results for game {game}')
        for cond in conditions:
            print(f'  > extracting results for cond {cond}')
            study_path = data_path + cond + '/'
            game_path = study_path + game + '/'
            if os.path.exists(game_path):
                seeds = os.listdir(game_path)
                if cond not in results[game_str].keys():
                    results[game_str][cond] = dict()
                for seed in seeds:
                    seed_path = game_path + seed + '/'
                    if seed not in results[game_str][cond].keys():
                        try:
                            episode_metrics = extract_seed(seed_path)
                            if len(episode_metrics['life']) < 15 and not episode_metrics['n_levels_solved'][-1] == 4:
                                print(f'    > seed {seed}, incomplete')
                                continue
                            elif len(episode_metrics['life']) < 15 and episode_metrics['n_levels_solved'][-1] == 4:
                                episode_metrics['n_levels_solved'] += [4] * (15 - len(episode_metrics['life']))
                            # print(f'    > seed {seed}, success')
                            episode_metrics['n_levels_solved'] = [0] + episode_metrics['n_levels_solved']
                            episode_metrics['life'] = np.arange(len(episode_metrics['n_levels_solved']))
                            results[game_str][cond][seed] = episode_metrics
                            with open(data_path + 'extracted_res.pkl', 'wb') as f:
                                pickle.dump(results, f)
                        except:
                            # print(f'    > seed {seed}, failure!!')
                            pass
                print(f"    > {len(results[game_str][cond])} valid seeds")

        human_cond = 'human_no_msg'
        game_id = f'JRNL_{game_str}_v0'
        human_data = human_no_msg_data[game_id]
        results[game_str][human_cond] = dict()
        print(f'  > extracting results for cond {human_cond}')
        lvls_data = dict()
        for ep in human_data:
            if ep['subject'] not in lvls_data.keys():
                lvls_data[ep['subject']] = [None] * 15
            if lvls_data[ep['subject']][ep['life']-1] is None or lvls_data[ep['subject']][ep['life']-1] < (ep['level'] + int(ep['won'])):
                lvls_data[ep['subject']][ep['life']-1] = ep['level'] + int(ep['won'])
        for subj, lvls in lvls_data.items():
            lvls = [l for l in lvls if l is not None]
            assert len(lvls) == 15 or lvls[-1] == 4
            lvls = [0] + lvls + [4] * (15 - len(lvls))
            assert len(lvls) == 16
            # print(game_str, human_cond, subj)
            results[game_str][human_cond][subj] = dict(life=np.arange(len(lvls)), n_levels_solved=lvls)
        print(f"    > {len(results[game_str][human_cond])} valid seeds")
    return results


def rank_with_average_ties(x):
    # Convert to negative to make highest values first
    arr = -np.asarray(x)
    order = arr.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(arr))

    # Average ranks for ties
    for i in range(len(arr)):
        tie_mask = arr == arr[i]
        if np.sum(tie_mask) > 1:
            ranks[tie_mask] = np.mean(ranks[tie_mask])

    return ranks + 1

def dense_rank_with_ties(x):
    # Sort unique values in descending order
    unique_vals = sorted(set(x), reverse=True)
    # Create value to rank mapping
    rank_map = {val: i+1 for i, val in enumerate(unique_vals)}
    # Return ranks
    return [rank_map[val] for val in x]


def competition_rank_with_ties(x):
    sorted_unique = sorted(set(x), reverse=True)
    value_rank = {}
    current_rank = 1

    for value in sorted_unique:
        value_rank[value] = current_rank
        current_rank += x.count(value)

    return [value_rank[v] for v in x]


def modified_competition_rank(x):
    # Convert to numpy array if not already
    x = np.asarray(x)
    # Get sorted unique values in descending order
    unique_vals = np.sort(np.unique(x))[::-1]
    ranks = np.zeros_like(x, dtype=float)

    current_rank = 1
    for val in unique_vals:
        mask = (x == val)
        ranks[mask] = current_rank
        current_rank += np.sum(mask)

    return ranks

def calculate_auc(lives, levels) -> float:
    if max(lives) == 0:
        return 0
    else:
        lives_norm = np.array(lives) / max(lives)
        return integrate.trapz(levels, lives_norm)


def get_ranks(games, results, cond):
    max_lives = 15
    ranks_per_game = dict()
    # print(cond)
    for game in games:
        # print(game)
        scores = []
        subjects = []
        for subj_id, subj_data in results[game][cond].items():
            # print(subj_id)
            subjects.append(subj_id)
            # print(subj_data['n_levels_solved'])
            for lvl in np.flip(np.arange(5)):
                if lvl in subj_data['n_levels_solved']:
                    when = np.argwhere(np.array(subj_data['n_levels_solved'])==lvl).flatten()[0]
                    score = 10 ** lvl + (max_lives + 1 - when)
                    break
            scores.append(score)

            # auc = calculate_auc(subj_data['life'], subj_data['n_levels_solved'])
            # scores.append(auc)
        ranks = rank_with_average_ties(scores)
        ranks_per_game[game] = dict(ranks=ranks, subjects=subjects)
    return ranks_per_game

def get_solved(games, results, cond):
    solved_per_game = dict()
    for game in games:
        solved = []
        subjects = []
        for subj_id, subj_data in results[game][cond].items():
            subjects.append(subj_id)
            if 4 in subj_data['n_levels_solved']:
                solved.append(True)
            else:
                solved.append(False)
        solved_per_game[game] = dict(solved=solved, subjects=subjects)
    return solved_per_game


def plot_correlations(results):
    games = list(results.keys())
    conditions = list(results[games[0]].keys())
    parent_cond = 'human_no_msg'
    children_cond = 'machine_human_feedback'
    with open(subject_to_seed_no_feedback_path, 'r') as f:
        subject_to_seed_no_feedback = json.load(f)

    parent_ranks = get_ranks(games, results, parent_cond)
    children_ranks = get_ranks(games, results, children_cond)
    parent_solved = get_solved(games, results, parent_cond)

    ranks_per_game = dict()
    for game in games:
        print(game)
        # ranks_per_game[game] = dict(receiver_game_rank=[], sender_game_rank=[], sender_avg_game_rank=[], receiver_avg_game_rank=[], llm_msg_rank_1=[], llm_msg_rank_3=[], llm_sender_avg_msg_rank_1=[], llm_sender_avg_msg_rank_3=[],
        #                             perf_prestige_and_msg_quality=[])
        ranks_per_game[game] = dict(receiver_game_rank=[], sender_game_rank=[], sender_avg_game_rank=[], receiver_avg_game_rank=[], sender_prestige=[])
        parent_solved_game = []
        for seed in range(20):
            seed = str(seed)
            if seed in children_ranks[game]['subjects']:
                rank = children_ranks[game]['ranks'][children_ranks[game]['subjects'].index(seed)]
                ranks_per_game[game]["receiver_game_rank"].append(rank)
                # compute score of parent on that game
                parent_subj_id = subject_to_seed_no_feedback[game]['seed2subject'][seed]
                ranks_per_game[game]["sender_game_rank"].append(parent_ranks[game]['ranks'][parent_ranks[game]['subjects'].index(parent_subj_id)])
                solved = parent_solved[game]['solved'][parent_solved[game]['subjects'].index(parent_subj_id)]
                parent_solved_game.append(solved)

                # compute avg score of parent on other games
                avg_game_scores = []
                for other_game in games:
                    if game == other_game:
                        continue
                    if parent_subj_id in parent_ranks[other_game]['subjects']:
                        avg_game_scores.append(parent_ranks[other_game]['ranks'][parent_ranks[other_game]['subjects'].index(parent_subj_id)])
                ranks_per_game[game]["sender_avg_game_rank"].append(np.mean(avg_game_scores))

                # compute avg score of students of that parent on other games
                student_scores = []
                for other_game in games:
                    if game == other_game:
                        continue
                    parent_seed = subject_to_seed_no_feedback[other_game]['subject2seed'].get(str(parent_subj_id), None)
                    if parent_seed is not None:
                        if str(parent_seed) in children_ranks[other_game]['subjects']:
                            student_scores.append(children_ranks[other_game]['ranks'][children_ranks[other_game]['subjects'].index(str(parent_seed))])
                ranks_per_game[game]["receiver_avg_game_rank"].append(np.mean(student_scores))
                ranks_per_game[game]["sender_prestige"].append((np.mean(avg_game_scores) + np.mean(student_scores)) / 2)
                print(parent_ranks[game]['ranks'][parent_ranks[game]['subjects'].index(parent_subj_id)], rank, np.mean(avg_game_scores), np.mean(student_scores), len(avg_game_scores), len(student_scores))


            # ranks_per_game[game]["llm_msg_rank_1"].append(llm_msg_rankings[game][0].index(int(seed)))
            # ranks_per_game[game]["llm_msg_rank_3"].append(np.mean([llm_msg_rankings[game][i].index(int(seed)) for i in range(3)]))

            # msg_scores_1 = []
            # msg_scores_3 = []
            # for other_game in games:
            #     if game == other_game:
            #         continue
            #     parent_seed = subject_to_seed_no_feedback[other_game]['subject2seed'].get(str(parent_subj_id), None)
            #     if parent_seed is not None:
            #         msg_scores_1.append(llm_msg_rankings[other_game][0].index(int(seed)))
            #         msg_scores_3.append(np.mean([llm_msg_rankings[other_game][i].index(int(seed)) for i in range(3)]))
            # ranks_per_game[game]["llm_sender_avg_msg_rank_1"].append(np.mean(msg_scores_1))
            # ranks_per_game[game]["llm_sender_avg_msg_rank_3"].append(np.mean(msg_scores_3))
            # ranks_per_game[game]["perf_prestige_and_msg_quality"].append((ranks_per_game[game]["llm_msg_rank_1"][-1] + ranks_per_game[game]["sender_avg_game_rank"][-1]) / 2)
        for key, ranks in ranks_per_game[game].copy().items():
            ranks_per_game[game][f"argsort_{key}"] = np.argsort(ranks).tolist()

    # with open(data_path + 'ranks.json', 'w') as f:
    #     json.dump(ranks_per_game, f)


    ranks_across_games = dict()
    for game, values in ranks_per_game.items():
        for key, ranks in values.items():
            if 'argsort' not in key:
                if key not in ranks_across_games.keys():
                    ranks_across_games[key] = []
                ranks_across_games[key] += ranks

    for key, ranks in ranks_across_games.items():
        if key == 'receiver_game_rank':
            continue
        # plt.figure()
        # plt.scatter(ranks, ranks_across_games['receiver_game_rank'])
        correlation, p_value = spearmanr(ranks, ranks_across_games['receiver_game_rank'])
        print(key)
        print(correlation, p_value)
        # plt.ylabel('receiver rank (/10)')
        # plt.xlabel(f'{key} (/10)')
        # plt.xticks(range(1, 11))
        # plt.yticks(range(1, 11))
        # plt.tight_layout()
        # plt.savefig(plot_path + f'{key}.png')
        # plt.close('all')

        # n_bins = 5
        n_seeds = 20
        bins_sizes = [5, 5, 5, 5]
        assert sum(bins_sizes) == n_seeds
        # n_per_bin = n_seeds // n_bins
        bins = []
        # labels = ['bottom 30%', 'middle 40%', 'top 30%']
        labels = ['bottom 25%', 'middle low 25%', 'middle high 25%', 'top 25%']
        for i_bin in range(len(bins_sizes)):
            bins.append([])
            min_r = 0 if i_bin == 0 else sum(bins_sizes[:i_bin])
            max_r = sum(bins_sizes[:i_bin+1])
            for game in ranks_per_game.keys():
                idx = np.flip(np.argsort(ranks_per_game[game][key]))[min_r: max_r]
                bins[-1] += [ranks_per_game[game]['receiver_game_rank'][i] for i in idx]

        plt.figure(figsize=figsize)
        # Plot bars
        plt.bar(range(len(bins_sizes)), [np.median(bin) for bin in bins])
        # Add individual points with jitter
        for i, bin_points in enumerate(bins):
            # Create horizontal jitter
            x = np.random.normal(i, 0.1, size=len(bin_points))
            plt.scatter(x, bin_points, color='black', alpha=0.5, s=30)

        plt.xlabel(f"{key}", fontweight='bold')
        plt.xticks(range(len(bins_sizes)), labels, fontweight='bold')
        plt.yticks(range(1, 21), fontweight='bold')
        plt.ylabel("receiver median rank", fontweight='bold')
        plt.tick_params(axis='both', which='major', width=2, length=8)
        plt.tick_params(axis='both', which='minor', width=2, length=8)
        plt.tight_layout()
        plt.savefig(plot_path + f'bar_{key}.png')
        plt.close('all')

        n_seeds = 20
        bins_sizes = [5, 5, 5, 5]
        assert sum(bins_sizes) == n_seeds
        bins_per_game = {}
        # labels = ['bottom 30%', 'middle 40%', 'top 30%']
        labels = ['bottom 25%', 'middle low 25%', 'middle high 25%', 'top 25%']

        # First organize data by game and bin
        for game in ranks_per_game.keys():
            bins_per_game[game] = []
            for i_bin in range(len(bins_sizes)):
                bins_per_game[game].append([])
                min_r = 0 if i_bin == 0 else sum(bins_sizes[:i_bin])
                max_r = sum(bins_sizes[:i_bin + 1])
                idx = np.flip(np.argsort(ranks_per_game[game][key]))[min_r: max_r]
                bins_per_game[game][-1] = [ranks_per_game[game]['receiver_game_rank'][i] for i in idx]

        # Create a subplot for each game
        n_games = len(ranks_per_game)
        fig, axes = plt.subplots(1, n_games, figsize=(5 * n_games, 5))

        for i_game, (game, bins) in enumerate(bins_per_game.items()):
            ax = axes[i_game]

            # Plot bars
            bars = ax.bar(range(len(bins_sizes)), [np.median(bin) for bin in bins])

            # Add individual points with jitter
            for i_bin, bin_points in enumerate(bins):
                x = np.random.normal(i_bin, 0.1, size=len(bin_points))
                ax.scatter(x, bin_points, color='black', alpha=0.5, s=30)

            ax.set_title(game, fontweight='bold')
            ax.set_xlabel(f"{key}", fontweight='bold')
            ax.set_xticks(range(len(bins_sizes)))
            ax.set_xticklabels(labels, fontweight='bold', rotation=45)
            ax.set_yticks(range(1, 21))
            ax.tick_params(axis='both', which='major', width=2, length=8)
            ax.tick_params(axis='both', which='minor', width=2, length=8)

            # Only add y-label to leftmost plot
            if i_game == 0:
                ax.set_ylabel("receiver median rank", fontweight='bold')

        plt.tight_layout()
        plt.savefig(plot_path + f'separate_bars_{key}.png')
        plt.close('all')



        stop = 1





if __name__ == '__main__':
    results = extract_results(data_path, overwrite=overwrite)
    plot_correlations(results)