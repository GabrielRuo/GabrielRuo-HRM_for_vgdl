import os
import pickle
import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from scipy import integrate
import pandas as pd
import seaborn as sns
from scipy import stats
from src.utils import get_repo_path

repo_path = get_repo_path()
data_path = repo_path + "/data/inference_data/"
plot_path = repo_path + "/results/plots/"
os.makedirs(plot_path, exist_ok=True)

human_no_msg_path = data_path + "human_no_msg.json"
human_machine_msg_path = data_path + "human_machine_msg.json"
human_human_msg_path = data_path + "human_human_msg.json"
subject_to_seed_no_feedback_path = repo_path + "data_input/subject_and_seed_no_feedback.json"
subject_to_seed_human_feedback_path = repo_path + "data_input/subject_and_seed_human_feedback.json"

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

conditions = ['machine_human_feedback', 'machine_no_feedback']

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
    if os.path.exists(data_path + 'extracted_res_corr.pkl') and not overwrite:
        with open(data_path + 'extracted_res_corr.pkl', 'rb') as f:
            results = pickle.load(f)
    else:
        results = dict()
    with open(human_no_msg_path, 'r') as f:
        human_no_msg_data = json.load(f)
    with open(human_machine_msg_path, 'r') as f:
        human_machine_msg_data = json.load(f)
    with open(human_human_msg_path, 'r') as f:
        human_human_msg_data = json.load(f)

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
                            with open(data_path + 'extracted_res_corr.pkl', 'wb') as f:
                                pickle.dump(results, f)
                        except:
                            # print(f'    > seed {seed}, failure!!')
                            pass
                print(f"    > {len(results[game_str][cond])} valid seeds")

        human_game_id = f"JRNL_{game_str}_v0"
        human_conditions = ['human_no_msg', 'human_machine_msg', 'human_human_msg']#, 'human_gpt_msg', 'human_human_msg']
        human_data = [human_no_msg_data[human_game_id], human_machine_msg_data[human_game_id], human_human_msg_data[human_game_id]]#, human_gpt_msg_data[human_game_id], human_human_msg_data[human_game_id]]
        for cond, cond_data in zip(human_conditions, human_data):
            results[game_str][cond] = dict()

            print(f'  > extracting results for cond {cond}')
            lvls_data = dict()
            for ep in cond_data:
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
                results[game_str][cond][subj] = dict(life=np.arange(len(lvls)), n_levels_solved=lvls)
            print(f"    > {len(results[game_str][cond])} valid seeds")
    return results

def calculate_auc(lives, levels) -> float:
    if max(lives) == 0:
        return 0
    else:
        lives_norm = np.array(lives) / max(lives) / 4
        return integrate.trapz(levels, lives_norm)

def get_perf(games, results, cond):
    max_lives = 15
    perf_per_game = dict()
    for game in games:
        scores = []
        ids = []
        for subj_id, subj_data in results[game][cond].items():
            ids.append(subj_id)
            assert len(subj_data['n_levels_solved']) == max_lives + 1
            auc = calculate_auc(subj_data['life'], subj_data['n_levels_solved'])
            n = 1
            time_to_n = np.argwhere(np.array(subj_data['n_levels_solved']) >= n).flatten()[0] if np.max(subj_data['n_levels_solved']) >= n else 15
            scores.append(auc)
        scores = np.array(scores)
        mean, std = scores.mean(), scores.std()
        perf_per_game[game] = dict(ids=ids, scores=scores, normalized_scores=(scores-scores.mean())/scores.std(), mean=mean, std=std)
    return perf_per_game


def format_data(results):
    games = list(results.keys())
    conditions = list(results[games[0]].keys())
    parent_cond = 'human_no_msg'
    machine_children_cond = 'machine_human_feedback'
    human_children_cond = 'human_human_msg'
    with open(subject_to_seed_no_feedback_path, 'r') as f:
        subject_to_seed_no_feedback = json.load(f)

    with open(subject_to_seed_human_feedback_path, 'r') as f:
        subject_to_seed_human_feedback = json.load(f)

    human_sender = get_perf(games, results, parent_cond)
    machine_sender = get_perf(games, results, 'machine_no_feedback')
    machine_receiver = get_perf(games, results, machine_children_cond)
    human_receiver = get_perf(games, results, human_children_cond)

    # avg_aucs = []
    # games = sorted(list(machine_sender.keys()))
    # for game in games:
    #     if 'avoid' in game or 'relational' in game:
    #         continue
    #     machine_data = machine_sender[game]
    #     human_data = human_sender[game]
    #     avg_aucs.append([machine_data['mean'], human_data['mean']])
    # avg_aucs = np.array(avg_aucs)
    # plt.figure()
    # plt.scatter(avg_aucs[:, 0], avg_aucs[:, 1])
    # plt.xlabel('machine average AUC')
    # plt.ylabel('human average AUC')
    # corr = stats.spearmanr(avg_aucs[:, 0], avg_aucs[:, 1])
    # print(corr.correlation, corr.pvalue)
    # corr = stats.pearsonr(avg_aucs[:, 0], avg_aucs[:, 1])
    # print(corr.correlation, corr.pvalue)



    raw_data = dict(human_sender=human_sender, machine_receiver=machine_receiver, human_receiver=human_receiver)
    targets = dict(machine_receiver=dict(), human_receiver=dict())
    predictors = dict(human_sender_id=dict(), human_sender=dict(), machine_receiver=dict(), human_receiver=dict(), human_sender_other=dict(), human_sender_all=dict(), human_sender_machine_receiver_perf=dict(), human_sender_human_receiver_perf=dict(), human_sender_all_receiver_perf=dict())
    data = dict(raw_data=raw_data, targets=targets, predictors=predictors)

    for game in games:
        print(game)
        for key in targets.keys():
            targets[key][game] = []
        for key in predictors.keys():
            predictors[key][game] = []

        for seed in range(20):
            seed = str(seed)
            human_sender_hash = subject_to_seed_no_feedback[game]['seed2subject'][seed]
            human_sender_id = human_sender[game]['ids'].index(human_sender_hash)
            human_sender_score = human_sender[game]['normalized_scores'][human_sender_id]
            predictors['human_sender'][game].append(human_sender_score)
            predictors['human_sender_id'][game].append(human_sender_hash)

            machine_receiver_id = machine_receiver[game]['ids'].index(seed)
            machine_receiver_score = machine_receiver[game]['normalized_scores'][machine_receiver_id]
            predictors['machine_receiver'][game].append(machine_receiver_score)
            targets['machine_receiver'][game].append(machine_receiver_score)

            human_receiver_hash = subject_to_seed_human_feedback[game]['prev_subject2subject'][human_sender_hash]
            human_receiver_id = human_receiver[game]['ids'].index(human_receiver_hash)
            human_receiver_score = human_receiver[game]['normalized_scores'][human_receiver_id]
            predictors['human_receiver'][game].append(human_receiver_score)
            targets['human_receiver'][game].append(human_receiver_score)

            # compute avg score of human sender on other games
            other_game_scores = []
            all_game_scores = []
            for other_game in games:
                if human_sender_hash in human_sender[other_game]['ids']:
                    human_sender_other_id = human_sender[other_game]['ids'].index(human_sender_hash)
                    human_sender_other_score = human_sender[other_game]['normalized_scores'][human_sender_other_id]
                    all_game_scores.append(human_sender_other_score)
                    if game != other_game:
                        other_game_scores.append(human_sender_other_score)
            predictors['human_sender_other'][game].append(np.mean(other_game_scores))
            predictors['human_sender_all'][game].append(np.mean(all_game_scores))

            # compute avg score of receivers of that sender on other games
            machine_receiver_scores = []
            human_receiver_scores = []
            all_receiver_scores = []
            for other_game in games:
                if game == other_game:
                    continue
                sender_seed = subject_to_seed_no_feedback[other_game]['subject2seed'].get(human_sender_hash, None)
                if sender_seed is not None:
                    sender_seed = str(sender_seed)
                    if sender_seed in machine_receiver[other_game]['ids']:
                        machine_receiver_id = machine_receiver[other_game]['ids'].index(sender_seed)
                        machine_receiver_score = machine_receiver[other_game]['normalized_scores'][machine_receiver_id]
                        machine_receiver_scores.append(machine_receiver_score)
                        all_receiver_scores.append(machine_receiver_score)
                    sender_hashes = [subject_to_seed_human_feedback[other_game]['subject2prev_subject'][human_receiver_hash] for human_receiver_hash in human_receiver[other_game]['ids']]
                    if human_sender_hash in sender_hashes:
                        receiver_id = sender_hashes.index(human_sender_hash)
                        receiver_score = human_receiver[other_game]['normalized_scores'][receiver_id]
                        human_receiver_scores.append(receiver_score)
                        all_receiver_scores.append(receiver_score)
            predictors['human_sender_human_receiver_perf'][game].append(np.mean(human_receiver_scores))
            predictors['human_sender_machine_receiver_perf'][game].append(np.mean(machine_receiver_scores))
            predictors['human_sender_all_receiver_perf'][game].append(np.mean(all_receiver_scores))


    for selection in ['helps_both', 'helps_machines', 'helps_humans', 'helps_humans_not_machines', 'helps_machines_not_humans',
                      'worse_both', 'worse_machines', 'worse_humans']:
        print('\n------------------------------\n', selection, '\n------------------------------\n')

        for game in data['targets']['machine_receiver'].keys():
            print('\n', game, '\n')
            if 'not' in selection:
                score = np.array(data['targets']['machine_receiver'][game]) - np.array(data['targets']['human_receiver'][game])
                seeds = np.argsort(score)
                if 'machines_not_humans' in selection:
                    seeds = np.flip(seeds)
            elif 'helps' in selection:
                if 'both' in selection:
                    score = np.array(data['targets']['machine_receiver'][game]) + np.array(data['targets']['human_receiver'][game])
                elif 'humans' in selection:
                    score = np.array(data['targets']['human_receiver'][game])
                elif 'machines' in selection:
                    score = np.array(data['targets']['machine_receiver'][game])
                seeds = np.flip(np.argsort(score))
            elif 'worse' in selection:
                if 'both' in selection:
                    score = np.array(data['targets']['machine_receiver'][game]) + np.array(data['targets']['human_receiver'][game])
                elif 'humans' in selection:
                    score = np.array(data['targets']['human_receiver'][game])
                elif 'machines' in selection:
                    score = np.array(data['targets']['machine_receiver'][game])
                seeds = np.argsort(score)
            for seed in seeds[:3]:
                print(f"machine auc: {data['targets']['machine_receiver'][game][seed]}, human auc: {data['targets']['human_receiver'][game][seed]}")
                with open(f'/home/cedric/Documents/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt', 'r') as f:
                    description = f.read()
                print(description, '\n-------')


        stop = 1


    structured_data = []
    target_keys = list(data['targets'].keys())

    # Get all unique games
    games = set()
    for target_data in data['targets'].values():
        games.update(target_data.keys())

    # For each game, match scores by index
    for game in games:
        # Get max length of score lists for this game
        max_len = max(
            len(data['targets'][tk].get(game, []))
            for tk in target_keys
        )

        for idx in range(max_len):
            entry = {'game': game, 'index': idx}

            # Add target scores
            for tk in target_keys:
                scores = data['targets'][tk].get(game, [])
                if idx < len(scores):
                    entry[f'target_{tk}'] = scores[idx]

            # Add predictor scores
            for pred_key, pred_data in data['predictors'].items():
                if game in pred_data:
                    scores = pred_data[game]
                    if idx < len(scores):
                        entry[f'predictor_{pred_key}'] = scores[idx]

            structured_data.append(entry)

    return pd.DataFrame(structured_data)


def compute_correlations(df):
    results = []
    target_cols = [col for col in df.columns if col.startswith('target_')]
    predictor_cols = [col for col in df.columns if col.startswith('predictor_')]

    # Overall correlations
    for target in target_cols:
        for predictor in predictor_cols:
            corr = stats.spearmanr(df[target].dropna(), df[predictor].dropna())
            # corr = stats.pearsonr(df[target].dropna(), df[predictor].dropna())
            results.append({
                'target': target,
                'game': 'all',
                'predictor': predictor,
                'correlation': corr.correlation,
                'pvalue': corr.pvalue
            })

    # Per-game correlations
    for game in df['game'].unique():
        game_data = df[df['game'] == game]
        for target in target_cols:
            for predictor in predictor_cols:
                corr = stats.spearmanr(game_data[target].dropna(),
                                       game_data[predictor].dropna())
                # corr = stats.pearsonr(game_data[target].dropna(),
                #                        game_data[predictor].dropna())
                results.append({
                    'target': target,
                    'game': game,
                    'predictor': predictor,
                    'correlation': corr.correlation,
                    'pvalue': corr.pvalue
                })

    return pd.DataFrame(results)


def plot_correlations(df):
    target_cols = [col for col in df.columns if col.startswith('target_')]
    predictor_cols = [col for col in df.columns if col.startswith('predictor_')]

    # Plot settings
    n_predictors = len(predictor_cols)
    n_cols = 4
    n_rows = (n_predictors + n_cols - 1) // n_cols * len(target_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 6 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for target_idx, target in enumerate(target_cols):
        row_start = target_idx * ((n_predictors + n_cols - 1) // n_cols)

        for pred_idx, predictor in enumerate(predictor_cols):
            row = row_start + pred_idx // n_cols
            col = pred_idx % n_cols

            sns.scatterplot(data=df, x=predictor, y=target,
                            hue='game', ax=axes[row, col])
            axes[row, col].set_title(f'{target} vs {predictor}')

    # Hide unused subplots
    total_plots = len(target_cols) * len(predictor_cols)
    for idx in range(total_plots, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].set_visible(False)

    plt.tight_layout()

    # Correlation matrices - just predictors vs targets
    fig_corr, axes_corr = plt.subplots(1, len(target_cols), figsize=(8 * len(target_cols), 6))
    if len(target_cols) == 1:
        axes_corr = [axes_corr]

    for ax, target in zip(axes_corr, target_cols):
        # Calculate correlations between this target and all predictors
        corrs = []
        for pred in predictor_cols:
            corr = stats.spearmanr(df[target].dropna(), df[pred].dropna()).correlation
            corrs.append(corr)

        corr_df = pd.DataFrame(corrs, index=predictor_cols, columns=[target])
        sns.heatmap(corr_df, annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title(f'Correlations with {target}')

    plt.tight_layout()
    return fig, fig_corr

def print_correlation_summary(df):
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    # Print correlations for all games
    # Add significance marker
    for game in correlations['game'].unique():
        print(f"\n=== {game} ===")
        game_data = correlations[correlations['game'] == game]
        pivot_table = game_data.pivot(index='predictor', columns='target', values=['correlation', 'pvalue'])

        # Add significance column
        pivot_table[('significance', 'target_human_receiver')] = pivot_table[('pvalue', 'target_human_receiver')].apply(lambda x: '*' if x < 0.05 else '')
        pivot_table[('significance', 'target_machine_receiver')] = pivot_table[('pvalue', 'target_machine_receiver')].apply(lambda x: '*' if x < 0.05 else '')

        # Reorder columns to put significance next to correlation
        column_order = [
            ('correlation', 'target_human_receiver'),
            ('significance', 'target_human_receiver'),
            ('correlation', 'target_machine_receiver'),
            ('significance', 'target_machine_receiver'),
            ('pvalue', 'target_human_receiver'),
            ('pvalue', 'target_machine_receiver')
        ]
        print(pivot_table[column_order].round(5))


def plot_binned_relationships(df, correlations, n_bins=5, p_threshold=0.05):
    sig_pairs = []
    for target in [col for col in df.columns if col.startswith('target_')]:
        for predictor in [col for col in df.columns if col.startswith('predictor_')]:
            corr_data = correlations[
                (correlations['game'] == 'all') &
                (correlations['target'] == target) &
                (correlations['predictor'] == predictor)
                ]
            if not corr_data.empty and corr_data['pvalue'].iloc[0] < p_threshold:
                sig_pairs.append((target, predictor))

    if not sig_pairs:
        print("No significant correlations found!")
        return None

    n_pairs = len(sig_pairs)
    n_cols = min(4, n_pairs)
    n_rows = (n_pairs + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
    axes = axes.flatten() if n_pairs > 1 else [axes]

    for plot_idx, (target, predictor) in enumerate(sig_pairs):
        ax = axes[plot_idx]
        bin_data = {i: [] for i in range(n_bins)}  # Will store scores for each bin

        # Bin data within each game and collect scores
        for game in df['game'].unique():
            game_data = df[df['game'] == game]
            try:
                game_bins = pd.qcut(game_data[predictor], n_bins, labels=False, duplicates='drop')
                for bin_id in range(n_bins):
                    scores = game_data[game_bins == bin_id][target].values
                    bin_data[bin_id].extend(scores)
            except ValueError as e:
                print(f"Warning: Couldn't create bins for {game} - {predictor}: {e}")
                continue

        # Calculate means and SEMs for each bin
        bin_means = []
        bin_sems = []
        for bin_id in range(n_bins):
            scores = bin_data[bin_id]
            if scores:
                bin_means.append(np.mean(scores))
                bin_sems.append(stats.sem(scores))
            else:
                bin_means.append(0)
                bin_sems.append(0)

        # Plot bars with error bars
        x = range(n_bins)
        ax.bar(x, bin_means, alpha=0.7, yerr=bin_sems, capsize=5)

        corr_data = correlations[
            (correlations['game'] == 'all') &
            (correlations['target'] == target) &
            (correlations['predictor'] == predictor)
            ].iloc[0]

        ax.set_title(f'{target}\nvs\n{predictor}\nr={corr_data["correlation"]:.3f}, p={corr_data["pvalue"]:.3f}')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{i * 20}-{(i + 1) * 20}%' for i in range(n_bins)])
        ax.set_ylabel('Z-score')

    # Hide unused subplots
    for idx in range(len(sig_pairs), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    results = extract_results(data_path, overwrite=overwrite)
    df = format_data(results)

    # Compute and display correlations
    correlations = compute_correlations(df)
    print("\nCorrelation Analysis:")
    print_correlation_summary(correlations)

    # Create and display plots
    # plot_correlations(df)
    # plt.show()

    fig_binned = plot_binned_relationships(df, correlations, n_bins=5, p_threshold=0.05)
    plt.show()