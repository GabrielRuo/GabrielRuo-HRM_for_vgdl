import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy import integrate
import pickle

data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/from_openmind/extracted_res.pkl"
conditions = [['machine_no_msg', 'machine_gpt_msg', 'machine_human_msg'], ['human_no_msg', 'human_gpt_msg', 'human_human_msg']]

def get_perf_lvl(lvls_solved, lvl):
    if lvl in lvls_solved:
        return lvls_solved.index(lvl) + 1
    else:
        for above_lvl in range(lvl, 5):
            if above_lvl in lvls_solved:
                return lvls_solved.index(above_lvl) + 1
        return 15


def calculate_auc(lives, max_lives=15, max_levels=None):
    if max_levels is None:
        max_levels = len(lives)
    x = list(range(1, max_lives + 1))
    y = [sum(1 for life in lives if life <= i) for i in x]
    x.insert(0, 0)
    y.insert(0, 0)
    auc = integrate.simps(y, x)
    normalized_auc = auc / (max_levels * max_lives)
    return normalized_auc


def calculate_differences_and_ci(data, max_lives=15):
    results = {}
    for env, algos in data.items():
        env_results = {}
        max_levels = max(len(run) for algo in algos for run in algo)

        # Calculate level-wise differences
        for level in range(max_levels):
            level_data = []
            for algo in algos:
                algo_level_data = [run[level] if level < len(run) else max_lives for run in algo]
                level_data.append(algo_level_data)

            for i in range(1, len(algos)):
                diff = np.mean(level_data[i]) - np.mean(level_data[0])
                if np.all(np.array(level_data[i]) == level_data[i][0]) and np.all(np.array(level_data[0]) == level_data[0][0]):
                    ci = (diff, diff)
                else:
                    t_stat, p_value = stats.ttest_ind(level_data[i], level_data[0])
                    ci = stats.t.interval(0.95, len(level_data[0]) + len(level_data[i]) - 2,
                                          loc=diff,
                                          scale=np.sqrt(np.var(level_data[i], ddof=1) / len(level_data[i]) +
                                                        np.var(level_data[0], ddof=1) / len(level_data[0])))
                env_results[f'Level_{level + 1}_diff_{i + 1}_1'] = diff
                env_results[f'Level_{level + 1}_ci_{i + 1}_1'] = ci

        # Calculate AUC differences
        auc_values = [[calculate_auc(run, max_lives, max_levels) for run in algo] for algo in algos]
        for i in range(1, len(algos)):
            diff = np.mean(auc_values[i]) - np.mean(auc_values[0])
            if np.all(np.array(auc_values[i]) == auc_values[i][0]) and np.all(np.array(auc_values[0]) == auc_values[0][0]):
                ci = (diff, diff)
            else:
                t_stat, p_value = stats.ttest_ind(auc_values[i], auc_values[0])
                ci = stats.t.interval(0.95, len(auc_values[0]) + len(auc_values[i]) - 2,
                                      loc=diff,
                                      scale=np.sqrt(np.var(auc_values[i], ddof=1) / len(auc_values[i]) +
                                                    np.var(auc_values[0], ddof=1) / len(auc_values[0])))
            env_results[f'AUC_diff_{i + 1}_1'] = diff
            env_results[f'AUC_ci_{i + 1}_1'] = ci

        results[env] = env_results
    return results


def plot_results(results):
    n_envs = len(results)
    n_levels = 4  # Set to 4 levels as per your data
    n_groups = (n_levels + 1) * n_envs  # +1 for AUC
    n_bars = 2

    fig, ax = plt.subplots(figsize=(n_groups * 3, 10))  # Increased figure width

    group_width = 5.5  # Width of each group (4 levels + AUC)
    bar_width = 0.5  # Increased bar width
    level_gap = 0.1  # Gap between levels within a group
    level_width = 1
    env_gap = 0.15  # Gap between environment groups

    colors = ['b', 'g']  # Assuming 2 algorithm comparisons

    for i, (env, env_results) in enumerate(results.items()):
        for j in range(n_levels + 1):  # 4 levels + AUC
            for k in range(n_bars):
                if j < n_levels:
                    diff_key = f'Level_{j + 1}_diff_{k + 2}_1'
                    ci_key = f'Level_{j + 1}_ci_{k + 2}_1'
                else:
                    diff_key = f'AUC_diff_{k + 2}_1'
                    ci_key = f'AUC_ci_{k + 2}_1'

                if diff_key in env_results:
                    diff = env_results[diff_key]
                    ci = env_results[ci_key]
                    yerr = np.abs(np.array(ci) - diff).reshape(2, 1)

                    x_pos = i * (group_width + env_gap) + j * (level_width + level_gap) + k * bar_width
                    ax.bar(x_pos, diff, bar_width,
                           yerr=yerr,
                           label=f'Algo {k + 2} vs Algo 1' if i == 0 and j == 0 else "",
                           capsize=5, color=colors[k], alpha=0.7)

    ax.set_ylabel('Difference in Lives/AUC')
    ax.set_title('Algorithm Performance Differences with 95% Confidence Intervals')

    # Set x-ticks and labels
    env_centers = [i * (group_width + env_gap) + group_width / 2 for i in range(n_envs)]
    ax.set_xticks(env_centers)
    ax.set_xticklabels(results.keys(), rotation=0, ha='center')

    # Add level labels
    for i in range(n_envs):
        for j in range(n_levels + 1):
            x_pos = i * (group_width + env_gap) + j + bar_width / 2
            if j < n_levels:
                plt.text(x_pos, ax.get_ylim()[0], f'L{j + 1}', ha='center', va='top')
            else:
                plt.text(x_pos, ax.get_ylim()[0], 'AUC', ha='center', va='top')

    ax.legend()
    ax.axhline(y=0, color='k', linestyle='--')

    plt.tight_layout()
    plt.show()

# Example usage
with open(data_path, 'rb') as f:
    raw_data = pickle.load(f)

data = dict()
for game, game_data in raw_data.items():
    data[game] = []
    for cond in conditions[0]:
        data[game].append([])
        for seed, seed_data in game_data[cond].items():
            scores = [get_perf_lvl(seed_data['n_levels_solved'], lvl) for lvl in range(1, 5)]
            data[game][-1].append(scores)

results = calculate_differences_and_ci(data, max_lives=15)
print(results)
plot_results(results)