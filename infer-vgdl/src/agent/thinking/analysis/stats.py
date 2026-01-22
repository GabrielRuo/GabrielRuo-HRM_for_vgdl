import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.formula.api import mixedlm
import pickle

data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/from_openmind/extracted_res.pkl"
conditions = [['machine_no_msg', 'machine_gpt_msg'], ['human_no_msg', 'human_gpt_msg']]

def get_perf_lvl(lvls_solved, lvl):
    if lvl in lvls_solved:
        return lvls_solved.index(lvl)
    else:
        for above_lvl in range(lvl, 5):
            if above_lvl in lvls_solved:
                return lvls_solved.index(above_lvl)
        return 15

def prepare_data_for_mixed_model(data_path):
    """
    Prepare data for mixed-effects model analysis.
    data: dict with keys as environment names, values as lists [algo1_results, algo2_results]
    Each algo_results is a list of runs, where each run is a list of lives used per level.
    """
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    formatted_data = dict()
    for game, game_data in data.items():
        formatted_data[game] = []
        for cond in conditions[0]:
            formatted_data[game].append([])
            for seed, seed_data in game_data[cond].items():
                scores = [get_perf_lvl(seed_data['n_levels_solved'], lvl) for lvl in range(1, 5)]
                formatted_data[game][-1].append(scores)

    df_list = []
    for env, results in formatted_data.items():
        for algo_idx, algo_results in enumerate(results):
            for run_idx, run in enumerate(algo_results):
                for level, lives in enumerate(run):
                    df_list.append({
                        'Environment': env,
                        'Algorithm': f'Algorithm {algo_idx + 1}',
                        'Run': run_idx,
                        'Level': level + 1,
                        'Lives': lives
                    })

    return pd.DataFrame(df_list)


def run_mixed_effects_model(df, level):
    """Run mixed-effects model for a specific level."""
    level_data = df[df['Level'] == level]
    model = mixedlm("Lives ~ Algorithm + Environment + Algorithm:Environment",
                    data=level_data,
                    groups="Run")
    results = model.fit()
    return results


def analyze_all_levels(df):
    """Analyze all levels and return combined results."""
    all_results = {}
    for level in df['Level'].unique():
        results = run_mixed_effects_model(df, level)
        all_results[level] = results
    return all_results


def plot_results(df, all_results):
    """Plot the results of the mixed-effects models."""
    # Plot effects for each level
    num_levels = len(all_results)
    fig, axes = plt.subplots(num_levels, 1, figsize=(12, 6 * num_levels), sharex=True)
    for level, (ax, (_, results)) in enumerate(zip(axes, all_results.items()), 1):
        effects = results.fe_params
        effects = effects[effects.index != 'Intercept']
        effects.plot(kind='bar', ax=ax)
        ax.set_title(f'Fixed Effects for Level {level}')
        ax.set_ylabel('Effect Size')
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.show()

    # Plot average lives per level for each algorithm and environment
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='Level', y='Lives', hue='Algorithm', data=df)
    plt.title('Average Lives per Level')
    plt.tight_layout()
    plt.show()



df = prepare_data_for_mixed_model(data_path)
all_results = analyze_all_levels(df)

# Print summary for each level
for level, results in all_results.items():
    print(f"\nResults for Level {level}:")
    print(results.summary())

plot_results(df, all_results)