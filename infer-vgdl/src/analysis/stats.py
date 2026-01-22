import numpy as np
from scipy import stats, integrate
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import pandas as pd
from scipy import integrate
import statsmodels.api as sm


def calculate_auc(lives: List[int], levels: List[int]) -> float:
    lives_norm = np.array(lives) / max(lives)
    levels = np.array(levels) / 4

    return integrate.trapz(levels, lives_norm)
    # return 15 if 1 not in levels else np.argwhere(levels == 1).flatten()[0]

def time_to_level(lives, levels, target_level):
    if target_level >= np.max(levels):
        return 15
    else:
        return np.argwhere(np.array(levels)>=target_level).flatten()[0] + 1

def auc_analysis(
        data_algo1: Dict[int, List[int]],
        data_algo2: Dict[int, List[int]],
        alpha: float = 0.05
) -> dict:
    """
    Analyze learning curves with multiple seeds per game.

    Args:
        data_algo1: Dict mapping game_id to list of (lives, levels) tuples for each seed
        data_algo2: Dict mapping game_id to list of (lives, levels) tuples for each seed
    """
    # Calculate mean AUC across seeds for each game
    auc_algo1 = []
    auc_algo2 = []

    for game_id in data_algo1.keys():
        # Calculate AUC for each seed
        game_aucs_1 = [calculate_auc(range(len(levels)), levels) for levels in data_algo1[game_id]]
        game_aucs_2 = [calculate_auc(range(len(levels)), levels) for levels in data_algo2[game_id]]

        # Store mean AUC across seeds
        auc_algo1.append(np.mean(game_aucs_1))
        auc_algo2.append(np.mean(game_aucs_2))

    # Perform paired t-test
    t_stat, p_value = stats.ttest_rel(auc_algo1, auc_algo2)

    # Calculate effect size
    d = (np.mean(auc_algo1) - np.mean(auc_algo2)) / np.std(np.array(auc_algo1) - np.array(auc_algo2))

    # Visualization
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.boxplot([auc_algo1, auc_algo2], labels=['Algorithm 1', 'Algorithm 2'])
    plt.title('Mean AUC Distribution by Algorithm')
    plt.ylabel('Area Under Curve (normalized)')

    plt.subplot(1, 2, 2)
    plt.scatter(range(len(auc_algo1)), auc_algo1, label='Algorithm 1')
    plt.scatter(range(len(auc_algo2)), auc_algo2, label='Algorithm 2')
    plt.xlabel('Game Number')
    plt.ylabel('Mean Area Under Curve (normalized)')
    plt.title('Per-Game Comparison')
    plt.legend()

    plt.tight_layout()

    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'cohens_d': d,
        'mean_diff (neg = AUC2> AUC1)': np.mean(auc_algo1) - np.mean(auc_algo2),
        'significant': p_value < alpha,
        'auc_algo1': auc_algo1,
        'auc_algo2': auc_algo2
    }


def plot_relative_auc(data, games):
    # Calculate relative AUCs
    machine_human_diff = []
    machine_mach_diff = []
    human_human_diff = []
    human_mach_diff = []

    # For SEMs
    machine_human_sem = []
    machine_mach_sem = []
    human_human_sem = []
    human_mach_sem = []

    # For t-tests
    machine_human_pvals = []
    machine_mach_pvals = []
    human_human_pvals = []
    human_mach_pvals = []

    indexes = np.argsort(games)
    games = [games[i] for i in indexes]
    machine_base = []
    human_base = []

    target = 2
    for i_g in indexes:
        # Calculate AUCs for each participant
        m_base_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['machine_no_feedback'][i_g]]
        m_human_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['machine_human_feedback'][i_g]]
        m_mach_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['machine_machine_feedback'][i_g]]

        h_base_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['human_no_msg'][i_g]]
        h_human_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['human_human_msg'][i_g]]
        h_mach_aucs = [calculate_auc(range(len(curve)), curve) for curve in data['human_machine_msg'][i_g]]

        # m_base_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['machine_no_feedback'][i_g]]
        # m_human_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['machine_human_feedback'][i_g]]
        # m_mach_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['machine_machine_feedback'][i_g]]
        #
        # h_base_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['human_no_msg'][i_g]]
        # h_human_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['human_human_msg'][i_g]]
        # h_mach_aucs = [time_to_level(range(len(curve)), curve, target_level=target) for curve in data['human_machine_msg'][i_g]]

        # Calculate differences for each trial
        m_human_diffs = np.array(m_human_aucs) - np.mean(m_base_aucs)
        m_mach_diffs = np.array(m_mach_aucs) - np.mean(m_base_aucs)
        h_human_diffs = np.array(h_human_aucs) - np.mean(h_base_aucs)
        h_mach_diffs = np.array(h_mach_aucs) - np.mean(h_base_aucs)

        # Store differences of means
        machine_human_diff.append(np.mean(m_human_diffs))
        machine_mach_diff.append(np.mean(m_mach_diffs))
        human_human_diff.append(np.mean(h_human_diffs))
        human_mach_diff.append(np.mean(h_mach_diffs))

        # Calculate SEMs
        machine_human_sem.append(stats.sem(m_human_diffs))
        machine_mach_sem.append(stats.sem(m_mach_diffs))
        human_human_sem.append(stats.sem(h_human_diffs))
        human_mach_sem.append(stats.sem(h_mach_diffs))

        machine_base.append(np.median(m_human_aucs))
        human_base.append(np.median(h_human_aucs))

        # T-tests
        _, p_mh = stats.ttest_ind(m_human_aucs, m_base_aucs)
        _, p_mm = stats.ttest_ind(m_mach_aucs, m_base_aucs)
        _, p_hh = stats.ttest_ind(h_human_aucs, h_base_aucs)
        _, p_hm = stats.ttest_ind(h_mach_aucs, h_base_aucs)

        machine_human_pvals.append(p_mh)
        machine_mach_pvals.append(p_mm)
        human_human_pvals.append(p_hh)
        human_mach_pvals.append(p_hm)

    plt.rcParams['axes.linewidth'] = 4

    # Plotting
    fig, ax = plt.subplots(figsize=(17, 8))
    x = np.arange(len(games))
    width = 0.18
    gap = 0  # Gap between machine and human groups
    colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098], [0.6, 0.8, 0.94], [0.99, 0.8, 0.7]]

    # Plot bars with error bars
    error_params = dict(capsize=5, elinewidth=2)
    ax.bar(x - width * 1.5 - gap/2, human_human_diff, width, label='human (human msg)',
           color=colors[2], yerr=human_human_sem, error_kw=error_params)
    ax.bar(x - width / 2 - gap/2, human_mach_diff, width, label='human (model msg)',
           color=colors[0], yerr=human_mach_sem, error_kw=error_params)

    ax.bar(x + width /2 + gap/2, machine_human_diff, width, label='model (human msg)',
           color=colors[3], yerr=machine_human_sem, error_kw=error_params)
    ax.bar(x + width * 1.5 + gap/2, machine_mach_diff, width, label='model (model msg)',
           color=colors[1], yerr=machine_mach_sem, error_kw=error_params)



    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticklabels([0, 0.1, 0.2, 0.3, 0.4], fontweight='bold')
    ax.set_ylim((-0.08, 0.45))
    ax.set_xticks(x)
    plt.xlim(-0.5, 9.5)
    ax.set_ylabel('$\Delta$nAUC', fontweight='bold', fontsize=22)
    games = [g.replace('missile_command', 'missile').replace('plaqueAttack', 'plaque').replace('beesAndBirds', 'bees').replace('avoidGeorge', 'avoid').replace('pushBoulders', 'boulders').replace('preconditions', 'precond') for g in games]
    ax.tick_params(axis='both', which='major', width=5, length=12)
    ax.tick_params(axis='both', which='minor', width=5, length=12)
    ax.set_xticklabels(games, rotation=15, fontweight='bold', fontsize=22)
    plt.tight_layout()

    # Create a custom legend with 2x2 layout
    legend_elements = [
        plt.Line2D([0], [0], color=colors[2], label='human (human msg)', marker='s', linestyle='None', markersize=20),
        plt.Line2D([0], [0], color=colors[0], label='human (model msg)', marker='s', linestyle='None', markersize=20),
        plt.Line2D([0], [0], color=colors[3], label='model (human msg)', marker='s', linestyle='None', markersize=20),
        plt.Line2D([0], [0], color=colors[1], label='model (model msg)', marker='s', linestyle='None', markersize=20),
    ]

    ax.legend(handles=legend_elements, prop={'weight': 'bold', 'size': 24},
              loc='upper left', ncol=2,
              columnspacing=1.0, handletextpad=0.5)
    ax.grid(True, alpha=0.3)

    plt.savefig("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/plots/comparisons/comp.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.savefig("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/plots/comparisons/comp.pdf", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()

    return fig, ax
def old_mixed_effect_analysis(
        data_algo1: Dict[int, List[int]],
        data_algo2: Dict[int, List[int]],
        alpha: float = 0.05
) -> dict:
    """
    Analyze learning curves with unbalanced seeds using fixed effects for games.

    Args:
        data_algo1: Dict mapping game_id to list of (lives, levels) tuples
        data_algo2: Dict mapping game_id to list of (lives, levels) tuples
        alpha: Significance level
    """
    # Prepare data
    auc_data = []

    for game_id in data_algo1.keys():
        # Algorithm 1
        for seed_idx, levels in enumerate(data_algo1[game_id]):
            auc = calculate_auc(range(len(levels)), levels)
            auc_data.append({
                'game_id': game_id,
                'seed': seed_idx,
                'algorithm': 'algo1',
                'auc': auc
            })

        # Algorithm 2
        for seed_idx, levels in enumerate(data_algo2[game_id]):
            auc = calculate_auc(range(len(levels)), levels)
            auc_data.append({
                'game_id': game_id,
                'seed': seed_idx,
                'algorithm': 'algo2',
                'auc': auc
            })

    df = pd.DataFrame(auc_data)

    # Algo1 as reference (0), Algo2 as treatment (1)
    df['algorithm_dummy'] = (df['algorithm'] == 'algo2').astype(int)
    game_dummies = pd.get_dummies(df['game_id'], prefix='game')

    # Model matrix
    X = pd.concat([df[['algorithm_dummy']], game_dummies.iloc[:, :-1]], axis=1).astype(float)
    y = df['auc'].astype(float)

    # Fit model
    model = sm.OLS(y, X)
    result = model.fit()

    # Visualization
    plt.figure(figsize=(15, 5))

    # 1. Box plot
    plt.subplot(1, 3, 1)
    seeds_algo1 = len(data_algo1[0])
    seeds_algo2 = len(data_algo2[0])
    plt.boxplot([
        df[df['algorithm'] == 'algo1']['auc'],
        df[df['algorithm'] == 'algo2']['auc']
    ], labels=[f'Algo 1\n({seeds_algo1} seeds)', f'Algo 2\n({seeds_algo2} seeds)'])
    plt.title('AUC Distribution')
    plt.ylabel('Area Under Curve')

    # 2. Per-game means
    plt.subplot(1, 3, 2)
    for game_id in df['game_id'].unique():
        game_data = df[df['game_id'] == game_id]
        means_1 = game_data[game_data['algorithm'] == 'algo1']['auc'].mean()
        means_2 = game_data[game_data['algorithm'] == 'algo2']['auc'].mean()
        plt.plot([1, 2], [means_1, means_2], 'o-', alpha=0.5, label=f'Game {game_id}')

    plt.xticks([1, 2], ['Algorithm 1', 'Algorithm 2'])
    plt.ylabel('Mean AUC')
    plt.title('Per-game Means')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    # 3. Raw data scatter
    plt.subplot(1, 3, 3)
    for game_id in df['game_id'].unique():
        game_data = df[df['game_id'] == game_id]
        x1 = [game_id + np.random.normal(0, 0.05) for _ in range(len(game_data[game_data['algorithm'] == 'algo1']))]
        x2 = [game_id + np.random.normal(0, 0.05) for _ in range(len(game_data[game_data['algorithm'] == 'algo2']))]

        plt.scatter(x1, game_data[game_data['algorithm'] == 'algo1']['auc'],
                    alpha=0.6, label=f'Algo 1 (Game {game_id})')
        plt.scatter(x2, game_data[game_data['algorithm'] == 'algo2']['auc'],
                    alpha=0.6, label=f'Algo 2 (Game {game_id})')

    plt.xlabel('Game ID')
    plt.ylabel('AUC')
    plt.title('Raw Data Distribution')

    plt.tight_layout()
    means = df.groupby('algorithm')['auc'].mean()
    difference = means['algo2'] - means['algo1']

    return {
        'model_summary': result.summary(),
        'algorithm_effect': result.params['algorithm_dummy'],  # Positive = Algo2 better
        'algorithm_p_value': result.pvalues['algorithm_dummy'],
        'significant': result.pvalues['algorithm_dummy'] < alpha,
        'confidence_interval': result.conf_int().loc['algorithm_dummy'],
        'game_effects': result.params[1:],
        'df': df,
        'means': means,
        'difference': difference
    }


def fixed_effect_analysis(
        data_algo1: Dict[int, List[int]],
        data_algo2: Dict[int, List[int]],
        alpha: float = 0.05
) -> dict:
    """
    Analyze learning curves using mixed effects model with normalized scores.
    Uses both normalization and proper mixed effects to account for game differences.

    Args:
        data_algo1: Dict mapping game_id to list of (lives, levels) tuples
        data_algo2: Dict mapping game_id to list of (lives, levels) tuples
        alpha: Significance level
    """
    # Prepare data
    auc_data = []

    for game_id in data_algo1.keys():
        # Algorithm 1
        for seed_idx, levels in enumerate(data_algo1[game_id]):
            auc = calculate_auc(range(len(levels)), levels)
            auc_data.append({
                'game_id': game_id,
                'seed': seed_idx,
                'algorithm': 'algo1',
                'auc': auc
            })

        # Algorithm 2
        for seed_idx, levels in enumerate(data_algo2[game_id]):
            auc = calculate_auc(range(len(levels)), levels)
            auc_data.append({
                'game_id': game_id,
                'seed': seed_idx,
                'algorithm': 'algo2',
                'auc': auc
            })

    df = pd.DataFrame(auc_data)


    # Prepare for mixed effects model
    df['algorithm_dummy'] = (df['algorithm'] == 'algo2').astype(int)
    game_dummies = pd.get_dummies(df['game_id'], prefix='game')

    # Model matrix with intercept - ensure numeric types
    X = sm.add_constant(pd.concat([
        df[['algorithm_dummy']].astype(float),
        game_dummies.iloc[:, :-1].astype(float)  # Drop one game for identifiability
    ], axis=1))

    # Fit model using normalized AUC - ensure numeric types
    y = df['auc'].astype(float)
    model = sm.OLS(y, X)
    result = model.fit(cov_type='cluster', cov_kwds={'groups': df['game_id']})

    # Calculate effect size properly
    algo1_scores = df[df['algorithm'] == 'algo1']['auc']
    algo2_scores = df[df['algorithm'] == 'algo2']['auc']
    pooled_std = np.sqrt(
        ((len(algo1_scores) - 1) * algo1_scores.var() +
         (len(algo2_scores) - 1) * algo2_scores.var()) /
        (len(algo1_scores) + len(algo2_scores) - 2)
    )
    effect_size = (algo2_scores.mean() - algo1_scores.mean()) / pooled_std

    return {
        'model_summary': result.summary(),
        'algorithm_effect': result.params['algorithm_dummy'],
        'algorithm_p_value': result.pvalues['algorithm_dummy'],
        'significant': result.pvalues['algorithm_dummy'] < alpha,
        'effect_size': effect_size,
        'means': {
            'algo1': algo1_scores.mean(),
            'algo2': algo2_scores.mean()
        },
        'difference': algo2_scores.mean() - algo1_scores.mean(),
        'df': df
    }