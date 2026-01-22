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
from typing import Dict, List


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


def format_data():
    with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/targets.json", "r") as f:
        targets = json.load(f)
    with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/predictors.json", "r") as f:
        predictors = json.load(f)
    with open("/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/my_message_features.json", "r") as f:
        message_features = json.load(f)

    records = []
    for receiver_type in ['machine_receiver', 'human_receiver']:
        # if receiver_type == 'machine_receiver':
        #     continue
        for game in targets[receiver_type].keys():
            perfs = targets[receiver_type][game]
            # print(np.min(perfs), np.max(perfs))
            # print(perfs)
            feature_tags = message_features[game]["tags"]
            # to_remove = [(None, 'dynamics_ally'), (None, "confusion"), (None, "dynamics_white_resource"), ("aliens", 'lose_pink')]
            feature_tags = [f.replace('dynamics_lose', 'lose').replace('dynamics_win', 'win') for f in feature_tags]
            for player_idx, perf in enumerate(perfs):
                features = message_features[game][f"{player_idx}"]["answers"]

                record = {
                    'game': game,
                    'receiver_type': receiver_type,
                    'player_idx': player_idx,
                    'performance': perf,
                    'length': message_features[game][f"{player_idx}"]['length'],
                    'human_sender_other': predictors['human_sender_other'][game][player_idx],
                    'human_sender': predictors['human_sender'][game][player_idx],
                    # 'quality': message_features[game][f"{player_idx}"]['quality']
                }

                # Add game-specific features
                for feat_idx, feat_value in enumerate(features):
                    feat_name = feature_tags[feat_idx]
                    skip = False
                    # for key in to_remove:
                    #     if (key[0] is None or game == key[0]) and key[1] == feat_name:
                    #         skip = True
                    #         break
                    # if skip:
                    #     continue
                    record[f'feature_{feat_name}'] = feat_value

                # Add category features
                categories = ['dynamics', 'lose', 'win', 'confusion', 'false'] # 'confusion',  'false'
                for category in categories:
                    # Count features that belong to this category
                    category_features = [
                        int(feat_value)
                        for feat_idx, feat_value in enumerate(features)
                        if category in feature_tags[feat_idx].lower()
                    ]

                    if len(category_features) == 0:
                        # No features of this category in the game
                        record[f'prop_{category}'] = 0.5  # Our agreed-upon convention
                    else:
                        # Calculate proportion of positive features in this category
                        record[f'prop_{category}'] = sum(category_features) / len(category_features)

                records.append(record)

    return pd.DataFrame(records)

def compute_ranks(df):
    """Convert scores to ranks per game and receiver type independently"""
    df = df.copy()
    for game in df['game'].unique():
        for receiver in ['machine_receiver', 'human_receiver']:
            # if receiver == 'machine_receiver':
            #     continue
            mask = (df['game'] == game) & (df['receiver_type'] == receiver)
            scores = df.loc[mask, 'performance']
            df.loc[mask, 'performance'] = scores.rank(pct=True)  # percentage rank (0 to 1)
    return df


def run_fixed_model(df, ref_game='avoidGeorge'):
    """
    Fixed effects model with game dummies and standardized length/quality
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = df.copy()
    df['is_machine'] = (df['receiver_type'] == 'machine_receiver').astype(int)

    # Standardize length and quality
    for feat in ['length']:
        df[f'{feat}_z'] = (df[feat] - df[feat].mean()) / df[feat].std()

    formula = (f"performance ~ is_machine +  length_z + "# human_sender + human_sender_other + "
               f"prop_dynamics + prop_lose + prop_win + prop_false +"# prop_confusion +"
               f"C(game, Treatment(reference='{ref_game}'))")

    model = smf.ols(formula, data=df)
    results = model.fit(cov_type='cluster', cov_kwds={'groups': df['game']})

    print_model_results(results, title="Fixed Effects Model Results")
    return results


def print_model_results(results, title):
    """Helper function to print model results in a consistent format"""
    print(f"\n{title}")
    print("=" * len(title))

    # Main effects
    main_vars = ['is_machine', 'length_z', # 'human_sender', 'human_sender_other',
                 'prop_dynamics', 'prop_lose', 'prop_win', 'prop_confusion',
                 'prop_false']
    print("\nMain Effects:")
    print("-------------")
    for var in main_vars:
        if var in results.params:
            coef = results.params[var]
            se = results.bse[var]
            p = results.pvalues[var]
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"{var:20s}: {coef:6.3f} (SE: {se:5.3f}) {p:.6f} {stars}")

    # Game effects (for fixed model)
    game_vars = [v for v in results.params.index if v.startswith('C(game')]
    if game_vars:
        print("\nGame Effects:")
        print("------------")
        for var in game_vars:
            game = var.split('[T.')[-1].replace(']', '')
            coef = results.params[var]
            se = results.bse[var]
            p = results.pvalues[var]
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"{game:20s}: {coef:6.3f} (SE: {se:5.3f}) {p:.6f} {stars}")

    # Random effects (for mixed model)
    if hasattr(results, 'cov_re'):
        print("\nRandom Effects Variance:")
        print("----------------------")
        print(f"Game variance: {results.cov_re.iloc[0, 0]:.4f}")

    # Model fit
    print("\nModel Fit:")
    print("---------")
    if hasattr(results, 'rsquared'):
        print(f"R-squared: {results.rsquared:.3f}")
        print(f"Adj R-squared: {results.rsquared_adj:.3f}")


def plot_model_results(results, output_path=None):
    """Plot coefficient estimates with confidence intervals"""
    main_vars = ['is_machine', 'length_z',  #'human_sender', 'human_sender_other',
                 'prop_dynamics', 'prop_lose', 'prop_win', 'prop_false', 'prop_confusion',
                 ]
    main_vars = [v for v in main_vars if v in results.params]
    labels = {
        'is_machine': 'Machine (vs Human)',
        'length_z': 'Message Length',
        'prop_dynamics': 'Game Dynamics',
        'prop_lose': 'Loss Conditions',
        'prop_win': 'Win Conditions',
        'prop_false': 'False information',
        'prop_confusion': 'Uncertainty expression',
        'human_sender': "Perf of sender",
        'human_sender_other': "General perf of sender",
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    coefs = results.params[main_vars]
    ses = results.bse[main_vars]
    pvals = results.pvalues[main_vars]

    y_pos = np.arange(len(main_vars))

    # Plot coefficients and CIs
    ax.errorbar(coefs, y_pos, xerr=1.96 * ses, fmt='o', capsize=5, color='black', markersize=8)

    # Add vertical line at 0
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

    # Customize plot
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[var] for var in main_vars])
    ax.set_xlabel('Coefficient Estimate')

    # Add significance markers
    for i, pval in enumerate(pvals):
        if pval < 0.001:
            ax.text(ax.get_xlim()[1], i, '***', ha='left', va='center')
        elif pval < 0.01:
            ax.text(ax.get_xlim()[1], i, '**', ha='left', va='center')
        elif pval < 0.05:
            ax.text(ax.get_xlim()[1], i, '*', ha='left', va='center')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
    else:
        return fig, ax


def plot_correlations(df, output_path=None):
    """Plot correlation matrix between all features"""
    # Get all feature columns
    feature_cols = ['length', 'prop_dynamics', 'prop_lose',  'human_sender', 'human_sender_other',
                    'prop_win', ]

    # Compute correlation matrix
    corr = df[feature_cols].corr()

    # Create nicer labels
    labels = {
        'length': 'Message Length',
        'prop_dynamics': 'Game Dynamics',
        'prop_lose': 'Loss Conditions',
        'prop_win': 'Win Conditions',
        'human_sender': "Perf of sender",
        'human_sender_other': "General perf of sender",
    }

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap
    im = ax.imshow(corr, cmap='RdBu', vmin=-1, vmax=1)

    # Add colorbar
    plt.colorbar(im)

    # Add labels
    ax.set_xticks(np.arange(len(feature_cols)))
    ax.set_yticks(np.arange(len(feature_cols)))
    ax.set_xticklabels([labels[col] for col in feature_cols])
    ax.set_yticklabels([labels[col] for col in feature_cols])

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add correlation values in cells
    for i in range(len(feature_cols)):
        for j in range(len(feature_cols)):
            text = ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                           ha="center", va="center", color="black")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
    else:
        return fig, ax


def plot_all_features(df, output_path=None):
    """Plot performance by feature category including length and quality"""
    from scipy import stats

    # Prepare continuous features
    for feat in ['length', 'human_sender', 'human_sender_other']:#, 'quality']:
        df[f'{feat}_z'] = (df[feat] - df[feat].mean()) / df[feat].std()
        # Create binary split at median
        median = df[feat].median()
        df[f'{feat}_group'] = df[feat].map(lambda x: 'Yes' if x >= median else 'No')

    categories = ['dynamics', 'lose', 'win',  'length',  'human_sender', 'human_sender_other']
    titles = {
        'dynamics': 'msg mentions most key dynamics',
        'lose': 'msg mentions most loss conditions',
        'win': 'msg mentions most win conditions',
        'length': 'msg length above median',
        'human_sender': "sender perf above median",
        'human_sender_other': "sender general perf above median",

    }

    df = compute_ranks(df)

    fig, axes = plt.subplots(1, len(categories), figsize=(30, 5))
    bar_width = 0.35
    colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098]]

    for idx, category in enumerate(categories):
        ax = axes[idx]

        if category in ['length', 'human_sender', 'human_sender_other']:#, 'quality']:
            group_col = f'{category}_group'
        else:
            group_col = 'prop_group'
            # Split into 0% vs >=50%
            df['prop_group'] = df[f'prop_{category}'].map(lambda x: 'Yes' if x >= 0.5 else 'No')

        conditions = [
            ('machine_receiver', 'No'), ('machine_receiver', 'Yes'),
            ('human_receiver', 'No'), ('human_receiver', 'Yes')
        ]

        # Calculate statistics and perform significance tests
        stats_data = []
        for receiver in ['machine_receiver', 'human_receiver']:
            no_mask = (df['receiver_type'] == receiver) & (df[group_col] == 'No')
            yes_mask = (df['receiver_type'] == receiver) & (df[group_col] == 'Yes')
            no_data = df.loc[no_mask, 'performance']
            yes_data = df.loc[yes_mask, 'performance']

            if len(no_data) > 0 and len(yes_data) > 0:
                statistic, pvalue = stats.mannwhitneyu(no_data, yes_data, alternative='two-sided')
                stats_data.append({
                    'receiver': receiver,
                    'pvalue': pvalue
                })

        # Calculate bar heights and errors
        plot_data = []
        for receiver, group in conditions:
            mask = (df['receiver_type'] == receiver) & (df[group_col] == group)
            performances = df.loc[mask, 'performance']
            n_samples = len(performances)
            plot_data.append({
                'mean': performances.mean() if n_samples > 0 else 0,
                'sem': performances.std() / np.sqrt(n_samples) if n_samples > 0 else 0,
                'n': n_samples
            })

        x = np.arange(2)
        ax.set_ylim(0, 0.65)

        # Plot bars and error bars
        for i, (group, offset) in enumerate([('No', -bar_width / 2), ('Yes', bar_width / 2)]):
            ax.bar(x + offset,
                   [plot_data[i]['mean'], plot_data[i + 2]['mean']],
                   bar_width,
                   label=group,
                   color=colors[i])
            ax.errorbar(x + offset,
                        [plot_data[i]['mean'], plot_data[i + 2]['mean']],
                        yerr=[plot_data[i]['sem'], plot_data[i + 2]['sem']],
                        fmt='none',
                        color='black',
                        capsize=5)

            # Add n annotations
            for j in [0, 1]:
                idx = i + j * 2
                ax.text(x[j] + offset, 0.25,
                        f'n={plot_data[idx]["n"]}',
                        ha='center', va='center')

        # Add significance markers
        for stat in stats_data:
            x_pos = 0 if stat['receiver'] == 'machine_receiver' else 1
            y_max = 0.6
            if stat['pvalue'] < 0.001:
                text = '***'
            elif stat['pvalue'] < 0.01:
                text = '**'
            elif stat['pvalue'] < 0.05:
                text = '*'
            else:
                continue
            ax.text(x_pos, y_max, text, ha='center')

        ax.set_xticks(x)
        ax.set_xticklabels(['Machine', 'Human'])
        ax.set_title(titles[category])
        ax.legend(loc='lower right')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
        plt.close()
    else:
        return fig, axes



if __name__ == '__main__':
    df = format_data()
    output_path = "/home/cedric/Documents/Research/Scratch/infer-vgdl/results/message_analysis/plots/"

    # Run both models
    fixed_results = run_fixed_model(df)

    # Plot results
    plot_model_results(fixed_results, output_path + 'fixed_effects.png')

    # Plot correlations
    plot_correlations(df, output_path  +'corr.png')

    # Plot all features including length and quality
    plot_all_features(df, output_path + 'category_summary.png')
