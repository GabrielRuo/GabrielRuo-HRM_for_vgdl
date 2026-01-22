import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(path):
    """Load and structure the data for analysis."""
    with open(path, 'r') as f:
        data = json.load(f)

    # Create structured DataFrame for AUC scores only
    games_data = []
    for game, game_data in data['auc'].items():
        for sender, machine_receiver, human_receiver in zip(
                game_data['human_sender'],
                game_data['machine_receiver'],
                game_data['human_receiver']):
            games_data.append({
                'game': game,
                'human_sender': sender,
                'machine_receiver': machine_receiver,
                'human_receiver': human_receiver
            })

    return pd.DataFrame(games_data)


def standardize_scores(df):
    """Standardize scores within each game."""
    scaler = StandardScaler()
    for game in df['game'].unique():
        game_mask = df['game'] == game
        for col in ['human_sender', 'machine_receiver', 'human_receiver']:
            df.loc[game_mask, f'{col}_std'] = scaler.fit_transform(
                df.loc[game_mask, col].values.reshape(-1, 1)
            )
    return df


def game_by_game_analysis(df):
    """Analyze correlations for each game separately."""
    results = []
    for game in df['game'].unique():
        game_data = df[df['game'] == game]

        # Calculate correlations
        sender_machine_corr = stats.spearmanr(game_data['human_sender'],
                                              game_data['machine_receiver'])
        sender_human_corr = stats.spearmanr(game_data['human_sender'],
                                            game_data['human_receiver'])
        machine_human_corr = stats.spearmanr(game_data['machine_receiver'],
                                             game_data['human_receiver'])

        results.append({
            'game': game,
            'sender_machine_correlation': sender_machine_corr.correlation,
            'sender_machine_pvalue': sender_machine_corr.pvalue,
            'sender_human_correlation': sender_human_corr.correlation,
            'sender_human_pvalue': sender_human_corr.pvalue,
            'machine_human_correlation': machine_human_corr.correlation,
            'machine_human_pvalue': machine_human_corr.pvalue
        })

    return pd.DataFrame(results)


def aggregate_analysis(df):
    """Analyze correlations using standardized scores across all games."""
    results = {}

    # Calculate correlations using standardized scores
    sender_machine_corr = stats.spearmanr(df['human_sender_std'],
                                          df['machine_receiver_std'])
    sender_human_corr = stats.spearmanr(df['human_sender_std'],
                                        df['human_receiver_std'])
    machine_human_corr = stats.spearmanr(df['machine_receiver_std'],
                                         df['human_receiver_std'])

    results['aggregate'] = {
        'sender_machine_correlation': sender_machine_corr.correlation,
        'sender_machine_pvalue': sender_machine_corr.pvalue,
        'sender_human_correlation': sender_human_corr.correlation,
        'sender_human_pvalue': sender_human_corr.pvalue,
        'machine_human_correlation': machine_human_corr.correlation,
        'machine_human_pvalue': machine_human_corr.pvalue
    }

    return results


def plot_correlations(df, standardized=True):
    """Create correlation plots using either raw or standardized scores."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    score_type = '_std' if standardized else ''

    # Human Sender vs Machine Receiver
    sns.scatterplot(data=df,
                    x=f'human_sender{score_type}',
                    y=f'machine_receiver{score_type}',
                    hue='game', ax=axes[0, 0])
    axes[0, 0].set_title('Human Sender vs Machine Receiver')

    # Human Sender vs Human Receiver
    sns.scatterplot(data=df,
                    x=f'human_sender{score_type}',
                    y=f'human_receiver{score_type}',
                    hue='game', ax=axes[0, 1])
    axes[0, 1].set_title('Human Sender vs Human Receiver')

    # Machine Receiver vs Human Receiver
    sns.scatterplot(data=df,
                    x=f'machine_receiver{score_type}',
                    y=f'human_receiver{score_type}',
                    hue='game', ax=axes[1, 0])
    axes[1, 0].set_title('Machine Receiver vs Human Receiver')

    # Correlation heatmap
    corr_matrix = df[[f'human_sender{score_type}',
                      f'machine_receiver{score_type}',
                      f'human_receiver{score_type}']].corr()
    sns.heatmap(corr_matrix, annot=True, ax=axes[1, 1])
    axes[1, 1].set_title('Correlation Matrix')

    plt.tight_layout()
    return fig


def main():
    # Load and preprocess data
    path = "/home/cedric/Downloads/data.json"
    df = load_and_preprocess_data(path)

    # Standardize scores
    df = standardize_scores(df)

    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_columns', None)

    # When printing results:
    print("\nGame-by-game correlation analysis:")
    game_results = game_by_game_analysis(df)
    print(game_results.round(3))  # Rounds to 3 decimal places

    print("\nAggregate correlation analysis:")
    agg_results = aggregate_analysis(df)
    print(pd.DataFrame(agg_results).T.round(3))

    # Create plots
    fig1 = plot_correlations(df, standardized=False)
    fig2 = plot_correlations(df, standardized=True)

    plt.show()


if __name__ == "__main__":
    main()