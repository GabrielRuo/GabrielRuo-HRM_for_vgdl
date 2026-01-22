import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from src.game.game import Game


games = [
    "JRNL_avoidGeorge",  # ok
    "JRNL_beesAndBirds",  # ok
    "JRNL_preconditions",  # ok
    "JRNL_portals",  # ok
    "JRNL_pushBoulders",
    "JRNL_relational",  # ok
    "JRNL_plaqueAttack",  # ok
]

def get_avatar_killers(rules):
    killers = []
    for key, line in rules.vgdl_lines.dict.items():
        if key[0] == 'avatar' and line.type in ['killSprite', 'transformTo', 'killIfHasLess']:
            killers.append(key[1])
    return set(killers)

def get_win(rules):
    return set(rules.terminations['win'])

def get_lose(rules):
    return set(rules.terminations['lose'])

def get_important_ints(rules):
    important_ints = []
    for key, line in rules.vgdl_lines.dict.items():
        if line.type in ['killSprite', 'transformTo', 'killIfHasLess', 'bounceForward'] and key[0] != 'avatar':
            if line.type == 'transformTo':
                param = line.params['stype']
            else:
                param = None
            important_ints.append((key[0], key[1], line.type, param))
    return set(important_ints)

def get_precision(set_ref, set_predicted):
    if len(set_predicted) == 0:
        return 1
    else:
        n_predicted_well = len(set_predicted) - len(set_predicted - set_ref)
        return n_predicted_well / len(set_predicted)

def get_coverage(set_ref, set_predicted):
    if len(set_ref) == 0:
        return 1
    else:
        return len(set(set_ref).intersection(set(set_predicted))) / len(set_ref)


def plot_stuff(game):
    path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/from_plafrim/corr_lang_70b/"
    game_path = path + game + "/0/"
    data_path = game_path + "likelihood_data.pkl"

    with open(data_path, 'rb') as f:
        data = pickle.load(f)


    true_killers = get_avatar_killers(data['rules'][0])
    true_win = get_win(data['rules'][0])
    true_lose = get_lose(data['rules'][0])
    true_important_ints = get_important_ints(data['rules'][0])


    language = []
    interaction = []
    rules = []
    hashes = []
    killer_precision = []
    win_precision = []
    lose_precision = []
    important_ints_precision = []
    killer_coverage = []
    win_coverage = []
    lose_coverage = []
    important_ints_coverage = []
    for i in range(len(data['language'])):
        if data['hash'][i] not in hashes:
            hashes.append(data['hash'][i])
            language.append(data['language'][i])
            interaction.append(data['interaction'][i])
            rules.append(data['rules'][i])
            killers = get_avatar_killers(rules[-1])
            wins = get_win(rules[-1])
            lose = get_lose(rules[-1])
            important_ints = get_important_ints(rules[-1])
            killer_precision.append(get_precision(true_killers, killers))
            win_precision.append(get_precision(true_win, wins))
            lose_precision.append(get_precision(true_lose, lose))
            important_ints_precision.append(get_precision(true_important_ints, important_ints))
            killer_coverage.append(get_coverage(true_killers, killers))
            win_coverage.append(get_coverage(true_win, wins))
            lose_coverage.append(get_coverage(true_lose, lose))
            important_ints_coverage.append(get_coverage(true_important_ints, important_ints))

    plt.figure()
    os.makedirs(path + 'plots/' + game, exist_ok=True)
    plt.scatter(language[1:], killer_coverage[1:])
    plt.scatter([language[0]], killer_coverage[0], color='r')
    plt.savefig(path + 'plots/' + game + '/killer_coverage_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], win_coverage[1:])
    plt.scatter([language[0]], win_coverage[0], color='r')
    plt.savefig(path + 'plots/' + game + '/win_coverage_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], lose_coverage[1:])
    plt.scatter([language[0]], lose_coverage[0], color='r')
    plt.savefig(path + 'plots/' + game + '/lose_coverage_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], important_ints_coverage[1:])
    plt.scatter([language[0]], important_ints_coverage[0], color='r')
    plt.savefig(path + 'plots/' + game + '/important_ints_coverage_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], killer_precision[1:])
    plt.scatter([language[0]], killer_precision[0], color='r')
    plt.savefig(path + 'plots/' + game + '/killer_precision_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], win_precision[1:])
    plt.scatter([language[0]], win_precision[0], color='r')
    plt.savefig(path + 'plots/' + game + '/win_precision_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], lose_precision[1:])
    plt.scatter([language[0]], lose_precision[0], color='r')
    plt.savefig(path + 'plots/' + game + '/lose_precision_f_langlike.png')

    plt.figure()
    plt.scatter(language[1:], important_ints_precision[1:])
    plt.scatter([language[0]], important_ints_precision[0], color='r')
    plt.savefig(path + 'plots/' + game + '/important_ints_precision_f_langlike.png')

    best_lang_like = np.flip(np.argsort(language))
    best_int_like = np.flip(np.argsort(interaction))


    for i in best_int_like[:5]:
        print('GROUND TRUTH' if i==0 else "")
        print(language[i])
        print(interaction[i])
        print(rules[i].prompt)

if __name__ == '__main__':
    for game in games:
        print(game)
        try:
            plot_stuff(game)
        except:
            pass

