import os
import json
from shutil import copy
import matplotlib.pyplot as plt
import numpy as np

video_path = "/home/cedric/Documents/Research/Scratch/infer-vgdl/data/inference_data/human_chains_video/"
output_path = "/home/cedric/Documents/Research/Scratch/infer-vgdl/results/human_chains/"
json_path = "/home/cedric/Documents/Research/Scratch/infer-vgdl/data/inference_data/human_chains.json"

with open(json_path, 'r') as f:
    data = json.load(f)

results = dict()
for game, game_data in data.items():
    print(game)
    if 'tutorial' in game:
        continue
    results[game] = dict()
    output_game_path = output_path + game + '/'
    os.makedirs(output_game_path, exist_ok=True)
    for datapoint in game_data:
        subj_id = datapoint['subject']
        chain_id = datapoint['description_received_seed']
        generation = datapoint['generation']
        if chain_id not in results[game].keys():
            results[game][chain_id] = [None] * 10
        if results[game][chain_id][generation] is None:

            vid_path = f"{video_path}{game}/{subj_id}/game_replay_{subj_id}.mp4"
            assert os.path.exists(vid_path)
            results[game][chain_id][generation] = dict(subject_id=subj_id, level_solved=[None, None], chain_id=chain_id, generation=generation,
                                          description=datapoint['description_received'], description_rating=datapoint['description_received_rating'], vid_path=vid_path)
        else:
            assert datapoint['description_received_seed'] == results[game][chain_id][generation]['chain_id']
            assert datapoint['generation'] == results[game][chain_id][generation]['generation']
            assert datapoint['description_received'] == results[game][chain_id][generation]['description']

        lvl_solved = datapoint['level'] + int(datapoint['won'])
        life = datapoint['life'] - 1
        if results[game][chain_id][generation]['level_solved'][life] is None or lvl_solved > results[game][chain_id][generation]['level_solved'][life]:
            results[game][chain_id][generation]['level_solved'][life] = lvl_solved

    messages_quality = []
    for chain_id, chain_data in results[game].items():
        print(f'  chain {chain_id}')
        output_chain_path = output_game_path + str(chain_id) + '/'
        os.makedirs(output_chain_path, exist_ok=True)
        messages_quality.append([])
        msg_str = ""
        x, y, y_pre, score = [], [], [], []
        for generation, subj_data in enumerate(chain_data):
            if subj_data is None:
                new_descr = f"\n\n--------------------\n Generation {generation + 1}, SUBJECT MISSING\n"
                messages_quality[-1].append(np.nan)
            else:
                description = subj_data['description'].replace('\n\n', '\n').strip()
                lvls = subj_data['level_solved']
                if lvls[-1] is None:
                    assert lvls[0] == 4
                    lvls[-1] = 4
                new_descr = f"\n\n--------------------\n Generation {generation + 1}, Subject {subj_data['subject_id']}, levels {lvls}, description rating {subj_data['description_rating']}\n\n{description}\n"
                dest_vid_path = output_chain_path + f'generation_{generation+1}_subj_{subj_data["subject_id"]}_LVL_{lvls[1]}.mp4'
                copy(subj_data['vid_path'], dest_vid_path)
                x += [generation + 1]
                y += [lvls[-1]]
                y_pre += [lvls[0]]
                if subj_data['description_rating'] == -1:
                    score.append(np.nan)
                else:
                    score.append(subj_data['description_rating'] / 100 * 4)
                messages_quality[-1].append(subj_data['description_rating'])
            msg_str += new_descr

        plt.figure(figsize=(7, 4))
        plt.plot(x, y, linewidth=4)
        plt.scatter(x, y_pre, marker='x', color='k', zorder=3, s=100)
        plt.scatter(x, score, marker='+', color='r', zorder=3, s=100)
        plt.xticks(range(1, max(x)+1))
        plt.yticks(range(5))
        plt.xlabel('generations')
        plt.ylabel('levels solved')
        plt.savefig(output_chain_path + 'plot.png', dpi=200)
        plt.close('all')

        with open(output_chain_path + 'all_messages.txt', 'w') as f:
            f.write(msg_str)
        stop = 1
    plt.figure(figsize=(7, 4))
    msg_quality = np.array(messages_quality).mean(axis=0)[1:]
    msg_std = np.array(messages_quality).std(axis=0)[1:]
    plt.plot(range(1, len(msg_quality) + 1), msg_quality, linewidth=4)
    plt.fill_between(range(1, len(msg_quality) + 1), msg_quality - msg_std, msg_quality + msg_std, alpha=0.3)
    plt.yticks([0, 25, 50, 75, 100])
    plt.xticks(range(1, len(msg_quality) + 1))
    plt.xlabel('generations')
    plt.ylabel('msg quality')
    plt.savefig(output_path + f'{game}_msg_quality.png', dpi=200)
    plt.close('all')




    stop = 1

