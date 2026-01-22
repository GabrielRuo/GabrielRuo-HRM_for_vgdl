import pickle
import numpy as np
import os

path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/machine_human_feedback/"

games = os.listdir(path)

important_keys = dict(aliens=dict(keys=[('avatar', 'bomb'), ('avatar', 'alien'), ('alien', 'sam')],
                                  win=['alien'], lose=[]),
                      avoidGeorge=dict(keys=[('annoyed', 'cigarette'), ('annoyed', 'puppy'), ('quiet', 'george'), ('avatar', 'george')],
                                       win=[], lose=['quiet']),
                      beesAndBirds=dict(keys=[('avatar', 'bee'), ('avatar', 'obstacle'), ('goal', 'avatar')],
                                        win=['goal'], lose=[]),
                      pushBoulders=dict(keys=[('goal', 'avatar'), 'box1', ('goal', 'box1'), ('avatar', 'poison1'), ('avatar', 'poison2'), ('box2', 'avatar')],
                                       win=['goal'], lose=[]),
                      relational=dict(keys=[('fire', 'probe'), ('avatar', 'poison'), ('probe', 'fire'), 'box', 'probe',
                                            ('converter1', 'avatar'), ('converter3','avatar'), ('box', 'converter2')],
                                      win=['probe'], lose=[]),
                      portals=dict(keys=['entry1', 'entry2', ('avatar', 'sitting'), ('avatar', 'vertical'), ('avatar', 'horizontal'), ('goal', 'avatar')],
                                   win=['goal'], lose=[]),
                      plaqueAttack=dict(keys=[('deadMolarInf', 'avatar'), ('deadMolarSup', 'avatar'), ('fullMolarInf', 'hotdog'), ('fullMolarSup', 'burger'),
                                              ('hotdog', 'fluor'), ('burger', 'fluor')],
                                        win=['hotdog', 'burger'], lose=['fullMolarInf', 'fullMolarSup']),
                      jaws=dict(keys=[('avatar', 'shark'), ('avatar', 'piranha'), ('avatar', 'whale')],
                                win=[], lose=[]),
                      missile_command=dict(keys=[('city', 'incoming_fast'), ('city', 'incoming_slow'), ('incoming_fast', 'explosion'), ('incoming_slow', 'explosion')],
                                           win=['incoming_fast', 'incoming_slow'], lose=['city']),
                      preconditions=dict(keys=[('avatar', 'poison'), ('goal', 'avatar'), ('poison', 'avatar')],
                                         win=['goal'], lose=[]))

for game in games:
    if 'pkl' in game:
        continue
    print(f'\n\n----------\n\nGAME {game}')
    game_path = path + game + '/'
    seeds = sorted(os.listdir(game_path))
    game_keys = important_keys[game]
    for seed in seeds:
        print(f'\n\nSEED {seed}')
        description_path = f"/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/descriptions/human_individual/{game}_{seed}.txt"
        with open(description_path, 'r') as f:
            description = f.read()
        print('\nDESCRIPTION:\n', description)
        pickle_path = game_path + seed + "/prior_data.pkl"
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)

        tests = dict()

        for key, key_data in data.items():
            if key in ['win', 'lose']:
                keys_here = game_keys[key]
                for name, value in key_data.items():
                    options = ['yes', 'no']
                    key_to_store = key + '_' + name
                    probs = [value[1], 1 - value[1]]
                    confidence = value[-1]
                    if confidence is not None:
                        if name in keys_here or (confidence > 0.5 and np.argmax(probs) == 0):
                            print('\n')
                            if name in keys_here:
                                print('expected key', key + '_' + name)
                            else:
                                print('other confident judgement', key + '_' + name)

                            best_idx = np.argmax(probs)
                            best_str = f'{options[best_idx]} with prob {np.max(probs):.2f}'
                            if confidence > 0.5:
                                print(f'SURE (conf={confidence:.2f}) of {best_str}')
                            else:
                                print(f'??? (conf={confidence:.2f})')
                            # print('probs:', ', '.join([f"{name}: {loglike:.2f}" for name, loglike in zip(options, probs)]))
            elif isinstance(key, str) or isinstance(key, tuple):
                probs = []
                options = []
                confidence = None
                for name, value in key_data.items():
                    confidence = value[-1]
                    probs.append(value[1])
                    options.append(name)
                if confidence is not None:
                    best_idx = np.argmax(probs)
                    if key in game_keys['keys'] or (confidence > 0.5 and confidence < 1 and options[best_idx] != 'noInteraction'):
                        print('\n')
                        if key in game_keys['keys']:
                            print('expected key', key)
                        else:
                            print('other confident judgement', key)
                        best_str = f'{options[best_idx]} with prob {np.max(probs):.2f}'
                        if confidence > 0.5:
                            print(f'SURE (conf={confidence:.2f}) of {best_str}')
                        else:
                            print(f'??? (conf={confidence:.2f})')
                        print('probs:', ', '.join([f"{name}: {loglike:.2f}" for name, loglike in zip(options, probs)]))
            else: raise NotImplementedError


