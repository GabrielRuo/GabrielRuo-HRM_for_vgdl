import os
import pickle
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from src.utils import COLOR_DICT
import shutil
import json
import json

data_path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data/inference_data/"

# condition = "human_no_msg_video"
# path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/subject_and_seed_no_feedback.json"
# with open(path, 'r') as f:
#     subject_mapping = json.load(f)

# condition = "human_human_msg_video"
# path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/subject_and_seed_human_feedback.json"
# with open(path, 'r') as f:
#     subject_mapping = json.load(f)

conditions = ["human_human_feedback_video", "machine_human_feedback"]
path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/subject_and_seed_human_feedback.json"
with open(path, 'r') as f:
    subject_mapping = json.load(f)

games = [
    "relational",  # ok
    "beesAndBirds",  # ok
    "avoidGeorge",  # ok
    "preconditions",  # ok
    "jaws",
    "aliens",
    "portals",  # ok
    "pushBoulders",
    "plaqueAttack",   # ok
    "missile_command",
]

action_dict = {'37': 2, '38': 0, '39': 3, '40': 1, '32': 5}

avatar_int_to_dir = {0: 'UP',
                     1: 'DOWN',
                     2: 'LEFT',
                     3: 'RIGHT',
                     4: 'NOOP',
                     5: 'SHOOT'}


stop = 1
def extract_states(path):
    # extract states organized in a lives list of episodes, each episode being a list of states
    data_path = path + 'dumps/interaction_data/'
    files = os.listdir(data_path)
    states = dict()
    with open(path + 'params.json', 'r') as f:
        params = json.load(f)

    for f in files:
        gen = int(f.split('generation_')[1].split('_')[0])
        life = int(f.split('life_')[1].split('_')[0])
        total_life = params['exp_params']['n_lives_per_gen'] * gen + life
        with open(data_path + f, 'rb') as f:
            data = pickle.load(f)

        # new life
        states[total_life] = dict()
        for i_ep, episode in enumerate(data['traj_episode']):
            states[total_life][i_ep] = episode
    return states

def extract_human_states(game, path):
    # path = "/home/cedric/Documents/Research/Scratch/infer-vgdl/data/inference_data/individual_human_video/preconditions/f0fad3fa45.json"

    game_timeouts = dict(portals=1000, relational=350, plaqueAttack=1200, missile_command=400, preconditions=500, beesAndBirds=1000, aliens=1300, avoidGeorge=510, pushBoulders=500, jaws=510)
    #TODO: read several episodes, change key to n_episodes and not level, extract subject number
    with open(path, 'r') as f:
        data = json.load(f)

    timeout = game_timeouts[game]
    game_info_path = '/'.join(path.split('/')[:-2]) + '/'
    with open(game_info_path + f'game_info_{game}.json', 'r') as f:
        game_info = json.load(f)
    states = dict()

    for i_level, level in enumerate(data):
        total_life = level['life'] - 1
        if total_life not in states.keys():
            states[total_life] = dict()
        lvl = level['level']
        lvl_format = game_info['formats'][lvl]
        colors = game_info['colors']
        lvl_walls = game_info['walls_pos'][lvl]
        lvl_avatar_pos = game_info['avatar_pos'][lvl]

        episode = dict(reward=[], won=[], done=[], lose=[], state=[], lvl=[], reset=[], action=[], step=[])
        max_y, max_x = -np.inf, -np.inf
        counts = []
        for i_state, state in enumerate(level['states']):
            counts.append({'medicine': 0, 'poison': 0})
            for obj_name, objs in state['objects'].items():
                for obj_id, obj in objs.items():
                    if obj['key'] in ['medicine', 'poison']:
                        counts[-1][obj['key']] += 1
                    if obj['key'] == 'avatar' and i_state == 0:
                        avatar_x, avatar_y = obj['x'], obj['y']
                    x, y = obj['x'], obj['y']
                    if y > max_y:
                        max_y = x
                    if x > max_x:
                        max_x = x
        factor_x = avatar_x / lvl_avatar_pos[0]
        factor_y = avatar_y / lvl_avatar_pos[1]
        assert factor_y == factor_x
        factor = factor_x
        # print('new ep')
        medicine_tracker = [0]
        for i_state, state in enumerate(level['states']):
            if i_state == len(level['states']) - 1:
                break
            if i_state == 0:
                reward = state['score']
            else:
                reward = level['states'][i_state]['score'] - level['states'][i_state-1]['score']
            done = level['states'][i_state + 1]['ended']
            win = level['states'][i_state + 1]['win'] if level['states'][i_state + 1]['win'] else False
            if done and i_state == timeout and not win:
                lose = False
            elif done and not win:
                lose = True
            else:
                lose = False
            state_map = [[[] for _ in range(lvl_format[1])] for _ in range(lvl_format[0])]
            for i_w, wall_pos in enumerate(lvl_walls):
                x, y = wall_pos
                state_map[x][y].append(dict(pos=wall_pos, color=colors['wall'], name='wall', obj_id=f'wall.{i_w}', resources={}, resources_max={}))
            avatar_found = False
            quiet_found = False
            for obj_name, objs in state['objects'].items():
                for obj_id, obj in objs.items():
                    if obj['key'] != 'floor':
                        x, y = obj['x'] / factor, obj['y'] / factor
                        if obj_name == 'avatar':
                            avatar_found = True
                            obj_id = 'avatar.1'
                            avatar_pos = (x, y)
                            # print(f'avatar pos: {avatar_pos}')
                            # print(obj['resources']['medicine'])
                        else:
                            obj_id = f"{obj_name}.{obj['ID']}"
                        if obj_name == 'quiet':
                            quiet_found = True

                        if 'preconditions' in game:
                            resources_max = {'medicine': 4}
                            if obj_name == 'avatar':
                                medicine = medicine_tracker[-1]
                                if i_state > 0:
                                    if counts[i_state]['medicine'] < counts[i_state-1]['medicine']:
                                        medicine += 1
                                    if counts[i_state]['poison'] < counts[i_state - 1]['poison']:
                                        medicine -= 1
                                res = {'medicine': medicine}
                                # if medicine != medicine_tracker[-1]:
                                #     print('resource change', medicine)
                                medicine_tracker.append(medicine)
                            else:
                                res = {}
                        else:
                            res = {}
                            resources_max = {}
                        state_map[int(np.floor(x))][int(np.floor(y))].append(dict(pos=(x, y), color=colors[obj['key']], name=obj['key'], obj_id=obj_id, resources=res, resources_max=resources_max))
            action = 4
            if i_state == 0:
                acts = []
            else:
                acts = level['states'][i_state - 1]['actions']
            if len(acts) > 0:
                # if len(acts) > 1:
                #     print(acts, avatar_pos)
                for act in ['39', '37', '38', '40', '32']:
                    if act in acts:
                        action = action_dict[act]
                        break
            if i_state == 0:
                done, win, lose, reward, action = [None] * 5
            episode['reward'].append(reward)

            episode['done'].append(done)
            episode['won'].append(win)
            episode['lose'].append(lose)
            episode['action'].append(action)
            # if action is not None and action < 4:
            #     print(i_state, avatar_int_to_dir[action])
            episode['state'].append(state_map)
            episode['lvl'].append(lvl)
            episode['step'].append(i_state)
            episode['reset'].append(i_state == 0)

        # for i_act, act in enumerate(episode['action']):
        #     if act is not None and act < 4:
        #         print(i_act, avatar_int_to_dir[act])
        states[total_life][lvl] = episode

    all_transitions = []
    for life in sorted(states.keys()):
        for lvl in sorted(states[life].keys()):
            data = states[life][lvl]
            for i_step in range(len(data['reward'])):
                datapoint = dict(zip(data.keys(), [data[k][i_step] for k in data.keys()]))
                all_transitions.append(datapoint)

    with open(path.replace('.json', 'traj.pkl'), 'wb') as f:
        pickle.dump(all_transitions, f)

    return states

counts_per_event = dict()

def analyze_traj(game, states):

    lives = sorted(states.keys())

    whens = dict()
    total_step = 0
    total_episode = 0
    level_played = []
    for life in lives:
        life_step = 0
        episodes = states[life]
        i_eps = sorted(episodes.keys())
        for i_ep in i_eps:
            episode = episodes[i_ep]
            level = episode['lvl'][0]
            if level not in level_played:
                level_step = 0
                level_episode = 0
            total_episode += 1
            level_episode += 1
            level_played.append(level)
            for episode_step in episode['step'][:-1]:
                total_step += 1
                level_step += 1
                life_step += 1
                prev_state = episode['state'][episode_step]
                next_state = episode['state'][episode_step + 1]
                reward = episode['reward'][episode_step]
                done = episode['done'][episode_step]
                win = episode['won'][episode_step]
                loss = episode['lose'][episode_step]
                action = episode['action'][episode_step]
                # prev_obj_count = episode['count_objs'][step]
                # next_obj_count = episode['count_objs'][step + 1]

                inputs = episode_step, prev_state, next_state, reward, action, done, win, loss#

                for analysis_func in analysis_funcs:
                    if game in analysis_func.__name__:
                        found = analysis_func(inputs)
                        event = analysis_func.__name__
                        if event not in whens.keys():
                            whens[event] = []
                        if event not in counts_per_event.keys():
                            counts_per_event[event] = 0
                        if found:
                            counts_per_event[event] += 1
                            whens[event].append((life+1, level_episode, level_step, life_step, total_episode, total_step, episode_step, level))
    return dict(level_played=level_played, whens=whens)




## avoid
def avoidGeorge_touch_quiet(inputs):
    touch = touch_x(inputs, 'avatar', 'quiet')

    return touch

def avoidGeorge_touch_annoyed(inputs):
    return touch_x(inputs, 'avatar', 'annoyed')

def avoidGeorge_touch_george(inputs):
    return die_x(inputs, 'avatar')

def avoidGeorge_shoot_kennel(inputs):
    return transform_xy(inputs, 'kennel', 'puppy')

def avoidGeorge_shoot_annoyed(inputs):
    return transform_xy(inputs, 'annoyed', 'quiet')

def avoidGeorge_shoot_quiet(inputs):
    return touch_x(inputs, 'cigarette', 'quiet')

## bees
def beesAndBirds_killed_obstacle(inputs):
    return kill_xy(inputs, "avatar", 'obstacle', radius=2)

def beesAndBirds_killed_bees(inputs):
    killed = kill_xy(inputs, "avatar", 'bee', radius=2)
    return killed

def beesAndBirds_kills_distractor(inputs):
    return die_x(inputs, "distractor")

# precond
def preconditions_killed_poison(inputs):
    return kill_xy(inputs, "avatar", 'poison', radius=2)

def preconditions_kills_box(inputs):
    return die_x(inputs, "box")

def preconditions_collects_medicine(inputs):
    return die_x(inputs, "medicine")

#push
def pushBoulders_killed_poison2(inputs):
    return kill_xy(inputs, "avatar", 'poison2', radius=2)

def pushBoulders_killed_poison1(inputs):
    return kill_xy(inputs, "avatar", 'poison1', radius=2)

def pushBoulders_pushes_box1(inputs):
    return move_x(inputs, "box1")

def pushBoulders_touch_box2(inputs):
    return kill_xy(inputs, "box2", 'avatar')

#portals
def portals_killed_sitting(inputs):
    return kill_xy(inputs, "avatar", 'sitting', radius=2)

def portals_killed_vertical(inputs):
    return kill_xy(inputs, "avatar", 'vertical', radius=2)

def portals_killed_horizontal(inputs):
    return kill_xy(inputs, "avatar", 'horizontal', radius=2)

def portals_touch_exits(inputs):
    return touch_x(inputs, "avatar", 'exit1') or touch_x(inputs, "avatar", 'exit2')

def portals_teleports(inputs):
    return move_x(inputs, "avatar", large=True)

# relational
def relational_killed_poison(inputs):
    return kill_xy(inputs, "avatar", 'poison', radius=2)

def relational_converts_converter1_fire(inputs):
    return transform_xy(inputs, "converter1", 'fire')

def relational_converts_converter2_fire(inputs):
    trans = die_x(inputs, "converter2")
    return trans

def relational_converts_converter3_box(inputs):
    trans = transform_xy(inputs, "converter3", 'box')

    return trans

# missile
def missile_command_touch_city(inputs):
    return touch_x(inputs, "avatar", 'city')

def missile_command_touch_incoming_slow(inputs):
    return touch_x(inputs, "avatar", 'incoming_slow')

def missile_command_touch_incoming_fast(inputs):
    return touch_x(inputs, "avatar", 'incoming_fast')

def missile_command_kills_incoming_slow(inputs):
    return die_x(inputs, "incoming_slow")

def missile_command_kills_incoming_fast(inputs):
    return die_x(inputs, "incoming_fast")

# jaws
def jaws_killed_shark(inputs):
    return kill_xy(inputs, "avatar", 'shark', radius=2)

def jaws_killed_whale(inputs):
    return kill_xy(inputs, "avatar", 'whale', radius=2)

def jaws_killed_piranha(inputs):
    return kill_xy(inputs, "avatar", 'piranha', radius=2)

# plaque
def plaqueAttack_converts_deadMolarInf(inputs):
    return transform_xy(inputs, "deadMolarInf", 'fullMolarInf')

def plaqueAttack_converts_deadMolarSup(inputs):
    return transform_xy(inputs, "deadMolarSup", 'fullMolarSup')

def plaqueAttack_shoots_hotdog(inputs):
    return kill_xy(inputs, "hotdog", "fluor", use_prev=True, radius=2)

def plaqueAttack_shoots_burger(inputs):
    return kill_xy(inputs, "burger", "fluor", use_prev=True, radius=2)

# aliens
def aliens_killed_bomb(inputs):
    return kill_xy(inputs, "avatar", 'bomb', radius=2)

def aliens_shoots_alien(inputs):
    return kill_xy(inputs, "alien", 'sam', radius=2)

def aliens_shoots_portal(inputs):
    return touch_x(inputs, "portalSlow", 'sam')


analysis_funcs = [avoidGeorge_touch_quiet, avoidGeorge_touch_annoyed, avoidGeorge_touch_george, avoidGeorge_shoot_annoyed, avoidGeorge_shoot_kennel, avoidGeorge_shoot_quiet,
                  beesAndBirds_killed_bees, beesAndBirds_killed_obstacle, beesAndBirds_kills_distractor,
                  preconditions_killed_poison, preconditions_kills_box, preconditions_collects_medicine,
                  pushBoulders_killed_poison1, pushBoulders_killed_poison2, pushBoulders_pushes_box1, pushBoulders_touch_box2,
                  portals_killed_sitting, portals_killed_horizontal, portals_killed_vertical, portals_touch_exits, portals_teleports,
                  relational_killed_poison, relational_converts_converter1_fire, relational_converts_converter2_fire, relational_converts_converter3_box,
                  jaws_killed_shark, jaws_killed_piranha, jaws_killed_whale,
                  missile_command_kills_incoming_slow, missile_command_kills_incoming_fast, missile_command_touch_incoming_slow, missile_command_touch_incoming_fast, missile_command_touch_city,
                  plaqueAttack_shoots_burger, plaqueAttack_shoots_hotdog, plaqueAttack_converts_deadMolarInf, plaqueAttack_converts_deadMolarSup,
                  aliens_shoots_alien, aliens_shoots_portal, aliens_killed_bomb
                  ]

# helper functions

def touch(obj1, obj2, radius=1):
    if radius == 1 and (np.abs(obj1['pos'][0] - obj2['pos'][0]) < 1 and np.abs(obj1['pos'][1] - obj2['pos'][1]) < 1):
        return True
    elif radius == 2 and ((np.abs(obj1['pos'][0] - obj2['pos'][0]) < 1 and np.abs(obj1['pos'][1] - obj2['pos'][1]) < 2) or (np.abs(obj1['pos'][0] - obj2['pos'][0]) < 2 and np.abs(obj1['pos'][1] - obj2['pos'][1]) < 1)):
        return True
    elif radius not in [1, 2]:
        assert False
    else:
        return False


def find_obj(state, name):
    objs = []
    for col in state:
        for cell in col:
            for obj in cell:
                if obj['name'] == name:
                    objs.append(obj)
    return objs

def find_nearest(state, obj, obj_name):
    pos = np.array(obj['pos'])
    min_dist = np.inf
    nearest = None
    for col in state:
        for cell in col:
            for obj in cell:
                if obj['name'] == obj_name:
                    dist = np.linalg.norm(pos - np.array(obj['pos']))
                    if dist < min_dist:
                        nearest = obj
    return nearest, min_dist


def find_obj_id(state, obj_id):
    for col in state:
        for cell in col:
            for obj in cell:
                if obj['obj_id'] == obj_id:
                    return obj
    return None


def touch_x(inputs, obj_name1, obj_name2):
    step, prev_state, next_state, reward, action, done, win, loss = inputs
    objs = find_obj(next_state, obj_name1)
    for obj in objs:
        nearest, dist = find_nearest(next_state, obj, obj_name2)
        if nearest is not None and touch(obj, nearest):
            return True
    return False

def move_x(inputs, obj_name1, large=False):
    step, prev_state, next_state, reward, action, done, win, loss = inputs
    prev_objs = find_obj(prev_state, obj_name1)
    next_objs = find_obj(next_state, obj_name1)
    for prev_obj in prev_objs:
        for next_obj in next_objs:
            if prev_obj['obj_id'] == next_obj['obj_id']:
                if large and np.linalg.norm(np.array(prev_obj['pos']) - np.array(next_obj['pos'])) > 1:
                    return True
                if not large and prev_obj['pos'] != next_obj['pos']:
                    return True
    return False

def transform_xy(inputs, obj_name1, obj_name2):
    step, prev_state, next_state, reward, action, done, win, loss = inputs
    prev_objs = find_obj(prev_state, obj_name1)
    next_objs = find_obj(next_state, obj_name1)
    next_objs_ids = [obj['obj_id'] for obj in next_objs]
    dead_objs = []
    for obj in prev_objs:
        if obj['obj_id'] not in next_objs_ids:
            dead_objs.append(obj)

    if len(dead_objs) > 0:
        prev_objs = find_obj(prev_state, obj_name2)
        next_objs = find_obj(next_state, obj_name2)
        prev_objs_ids = [obj['obj_id'] for obj in prev_objs]
        for obj in next_objs:
            if obj['obj_id'] not in prev_objs_ids:
                if any([touch(obj, dead_obj) for dead_obj in dead_objs]):
                    return True
    return False


def kill_xy(inputs, obj_name1, obj_name2, use_prev=False, radius=1):
    step, prev_state, next_state, reward, action, done, win, loss = inputs
    prev_objs = find_obj(prev_state, obj_name1)
    next_objs = find_obj(next_state, obj_name1)
    next_objs_ids = [obj['obj_id'] for obj in next_objs]
    dead_objs = []
    for obj in prev_objs:
        if obj['obj_id'] not in next_objs_ids:
            dead_objs.append(obj)

    if use_prev:
        candidate_killers = find_obj(prev_state, obj_name2)
    else:
        candidate_killers = find_obj(next_state, obj_name2)
    for dead_obj in dead_objs:
        if any([touch(killer_obj, dead_obj, radius) for killer_obj in candidate_killers]):
            return True
    return False


def die_x(inputs, obj_name1):
    step, prev_state, next_state, reward, action, done, win, loss = inputs
    prev_objs = find_obj(prev_state, obj_name1)
    next_objs = find_obj(next_state, obj_name1)
    next_objs_ids = [obj['obj_id'] for obj in next_objs]
    for obj in prev_objs:
        if obj['obj_id'] not in next_objs_ids:
            return True
    return False

if __name__ == '__main__':
    import pickle



    for cond in conditions:
        print(cond)
        save_path = f"/home/cedric/Documents/Research/Scratch/infer-vgdl/results/traj_analysis/{cond}.pkl"
        if os.path.exists(save_path):
            with open(save_path, 'rb') as f:
                results = pickle.load(f)
        else:
            results = dict()

        if 'video' in cond:
            paths = []
            for game in games:
                files = os.listdir(data_path + cond + '/' + game)
                files = [f for f in files if 'json' in f]
                for f in files:
                    paths.append(data_path + cond + '/' + game + '/' + f)
        else:
            seeds = list(range(20))
            paths = [data_path + cond + '/' + game + '/' + str(seed) + '/' for game in games for seed in seeds]
            paths = [p for p in paths if os.path.exists(p)]


        for i_path, path in enumerate(paths):
            if path[-5:] == ".json":
                stuff = path.split('/')
                game = stuff[-2]
                seed = stuff[-1][:-5]
                if seed in subject_mapping[game]['subject2seed'].keys():
                    seed_path = '/'.join(path.split('/')[:-1]) + f'/{seed}/'
                    os.makedirs(seed_path, exist_ok=True)
                else: continue
            else:
                condition, game, seed = path.split('/')[-4:-1]
            if game not in results.keys():
                results[game] = dict()
            if seed in results[game].keys():
                continue
            else:
                print(f'Analyzing traj for {game}, subject {seed}')
                if path[-5:] == ".json":
                    states = extract_human_states(game, path)
                else:
                    states = extract_states(path)

            results[game][seed] = analyze_traj(game, states)
            if i_path % 10 == 0:
                with open(save_path, 'wb') as f:
                    pickle.dump(results, f)
        with open(save_path, 'wb') as f:
            pickle.dump(results, f)

