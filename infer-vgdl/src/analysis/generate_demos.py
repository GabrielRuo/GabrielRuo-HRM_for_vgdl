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

# condition = "human_chains_video"
# path = "/mnt/e85692fd-9cbc-4a8d-b5c5-9252bd9a34fd/Research/Scratch/infer-vgdl/data_input/subject_and_seed_machine_feedback.json"
# with open(path, 'r') as f:
#     subject_mapping = json.load(f)

condition = "machine_chain"
games = [
    # "beesAndBirds",  # ok
    # "avoidGeorge",  # ok
    # "preconditions",  # ok
    "relational",  # ok
    # "jaws",
    # "aliens",
    "portals",  # ok
    "pushBoulders",
    "plaqueAttack",   # ok
    # "missile_command",
]

# games = [
#     # "avoidGeorge",  # ok
#     # "preconditions",  # ok
#     # "relational",  # ok
#     "plaqueAttack",  # ok
#     "beesAndBirds",  # ok
#     # "jaws",
#     # "aliens",
#     # "portals",  # ok
#     # "pushBoulders",
#     # "missile_command",
# ]
action_dict = {'37': 2, '38': 0, '39': 3, '40': 1, '32': 5}

avatar_int_to_dir = {0: 'UP',
                     1: 'DOWN',
                     2: 'LEFT',
                     3: 'RIGHT',
                     4: 'NOOP',
                     5: 'SHOOT'}
if 'video' in condition:
    paths = []
    for game in games:
        game = "JRNL_" + game + '_v0'
        files = os.listdir(data_path + condition + '/' + game)
        files = [f for f in files if 'json' in f]
        for f in files:
            paths.append(data_path + condition + '/' + game + '/' + f)
else:
    seeds = [14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19]
    paths = [data_path + condition + '/' + game + '/' + str(seed) + '/' for game in games for seed in seeds]
    paths = [p for p in paths if os.path.exists(p)]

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
        if gen not in states.keys():
            states[gen] = dict()
        states[gen][life] = dict()
        for i_ep, episode in enumerate(data['traj_episode']):
            states[gen][life][i_ep] = episode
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



def build_image_from_state(state, max_width, max_height, cell_size):
    """
    Build an image from the game state with real positions and centered smaller levels

    Args:
        state: List of lists of lists containing object dictionaries
        max_width: Maximum width across all states
        max_height: Maximum height across all states
        cell_size: Size of each cell in pixels (default: 32)

    Returns:
        numpy.ndarray: RGB image of the game state
    """
    # Create empty image with gray background sized for max dimensions
    img = np.full((max_width * cell_size, max_height * cell_size, 3), 200, dtype=np.uint8)

    # Calculate offset to center smaller levels
    current_height = len(state)
    current_width = len(state[0]) if current_height > 0 else 0
    offset_y = ((max_width - current_width) * cell_size) // 2
    offset_x = ((max_height - current_height) * cell_size) // 2

    # Collect avatar for drawing last
    avatar = None

    # Iterate through each cell in the state
    for row in range(current_height):
        for col in range(current_width):
            cell = state[row][col]
            for obj in cell:
                # Skip avatar to draw it later
                if obj.get('name', '').lower() == 'avatar':
                    avatar = (obj, row, col)
                    continue

                # Get object properties
                color_name = obj['color']
                pos = obj['pos']  # (x, y) in grid coordinates

                # Get RGB value from color dictionary
                if color_name in COLOR_DICT:
                    rgb = COLOR_DICT[color_name]
                else:
                    print(f"Warning: Color {color_name} not found in color dictionary")
                    continue

                # Calculate pixel coordinates using real position
                x_pos = int(pos[0] * cell_size + offset_x)
                y_pos = int(pos[1] * cell_size + offset_y)

                # Draw object as a rectangle centered on its position
                x_start = x_pos
                x_end = x_pos + cell_size
                y_start = y_pos
                y_end = y_pos + cell_size

                # Ensure we don't draw outside the image bounds
                x_start = max(0, min(x_start, img.shape[1] - 1))
                x_end = max(0, min(x_end, img.shape[1]))
                y_start = max(0, min(y_start, img.shape[0] - 1))
                y_end = max(0, min(y_end, img.shape[0]))

                if x_end > x_start and y_end > y_start:
                    img[y_start:y_end, x_start:x_end] = rgb

    # Draw avatar last if it exists
    if avatar:
        obj, row, col = avatar
        color_name = obj['color']
        pos = obj['pos']

        if color_name in COLOR_DICT:
            rgb = COLOR_DICT[color_name]

            x_pos = int(pos[0] * cell_size + offset_x)
            y_pos = int(pos[1] * cell_size + offset_y)

            # Make avatar slightly larger than other objects
            x_start = x_pos
            x_end = x_pos + cell_size
            y_start = y_pos
            y_end = y_pos + cell_size

            x_start = max(0, min(x_start, img.shape[1] - 1))
            x_end = max(0, min(x_end, img.shape[1]))
            y_start = max(0, min(y_start, img.shape[0] - 1))
            y_end = max(0, min(y_end, img.shape[0]))

            if x_end > x_start and y_end > y_start:
                img[y_start:y_end, x_start:x_end] = rgb
    return img


def create_transition_frame(message, size=(600, 400), color='white'):
    """Create a transition frame with centered text in specified color

    Args:
        message: Text to display
        size: (width, height) of frame
        color: Either 'white', 'red', 'green' or 'black'
    """
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)

    # Define colors
    colors = {
        'white': (255, 255, 255),
        'red': (0, 0, 255),
        'green': (0, 255, 0),
        'black': (0, 0, 0)
    }

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()

    text_bbox = draw.textbbox((0, 0), message, font=font)
    text_position = ((size[0] - text_bbox[2]) // 2, (size[1] - text_bbox[3]) // 2)
    draw.text(text_position, message, font=font, fill=colors.get(color, (255, 255, 255)))

    return np.array(pil_img)


def add_info_bar(frame, score, level, status, current_life, current_episode, info_bar_height):
    """Add information bar to the top of the frame"""
    # Convert BGR to RGB before creating PIL Image
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create new frame with extra space for info bar
    frame_height = frame.shape[0]
    new_frame = np.zeros((frame_height + info_bar_height, frame.shape[1], 3), dtype=np.uint8)
    new_frame[info_bar_height:, :] = frame  # Copy original frame below new info bar

    # Convert to PIL for text
    pil_img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_img)


    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()

    # Add black bar at the top
    frame_height = frame.shape[0]

    new_frame = np.zeros((frame_height + 60, frame.shape[1], 3), dtype=np.uint8)
    new_frame[60:, :] = frame  # Copy original frame below new info bar
    pil_img = Image.fromarray(new_frame)
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([(0, 0), (frame.shape[1], 60)], fill=(0, 0, 0))
    info_text = f"Life: {current_life} - Episode: {current_episode} - Level: {level}\n{status} - Score: {score}"
    draw.text((10, 5), info_text, font=font, fill=(255, 255, 255))


    # Convert back to BGR for cv2
    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result



def find_max_dimensions(states):
    """
    Find the maximum dimensions across all states in all episodes and lives

    Args:
        states: Dictionary of lives containing episodes with states

    Returns:
        tuple: (max_width, max_height)
    """
    max_width = 0
    max_height = 0

    for life in states.values():
        for episode in life.values():
            for state in episode['state']:
                height = len(state)
                width = len(state[0]) if height > 0 else 0
                max_width = max(max_width, width)
                max_height = max(max_height, height)

    return max_width, max_height

def extract_images(states, game, condition, fps, path, cell_size):
    """Extract and save frames from game states"""

    # Create output directory for frames
    frames_dir = os.path.join(path, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    frame_count = 0
    n_transition_frames = int(1.7 * fps)
    current_episode = 0

    # Get max dimensions first
    max_width, max_height = find_max_dimensions(states)
    info_bar_height = 60
    frame_size = (max_height * cell_size, max_width * cell_size + info_bar_height)

    if game == 'missile_command': game = 'missileCommand'
    intro = f"Game: {game}\n\nAgent: {condition}"
    transition_img = create_transition_frame(intro, size=frame_size)
    for _ in range(n_transition_frames):
        try:
            cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), transition_img)
        except:
            stop = 1
        frame_count += 1

    life_ids = sorted(states.keys())
    for life_id in life_ids:
        life = states[life_id]
        i_life = life_id + 1

        episode_ids = sorted(life.keys())
        for episode_id in episode_ids:
            episode = life[episode_id]
            current_episode += 1
            level = episode['lvl'][0] + 1

            # Add transition frame for new episode
            transition_img = create_transition_frame(f"Level {level} - Life {i_life} - Episode {current_episode} ", frame_size)
            for _ in range(n_transition_frames):
                cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), transition_img)
                frame_count += 1

            # Process each state in the episode
            current_score = 0  # You might want to track this based on rewards

            for step in range(len(episode['state'])):
                # Get state information
                state = episode['state'][step]
                if step == 0:
                    reward = 0
                else:
                    reward = episode['reward'][step - 1]
                    if reward is None:
                        reward = 0
                score = current_score + reward
                current_score = score

                # Determine status
                status = 'Playing'
                if step > 0:
                    if episode['done'][step - 1]:
                        if episode['won'][step - 1]:
                            status = 'Won!'
                        elif episode['lose'][step - 1]:
                            status = 'Lost'
                        else:
                            status = 'Timeout'

                # Create base frame
                frame = build_image_from_state(state, max_width, max_height, cell_size)

                # Add information bar
                frame = add_info_bar(
                    frame,
                    score,
                    level,
                    status,
                    i_life,
                    current_episode,
                    info_bar_height
                )
                # Save frame
                if step == len(episode['state']) - 1:
                    repeat = fps
                else:
                    repeat = 1
                for _ in range(repeat):
                    cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), frame)
                    frame_count += 1

            # Add end-of-episode transition if episode ended
            if episode['done'][-1]:
                message = "Level Complete!" if episode['won'][-1] else "You lost a life!"
                color = 'green' if episode['won'][-1] else "red"
                transition_img = create_transition_frame(message, frame_size, color)
                for _ in range(n_transition_frames):
                    cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), transition_img)
                    frame_count += 1
                if level == 4 and episode['won'][-1]:
                    message = "GAME SOLVED!"
                    transition_img = create_transition_frame(message, frame_size, color="green")
                    for _ in range(n_transition_frames):
                        cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), transition_img)
                        frame_count += 1
                elif life == 15:
                    message = "GAME OVER!"
                    transition_img = create_transition_frame(message, frame_size, color="red")
                    for _ in range(n_transition_frames):
                        cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:06d}.png'), transition_img)
                        frame_count += 1
    return frames_dir, frame_count


def create_video(path, subject, fps=20):
    frames_dir = os.path.join(path, 'frames')
    output_path = os.path.join(path, f'game_replay_{subject}.mp4')

    # Get list of frame files and sort them
    frame_files = [f for f in os.listdir(frames_dir) if f.startswith('frame_') and f.endswith('.png')]
    frame_files.sort()
    total_frames = len(frame_files)

    if not frame_files:
        print("No frames found in directory")
        return

    # Debug: Print a few frame paths and their sizes
    for i in range(min(5, total_frames)):
        frame_path = os.path.join(frames_dir, frame_files[i])
        frame = cv2.imread(frame_path)
        # if frame is not None:
        #     print(f"Frame {frame_files[i]}: shape = {frame.shape}")
        # else:
        #     print(f"Failed to read frame {frame_files[i]}")

    # Get dimensions from first valid frame
    first_frame = None
    for frame_file in frame_files:
        frame_path = os.path.join(frames_dir, frame_file)
        frame = cv2.imread(frame_path)
        if frame is not None:
            first_frame = frame
            break

    if first_frame is None:
        print("No valid frames found")
        return

    height, width = first_frame.shape[:2]
    # print(f"Video dimensions will be {width}x{height}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Write frames with more detailed progress
    for i, frame_file in enumerate(frame_files):
        # if i % max(1, total_frames // 20) == 0:
        #     print(f"Progress: {i}/{total_frames} frames")

        frame_path = os.path.join(frames_dir, frame_file)
        frame = cv2.imread(frame_path)

        if frame is None:
            print(f"Failed to read frame {frame_file}")
            continue

        if frame.shape[:2] != (height, width):
            print(f"Frame {frame_file} has different dimensions: {frame.shape}")
            continue

        out.write(frame)

    out.release()
    shutil.rmtree(frames_dir)
    print("  Video creation completed")

if __name__ == '__main__':
    fps = 15
    cell_size = 32
    for i_path, path in enumerate(paths):
        if path[-5:] == ".json":
            stuff = path.split('/')
            game = stuff[-2][5:-3]
            subject = stuff[-1][:-5]
            if True: #subject in subject_mapping[game]['subject2seed'].keys():
                seed_path = '/'.join(path.split('/')[:-1]) + f'/{subject}/'
                os.makedirs(seed_path, exist_ok=True)
                print(f'Building video for {game}, subject {subject}')
                states = extract_human_states(game, path)
                extract_images(states, game, condition, fps, seed_path, cell_size)
                create_video(seed_path, subject, fps)
            # else:
                # os.remove(path)
                # if os.path.exists(path.replace('.json', '')):
                #     shutil.rmtree(path.replace('.json', ''))
        else:
            seed = path.split('/')[-2]
            # if os.path.exists(path + f'game_replay_{seed}.mp4'):
            #     continue
            simple_path = '/'.join(path.split('/')[-4:])
            condition, game, seed = path.split('/')[-4:-1]
            print(f'Building video for {simple_path}')
            try:
                states = extract_states(path)
                for gen, gen_states in states.items():
                    if gen ==9:
                        stop = 1
                    extract_images(gen_states, game, condition, fps, path, cell_size)
                    create_video(path, f"{seed}_gen_{gen}", fps)
            except Exception as e:
                print(f'  failed with error {e}')
                continue

