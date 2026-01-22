import gym
import pygame
import pickle
import time
import numpy as np
import os

from src.utils import register_game, get_repo_path

def play_game(game_id='sokoban-v0', lvl=0, step_by_step=True, fps=20, save_to=None, verbose=False, with_img=True):
    env = gym.make(game_id)
    env.reset()
    obs_0, info = env.unwrapped.reset(with_img=with_img)
    env.render()
    score = 0
    step = 0
    transition = dict(step=step, action=None, reward=None, done=None, img=obs_0, state=info['state'], won=None, lose=None, events_triggered=None, lvl=lvl, reset=True)
    trajectory = [transition]
    actions_times = []
    transitions_times = []
    t_init = time.time()
    NO_OP = 4  # NO_OP action index
    while True:
        t_init_2 = time.time()
        run, action_id = get_action_from_key(env)
        if not run:
            break
        if step_by_step:
            # Wait for key input in step-by-step mode
            while action_id == -1:
                run, action_id = get_action_from_key(env)
                if not run:
                    break
            if not run:
                break
        else:
            # Use NO_OP if no key pressed in real-time mode
            if action_id == -1:
                action_id = NO_OP
        step += 1
        if verbose: print(step)
        actions_times.append(time.time() - t_init)
        t_init = time.time()

        state, reward, isOver, truncated, info = env.unwrapped.step(action_id, with_img=with_img)
        transition = dict(step=step, action=action_id, reward=reward, done=isOver, img=state, state=info['state'], won=info['won'], lose=info['lose'],
                          events_triggered=info['events_triggered'], lvl=lvl, reset=False)
        trajectory.append(transition)
        score += reward
        if verbose:
            print("Action " + str(action_id) + " played at game tick " + str(step+1) + ", reward=" + str(reward) + ", new score=" + str(score))
        env.render()

        if isOver:
            if info['won']:
                print('You won!')
            else:
                print('You lost!')
            break
        if not step_by_step:
            time_so_far = time.time() - t_init_2
            time_to_sleep = 1 / fps - time_so_far
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
        transitions_times.append(time.time() - t_init_2)

    env.close()
    print(np.mean(actions_times))
    print(1/np.min(actions_times))
    print(1/np.mean(transitions_times))

    # save trajectory
    if save_to is not None:
        with open(save_to, 'wb') as f:
            pickle.dump(trajectory, f)

#
def get_action_from_key(env):
    run, action_id = True, -1
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False, None
        if event.type == pygame.KEYDOWN:
            if event.key in [pygame.K_ESCAPE, pygame.K_q]:
                return False, None
            for i_a, a in enumerate(env.unwrapped._action_keys):
                if len(a.keys) > 0:
                    if a.keys[0] == event.key:
                        action_id = i_a
                        break
    return run, action_id

#
def find_action_id(env, key):
    for i_a, a in enumerate(env.unwrapped._action_keys):
        if a.keys[0] == key:
            return i_a
    return None


if __name__ == '__main__':
    import argparse

    jnrl_games = ["sokoban",
                  "bait",
                  "aliens",
                  "avoidGeorge",   # ok
                  "beesAndBirds",  # ok
                  "plaqueAttack",  # ok
                  "portals",       # ok
                  "preconditions", # ok
                  "pushBoulders",
                  "relational",    # ok
                  "jaws",
                "missile_command",
                  "watergame",
                  "boulderDash",
                  ]
    vgfmri_games = [
        "avoidGeorge_vgfmri4", # ok
        "bait_vgfmri4", # ok
        "chase_vgfmri4", # ok
        "helper_vgfmri4", # ok
        "lemmings_vgfmri4", # ok
        "plaqueAttack_vgfmri3",
        "sokoban_vgfmri3",
        "zelda_vgfmri4",
    ]

    parser = argparse.ArgumentParser(description='Play a VGDL game')
    parser.add_argument('--game', type=str, default=vgfmri_games[4], help='Game name to play')
    parser.add_argument('--lvl', type=int, default=1, help='Level number')
    parser.add_argument('--real-time', action='store_true', help='Run in real-time mode (no step-by-step)')
    parser.add_argument('--fps', type=int, default=20, help='Frames per second for real-time mode')
    parser.add_argument('--verbose', action='store_true', help='Print verbose output')
    parser.add_argument('--save', action='store_true', help='Save trajectory to file')
    parser.add_argument('--with-img', action='store_true', help='Include images in trajectory')
    args = parser.parse_args()

    game = args.game
    lvl = args.lvl

    register_game(game, level=lvl, fast=False)

    save_to = None
    if args.save:
        general_path = get_repo_path() + f'data/trajectories/{game}/'
        os.makedirs(general_path, exist_ok=True)
        save_to = general_path + game + '_complete_0.pkl'

    play_game(
        game_id=game + '-v0',
        step_by_step=not args.real_time,
        lvl=lvl,
        fps=args.fps,
        verbose=args.verbose,
        with_img=args.with_img,
        save_to=save_to
    )
