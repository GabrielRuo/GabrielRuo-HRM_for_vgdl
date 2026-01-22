import json
import os
import shutil
import time
import random
import sys
import argparse
import pickle

repo_path = '/'.join(os.path.abspath(__file__).split('/')[:-2]) + '/'
sys.path.append(repo_path)
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="gym")

from mpi4py import MPI
import numpy as np
import src.vgdl as vgdl
import pygame
from datetime import datetime

from src.game.game import Game
from src.agent.agent import Agent
from src.baselines.llm_agent import LLMAgent
from src.baselines.rl_agent import DQNAgent
from src.utils import get_repo_path, find_experiment_path, mpi_fork, load_vgdl, BG_NAME, is_step_by_step, TimeDict, Logger, is_run_locally, prepare_run_continuation, clear_neighbor_cache
import os

'''
Definitions:
Episode ends when you win, die, or after a certain number of steps
Generation ends when you run out of lives
'''

'''
TODO: vLLM, OpenAI API
FileNotFoundError: [Errno 2] No such file or directory: '/Users/jackdewey/GitHub/infer-vgdl/.api_openai'
'''

num_cpus = os.cpu_count()
if MPI.COMM_WORLD.rank == 0:
    print("Number of available CPUs:", num_cpus)

debug = True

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
    "jaws",
    "test"
]
game = "relational"

default_params = dict(verbose=True,
                      debug=True,
                      seed=None,
                      exp_params = dict(exp_id="test",
                                        exp_path=get_repo_path() + 'data/inference_data/',
                                        language_likelihood_type='inverted_proposal',   # Likelihood to be used for natural language description
                                        msg_to_load='machine_no_feedback',                    # Type / source of natural language description (?)
                                        data_to_load=None,
                                        use_interaction_likelihood=True,            # Compute likelihood of VGDL description given observed interactions
                                        use_oracle_data=False,                      # Provide game data, only do inference
                                        use_language_proposal=False,                 # Prior shaped by LLM
                                        use_language_likelihood=False,               # Compute likelihood of VGDL description given natural language description
                                        use_data_proposal=True,                     # Prior shaped by available data
                                        stop_when_solved=True,                      # Stop when you've completed all levels
                                        comparison_immortal=False,                   # Whether to reset to level 0 after two deaths
                                        trial_id=0,
                                        n_gens=1,                                   # Number of generations of cultural transmission
                                        n_lives_per_gen=15,
                                        chain=False,
                                        agent_reset=True,  #whether to reset the agent at each generation
                                        n_cpus=1 if debug else 8,
                                        render=True,
                                        noisy_action=False,
                                        ),
                      agent = dict(thinker=dict(alg='smc',                                  # Inference method - sequential monte carlo
                                                schedule='every_20',                          # Number of steps taken in the environment between SMC updates
                                                n_smc_steps=1,
                                                n_particles=5 if debug else 10,
                                                n_mcmc_steps=5,                               # Number of MCMC proposal->accept/rejects during rejuvenation
                                                n_simulations_likelihood=5 if debug else 10,  # Number of simulations per particle
                                                n_transitions_likelihood=250,                 # Max window of timesteps for computing likelihood
                                                prior_prob_no_int=0.75,                       # Probability there is no interaction between two objects
                                                prior_prob_low=0.1,                           
                                                beta_softmax_lang_proposal=0.25,              # For use when computing the language likelihood
                                                aggregation_strategy='standard',              # No longer used
                                                llm_params=dict(llm_model=get_repo_path() + 'data/models/deepseek-coder-1.3b-instruct')
                                                ),
                                   planner=dict(max_subgoals_to_plan_for=5,
                                                # budget=30,
                                                planner_type='evo',                 # Search method - evolutionary search
                                                time_budget=2,
                                                stickiness=0.15,                    # Probability that we keep / resample the same action
                                                discount=0.99,
                                                mcts_exploration_param=1.5,         # Not used
                                                planning_horizon_info=(4, 10, 5),   # Adaptively decides how far ahead to plan in proportion / min, max, init value
                                                safety_trials=20,                   # As you follow plan, every step search ahead for safety - if unsafe, replan
                                                safety_distance=3,                  # Number of steps to search ahead
                                                invalid_dist_rew=-1000,             # The negative reward of
                                                beta_explore_exploit=2,
                                                ),
                                   reaction_time=4,       # Delay between moves relative to number of moves NPCs can make, in fps
                                   warmup=6,              # Delay before making first move, to observe, plus random actions
                                   ),
                      game_params = dict(block_size=100)
                    )


class MainLoop:
    """
    Class supporting complete control of an experiment
    Can be used to run simulations with specified agent, game, etc. 
    """

    def __init__(self, params, game, linguistic_data=None):
        self.start_time = datetime.now()
        self.params = params
        self.params['linguistic_data'] = linguistic_data
        self.verbose = params['verbose']
        self.fork()                                                     # mpi fork
        self.n_gens = params['exp_params']['n_gens']
        self.n_lives_per_gen = params['exp_params']['n_lives_per_gen']
        self.render = params['exp_params']['render']
        self.game_id = game
        self.load_true_vgdl()
        self.setup_exp_folder()
        self.first_level = 0                                           # level to start with (default=0)
        self.logs = dict()

        if self.rank > 0:
            self.verbose = False
            params['verbose'] = False
            self.render = False
            self.logs = None

        self.time_tracker = TimeDict(rank=self.rank)               # track times
        self.params['time_tracker'] = self.time_tracker

        self.game = self.create_game()                             # true game
        self.agent = self.create_agent()

        if params['linguistic_data'] is not None and self.rank == 0:
            self.agent.store(linguistic_data=params['linguistic_data'])
        self.save_linguistic_data = None

    # Create the different MPI processes
    def fork(self):
        if not is_run_locally():
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.size
            self.n_cpus = self.size
            print(f'Nb cpus used: {self.n_cpus}')
        else:
            self.n_cpus = self.params['exp_params']['n_cpus']
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.size
            if self.n_cpus > 1 and self.comm.size == 1:
                if self.verbose: print(f"Forking into {self.n_cpus} processes...")
                whoami = mpi_fork(self.n_cpus, ['--bind-to', 'core']) #, oversubscribe=True)
                if whoami == 'parent':
                    sys.exit(0)
                self.comm = MPI.COMM_SELF.Spawn(command='python', args=[__file__], maxprocs=self.n_cpus)

    # create folder to store experiment results
    def setup_exp_folder(self):
        
        if self.params['seed'] is None:
            self.params['seed'] = np.random.randint(1e6)
        np.random.seed(self.params['seed'] + self.rank)
        random.seed(self.params['seed'] + self.rank)

        # create exp folder and save params
        self.exp_id = self.params['exp_params']['exp_id']
        self.trial_id = self.params['exp_params']['trial_id']
        continue_if_possible = self.params['exp_params']['chain'] and self.params['exp_params']['agent_reset']
        if self.rank == 0:
            self.exp_path, self.trial_id = find_experiment_path(self.params['exp_params']['exp_path'], self.game_id, self.exp_id, self.trial_id,
                                                                overwrite=continue_if_possible)
            self.continuing = os.path.exists(self.exp_path + 'theories_and_descriptions')  # continuing earlier run
            os.makedirs(self.exp_path + 'theories_and_descriptions', exist_ok=True)
        else:
            self.exp_path = None
        self.params['exp_params']['trial_id'] = self.trial_id
        self.exp_path = self.comm.bcast(self.exp_path, root=0)
        self.params['path'] = self.path
        self.params['exp_path'] = self.exp_path
        self.params['game'] = self.game_id

        self.start_gen = 0
        if self.rank == 0:
            if self.continuing:
                # need to find which generation to start from and to clean data from ongoing generation
                self.start_gen, description = prepare_run_continuation(self.exp_path, self.params)
                if description:
                    self.params['linguistic_data'] = description
            with open(self.exp_path + 'params.json', 'w') as f:
                json.dump(self.params, f)
            if self.verbose:
                if self.continuing:
                    print(f'continuing from {self.exp_path}')
                    print(f'generation: {self.start_gen}\nwith description:\n', description)
                else: print(f'logging to {self.exp_path}')
                print(self.params)
        self.params['linguistic_data'] = self.comm.bcast(self.params['linguistic_data'], root=0)
        self.start_gen = self.comm.bcast(self.start_gen, root=0)

    # Load VGDL script of the true game
    def load_true_vgdl(self):

        self.path = get_repo_path()
        true_vgdl_script = load_vgdl(self.path + f"games/{self.game_id}_v0/{self.game_id}.txt")

        # Local and store the level layouts in an array
        true_layouts = []
        formats = []
        lvl = 0
        while True:
            level_path = self.path + f"games/{self.game_id}_v0/{self.game_id}_lvl{lvl}.txt"
            if os.path.exists(level_path):
                with open(level_path, 'r') as f:
                    layout = f.read()
                layout_split = layout.split('\n')
                if len(layout_split[-1]) == 0:
                    layout_split = layout_split[:-1]
                formats.append((len(layout_split[0]), len(layout_split)))
                true_layouts.append(layout)
            else:
                break
            lvl += 1

        sprites, interactions, mapping, terminations, args = vgdl.VGDLParser().parse_game_for_theory(true_vgdl_script)

        character_mapping = dict()
        for map in mapping:
            names, character = map
            names = [n for n in names if n != BG_NAME]
            if len(names) > 0:
                character_mapping[character] = names
        assert "A" in character_mapping.keys()

        colors = dict()
        for sprite in sprites:
            if sprite[0] != BG_NAME:
                colors[sprite[0]] = sprite[2]['img'].split('/')[1]
        # walls_pos = []
        # avatar_pos = []
        # for layout in true_layouts:
        #     walls_pos.append([])
        #     for i_line, line in enumerate(layout.split('\n')):
        #         for i_c, c in enumerate(line):
        #             if c == 'w':
        #                 walls_pos[-1].append((i_c, i_line))
        #             elif c == 'A':
        #                 avatar_pos.append((i_c, i_line))
        # game_data = dict(colors=colors, formats=formats, walls_pos=walls_pos, avatar_pos=avatar_pos)
        # with open(f"/home/cedric/Downloads/game_info_{game}.json", 'w') as f:
        #     json.dump(game_data, f)
        self.params['true_game_info'] = dict(vgdl_script=true_vgdl_script,
                                             layouts=true_layouts,
                                             formats=formats,
                                             character_mapping=character_mapping,
                                             step_by_step=is_step_by_step(self.game_id),
                                             colors=colors,
                                             fps=20)
        self.step_by_step = self.params['true_game_info']['step_by_step']
        self.fps = self.params['true_game_info']['fps']

    # Create the true game environment the agent interacts with
    def create_game(self):

        true_game = Game(self.params, vgdl_script=self.params['true_game_info']['vgdl_script'], is_true=True)

        # Create dictionaries mapping between action id and string
        action_space = true_game.get_action_space()
        valid_actions = self.valid_actions = [i for i in range(len(action_space))]      # Assign each action an integer id
        self.act_str_to_act_id = dict()
        self.act_id_to_act_str = dict()
        for act_id in valid_actions:
            if len(action_space[act_id].keys) > 0:
                act_key = action_space[act_id].keys[0]
                act_str = pygame.key.name(act_key)
            else:
                act_str = 'noop'
            self.act_id_to_act_str[act_id] = act_str
            self.act_str_to_act_id[act_str] = act_id
        self.null_action = np.argwhere(np.array([len(act.keys) == 0 for act in action_space])).flatten()[0]

        self.params['true_game_info']['action_space'] = action_space
        self.params['true_game_info']['valid_actions'] = valid_actions
        self.params['true_game_info']['act_str_to_act_id'] = self.act_str_to_act_id
        self.params['true_game_info']['act_id_to_act_str'] = self.act_id_to_act_str
        self.params['true_game_info']['null_action'] = self.null_action

        if self.render: true_game.render()
        return true_game
    
    # Create the agent
    def create_agent(self):
        if self.params['agent']['thinker']['alg'] == 'llm':
            return LLMAgent(self.game, self.params)
        elif self.params['agent']['thinker']['alg'] == 'dqn':
            return DQNAgent(self.game, self.params)
        else:
            return Agent(self.game, self.params)

    # ?
    def test(self, sensory_data):
        if self.rank == 0:
            output_file = open(self.exp_path + "output.txt", "w")
            sys.stdout = Logger(sys.stdout, output_file)
            self.agent.store(sensorimotor_data=sensory_data)
        self.test_true_theory()
        self.agent.thinker.test()
        if self.rank == 0:
            output_file.close()

    # Compute the likelihood of the ground truth VGDL game description
    def test_true_theory(self):

        if self.rank == 0:
            all_data = self.agent.datastore.sample_data_for_likelihood()
        else:
            all_data = None

        if self.size > 1:
            all_data = self.comm.bcast(all_data, root=0)

        self.game.rules = self.agent.thinker.likelihood_computer.compute_likelihood(self.game.rules, self.agent.thinker.generative_model, all_data)[0]
        if self.verbose:
            print(f'Loglikelihood true theory: int: {self.game.rules.interaction_loglikelihood:.3f}, lang: {self.game.rules.language_loglikelihood:.3f}, '
                  f'total: {self.game.rules.loglikelihood:.3f}')

    # Run inference without planning
    def infer_only(self, sensory_data):
        if self.rank == 0:
            output_file = open(self.exp_path + "output.txt", "w")
            sys.stdout = Logger(sys.stdout, output_file)
            self.agent.store(sensorimotor_data=sensory_data)
        self.params['current_gen'] = 0
        self.test_true_theory()
        self.agent.thinker.think(step_info={}, n_steps=self.params['agent']['thinker']['n_smc_steps'])

    # Run one interaction episode
    def run_one_episode(self, step_info):
        
        # Initialize observation and transition data
        if self.rank == 0:
            obs = self.game.reset(with_img=False, lvl=self.lvl)
            if self.render: self.game.render()
            transition = dict(action=None, reward=None, done=None, step=0, img=obs['img'], state=obs['state'], won=None, lose=None,
                              events_triggered=None, lvl=self.lvl, reset=True)
            self.agent.store(sensorimotor_data=transition)  # store initial (null) 'transition'
        else:
            transition = None
        intermediate_reward = 0

        # Reset agent (including mental game and other internal variables)
        self.agent.reset(self.lvl)  

        # interact with the game for an episode
        done, env_step, actions, total_reward = False, 0, 0, 0
        lvl_solved = None
        while not done:

            self.time_tracker.tic('main_step')
            actions += 1
            step_info['env_step'] = env_step
            step_info['actions'] = actions
            step_info = self.comm.bcast(step_info, root=0)

            # get action from agent
            self.time_tracker.tic('main_act')
            if self.rank == 0: transition['reward'] = intermediate_reward
            act = self.agent.act(step_info, transition)
            intermediate_reward = 0
            self.time_tracker.toc('main_act')

            if self.rank == 0:
                # Collect and display step info
                time_since_start = time.time() - step_info['t_init']
                t_hours = int(time_since_start // 3600)
                t_min = int((time_since_start % 3600) // 60)
                t_sec = int(time_since_start - t_hours * 3600 - t_min * 60)
                lvl = step_info['lvl']
                i_life = step_info['life']
                i_episode = step_info['episode']
                avatar_pos = (self.game.env.unwrapped.game.sprite_registry.get_avatar().rect.x / 100, self.game.env.unwrapped.game.sprite_registry.get_avatar().rect.y / 100)
                if self.verbose: print(f'    > gen #{step_info["gen"]}, lvl #{lvl}, episode #{i_episode+1}, life #{i_life+1}, action #{actions}, env step #{env_step}, '
                                       f'time:{t_hours}:{t_min}: {t_sec}, n_cpus: {self.size}, pos: {avatar_pos}')

                # Execute action in the environment
                n_steps_to_run = self.game.get_steps_to_run(act)  # set 'reaction-time delay' between actions
                for _ in range(n_steps_to_run):

                    self.time_tracker.tic('main_true_env_step')
                    obs, reward, done, truncated = self.game.step(act, with_img=False)
                    self.time_tracker.toc('main_true_env_step')

                    self.time_tracker.tic('main_true_env_render')
                    if self.render: self.game.render(self.agent)
                    self.time_tracker.toc('main_true_env_render')

                    env_step += 1
                    transition = dict(step=env_step, action=act, reward=reward, done=done, img=obs['img'], state=obs['state'], won=obs['won'], lose=obs['lose'],
                                      events_triggered=obs['events_triggered'], lvl=lvl, reset=False)
                    lvl_solved = obs['won']
                    total_reward += reward
                    intermediate_reward += reward
                    self.agent.store(sensorimotor_data=transition.copy())
                    act = self.null_action                          # set action to null and continue simulating environment

                    if done:
                        if self.params['agent']['thinker']['alg'] in ['llm', 'dqn']:
                            transition['reward'] = intermediate_reward
                            self.agent.act(None, transition, end_episode=True)
                        break

            self.time_tracker.toc('main_step')

            self.time_tracker.step()  # advance the time tracker
            # self.time_tracker.plot(self.exp_path)

            # bcast the step info and done signal
            self.agent.i_steps = self.comm.bcast(self.agent.i_steps, root=0)
            done = self.comm.bcast(done, root=0)

        if self.verbose: print(f"{' ' * 6}> agent reached the end of the episode")
        step_info = self.comm.bcast(step_info,  root=0)
        self.agent.think(step_info)
        self.agent.think(step_info)
        # self.time_tracker.plot(self.exp_path)

        episode_step_tracker = dict(env_steps=env_step, actions=actions)       # Total time steps of simulation and actions taken by agent
        [lvl_solved, episode_step_tracker] = self.comm.bcast([lvl_solved, episode_step_tracker], root=0)

        return lvl_solved, episode_step_tracker

    # Run one agent life
    def run_one_life(self, step_info):

        # cancel language if stuck
        if self.rank == 0:
            if self.lvl < 2 and np.sum(np.array(self.levels) == self.lvl) > 3 and self.save_linguistic_data is None and not self.params['exp_params']['chain']:
                print('Ignoring language for now')
                # save language and ignore it if you're stuck
                self.save_linguistic_data = self.agent.datastore.linguistic_data
                self.agent.datastore.linguistic_data = []
                prior_file_path = self.exp_path + "prior.txt"
                if os.path.exists(prior_file_path):
                    shutil.copy(prior_file_path, prior_file_path.replace('prior', f'prior_start_life_{step_info["life"]}'))
            # elif self.save_linguistic_data is not None and np.sum(np.array(self.levels) == self.lvl) == 1:
            #     print('Restoring language')
            #     # restore language when you move to the next level
            #     self.agent.datastore.linguistic_data = self.save_linguistic_data
            #     self.save_linguistic_data = None
        life_step_tracker = dict(episodes=0, env_steps=0, actions=0)
        
        dead, game_solved = False, False
        n_levels_solved = self.lvl
        while not (dead or game_solved):

            step_info['episode'] = life_step_tracker['episodes']
            step_info['lvl'] = self.lvl

            lvl_solved, episode_step_tracker = self.run_one_episode(step_info)
            for k, v in episode_step_tracker.items():
                life_step_tracker[k] += v

            life_step_tracker['episodes'] += 1

            if lvl_solved:
                if self.verbose: print(f'\n\n###########\n  > LVL {self.lvl} SOLVED!!\n#########\n\n')
                if self.verbose: print(f'  > lvl {self.lvl} solved in life {step_info["life"]+1}!')
                n_levels_solved += 1
                if n_levels_solved == len(self.params['true_game_info']['layouts']):
                    if self.verbose: print(f'\n\n###########\n  > GAME SOLVED!!\n#########\n\n')
                    game_solved = True
                else:
                    self.lvl += 1
            else:
                dead = True
        if self.agent.comm_engine is not None:
            print(f'Number of tokens used so far: {self.agent.comm_engine.total_tokens}')
        return n_levels_solved, game_solved, life_step_tracker

    # Play until the agent runs out of lives or solves the game
    def run_one_generation(self, step_info):

        gen_step_tracker = dict(episodes=0, env_steps=0, actions=0, lives=0)
        if not self.params['exp_params']['comparison_immortal']:
            self.lvl = self.first_level
        n_levels_solved = 0
        game_solved = False

        self.levels = []
        for i_life in range(self.n_lives_per_gen):
            self.levels.append(self.lvl)
            if self.verbose: print(f'> life #{i_life+1}/{self.n_lives_per_gen}, level {self.lvl}')
            step_info['life'] = i_life

            # Run one life
            n_levels_solved, game_solved, life_step_tracker = self.run_one_life(step_info)
            for k, v in life_step_tracker.items():
                gen_step_tracker[k] += v
            gen_step_tracker['lives'] += 1

            if self.rank == 0:
                life_step_tracker.update(dict(life=i_life,
                                              gen=step_info['gen'],
                                              n_levels_solved=n_levels_solved))
                print('\n\n', n_levels_solved)
                self.agent.dump_data(life_step_tracker)  # save interaction data

            if game_solved:
                break

        return n_levels_solved, game_solved, gen_step_tracker

    # Play a game for the number of generations stored in self.n_gens
    def run(self):
        print(self.game.rules.str_obj_llm(self.params['true_game_info']['colors']))
        # assert False
        # tracemalloc.start()
        t_init = time.time()

        if self.rank == 0:
            output_file = open(self.exp_path + "output.txt", "w")
            sys.stdout = Logger(sys.stdout, output_file)

        if self.params['exp_params']['chain']:
            assert self.n_gens > 1
        else:
            assert self.n_gens == 1

        self.lvl = self.first_level
        if self.first_level != 0:
            print('FIRST LEVEL IS NOT 0!!!')

        total_step_tracker = dict(episodes=0, env_steps=0, actions=0, lives=0)

        for i_gen in range(self.start_gen, self.n_gens):
            self.params['current_gen'] = i_gen
            
            total_step_tracker['generation'] = i_gen

            if self.verbose: print(f'-----\n\nGENERATION {i_gen+1}/{self.n_gens} -- game {self.game_id}')
            step_info = dict(gen=i_gen, t_init=t_init)

            n_levels_solved, game_solved, gen_step_tracker = self.run_one_generation(step_info)

            for k, v in gen_step_tracker.items():
                total_step_tracker[k] += v

            # log stuff
            if self.verbose: print(f'END OF GENERATION {i_gen+1}/{self.n_gens} -- game {self.game_id}\n'
                                   f'{n_levels_solved} levels solved\n')
            if self.params['exp_params']['stop_when_solved'] and game_solved:
                break


            if self.params['exp_params']['chain'] and self.params['exp_params']['agent_reset']:
                assert self.params['exp_params']['use_language_proposal'] or self.params['exp_params']['use_language_likelihood']
                self.agent.think_more = True
                self.agent.think(step_info)
                # describe the best theory and save it
                if self.rank == 0:
                    description = self.agent.comm_engine.generate_description(self.agent.thinker.best_ever)
                    with open(self.params['exp_path'] + f'theories_and_descriptions/description_gen_{i_gen}.txt', 'w') as f:
                        f.write(description)
                    with open(self.params['exp_path'] + f'theories_and_descriptions/theory_gen_{i_gen}.txt', 'w') as f:
                        f.write(self.agent.thinker.best_ever.vgdl_script)
                    # reset the agent with this description as input
                else:
                    description = None
                description = self.comm.bcast(description, root=0)
                self.params['linguistic_data'] = description
                clear_neighbor_cache()  # clear neighbor cache
                del self.agent
                self.agent = self.create_agent()
                if description is not None and self.rank == 0:
                    if self.verbose: print("\n\n----------------------\nResetting the agent")
                    if self.verbose: print(f'\n\ntransmitted description:\n{description}\n\n')
                    self.agent.store(linguistic_data=description)


        if self.verbose:
            print('Experiment is complete')
            end_time = datetime.now()
            elapsed = end_time - self.start_time
            # Format as hours:minutes:seconds
            hours, remainder = divmod(int(elapsed.total_seconds()), 3600)
            minutes, seconds = divmod(remainder, 60)
            print(f"Total elapsed time: {hours:02d}:{minutes:02d}:{seconds:02d}")



if __name__ == '__main__':

    repo_path = get_repo_path()

    models_path = ""
    for path in ["/beegfs/ccolas/models/",  "/om/user/ccolas/models/", "/om/user/temills/models/", "/jackdewey/models/", "/home/ccolas/models/", "/nfs/home2/ccolas/work/models/"]:
        if os.path.exists(path):
            models_path = path
    exp_path = get_repo_path() + "data/inference_data/"




    if not is_run_locally():
        parser = argparse.ArgumentParser()
        parser.add_argument('--game', type=str, help="eg avoidGeorge")
        parser.add_argument('--exp', type=str, help='test')
        parser.add_argument('--msg-to-load', default='oracle', type=str)
        parser.add_argument('--language-likelihood', action='store_true')
        parser.add_argument('--language-proposal', action='store_true')
        parser.add_argument('--data-proposal', action='store_true')
        parser.add_argument('--chain', action='store_true')
        parser.add_argument('--agent-reset', action='store_true')
        parser.add_argument('--oracle', action='store_true')
        parser.add_argument('--thinker-alg', type=str, default='smc')
        parser.add_argument('--data-to-load', type=str, default=None)
        parser.add_argument('--trial', type=int, help='')
        parser.add_argument('--llm-model', type=str, default=None)
        args = parser.parse_args()
        args = vars(args)
        print(args)
        game = args['game']
        default_params['exp_params']['exp_id'] = args['exp']
        default_params['exp_params']['trial_id'] = args['trial']
        default_params['exp_params']['msg_to_load'] = args['msg_to_load']
        default_params['exp_params']['use_language_likelihood'] = args['language_likelihood']
        default_params['exp_params']['use_oracle_data'] = args['oracle']
        default_params['exp_params']['use_data_proposal'] = args['data_proposal']
        default_params['exp_params']['use_language_proposal'] = args['language_proposal']
        default_params['exp_params']['render'] = False
        default_params['agent']['thinker']['alg'] = args['thinker_alg']
        default_params['exp_params']['data_to_load'] = args['data_to_load']
        if isinstance(args['data_to_load'], str):
            default_params['exp_params']['use_oracle_data'] = True
        assert default_params['agent']['thinker']['alg'] in ['llm', 'oracle', 'smc', 'dqn', 'human_smc']
        default_params['agent']['thinker']['n_smc_steps'] = 1
        default_params['agent']['thinker']['n_particles'] = 20
        default_params['agent']['thinker']['n_simulations_likelihood'] = 10
        default_params['agent']['thinker']['llm_params']['llm_model'] = models_path + f"/{args['llm_model']}"
        default_params['exp_params']['exp_path'] = exp_path
        default_params['exp_params']['chain'] = args['chain']
        default_params['exp_params']['agent_reset'] = args['agent_reset']

    if default_params['agent']['thinker']['alg'] == 'dqn':
        default_params['exp_params']['n_lives_per_gen'] = 3000

    if default_params['exp_params']['chain']:
        default_params['exp_params']['n_gens'] = 10
        default_params['exp_params']['n_lives_per_gen'] = 2
        default_params['exp_params']['comparison_immortal'] = False
        default_params['exp_params']['stop_when_solved'] = False
        default_params['exp_params']['msg_to_load'] = None
    else:
        default_params['exp_params']['n_gens'] = 1
        default_params['exp_params']['stop_when_solved'] = True
        default_params['exp_params']['agent_reset'] = False

    assert game in games
    game_max_steps = dict(avoidGeorge=510,  # stops
                          test=350,
                          beesAndBirds=1000,
                          preconditions=500,
                          relational=350,
                          portals=1000,
                          pushBoulders=500,
                          plaqueAttack=1200,
                          aliens=1300,
                          jaws=510,
                          missile_command=400)
    default_params['max_steps'] = game_max_steps[game]
    true_vgdl_path = repo_path + f"games/generated/{game}_v0/{game}.txt"
    trajectory_path = repo_path + f"data/trajectories/{game}/"

    # Load linguistic data
    if default_params['exp_params']['use_language_likelihood'] or default_params['exp_params']['use_language_proposal']:
        assert default_params['agent']['thinker']['llm_params']['llm_model'] != '', "add path to models in this list in main.py"

        if isinstance(default_params['exp_params']['msg_to_load'], str):
            path_to_descriptions = get_repo_path() + 'data_input/descriptions/' + default_params['exp_params']['msg_to_load'] + '/'

            trial_id = default_params['exp_params']['trial_id'] % 100
            description_path = path_to_descriptions + f"{game}_{trial_id}.txt"
            assert os.path.exists(description_path), f"no description found in {description_path}"
            with open(description_path, 'r') as f:
                linguistic_data = f.read().strip()
        else:
            linguistic_data = None
    else:
        linguistic_data = None

    # Load interaction data
    if default_params['exp_params']['use_oracle_data'] or default_params['agent']['thinker']['alg'] == 'human_smc':
        default_params['agent']['thinker']['n_smc_steps'] = 20
        if default_params['agent']['thinker']['alg'] == 'human_smc':
            default_params['exp_params']['use_oracle_data'] = True
            with open(repo_path + f"data_input/human_trajs/human_no_feedback/{game}/{default_params['exp_params']['trial_id']}.pkl", 'rb') as f:
                sensory_data = pickle.load(f)
        elif default_params['exp_params']['data_to_load'] is None:
            sensory_data = []
            i = 0
            traj_path = trajectory_path + game + f'_complete_{i}.pkl'
            while os.path.exists(traj_path):
                with open(traj_path, 'rb') as f:
                    sensory_data += pickle.load(f)
                i += 1
                traj_path = trajectory_path + game + f'_complete_{i}.pkl'
        else:
            with open(default_params['exp_params']['data_to_load'], 'rb') as f:
                sensory_data = pickle.load(f)
        assert len(sensory_data) > 0
        default_params['agent']['thinker']['alg'] = 'smc'
    else:
        sensory_data = None

    # Create main loop object and run
    main = MainLoop(default_params.copy(), game, linguistic_data)
    if default_params['exp_params']['use_oracle_data']:
        # main.test(sensory_data)
        main.infer_only(sensory_data=sensory_data)
    else:
        main.run()

