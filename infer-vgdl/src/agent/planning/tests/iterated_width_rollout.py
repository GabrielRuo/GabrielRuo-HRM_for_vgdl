import time
import numpy as np
from mpi4py import MPI
# import concurrent.futures

class Node:
    def __init__(self, id, action_space, parent, info, init_goal_reward, depth=0, discount=0.99):
        self.id = id
        self.discount = discount
        self.init_goal_reward = init_goal_reward
        self.action_space = action_space.copy()
        self.available_actions = set(self.action_space)
        self.parent = parent
        self.depth = depth
        self.dead = False  # whether this node is a dead-end
        if self.parent is None:
            self.actions = []
            self.goal_rewards = []
            self.game_rewards = []
            self.done = False
            self.win = False
            self.lose = False
            self.goal_reached = False
        else:
            self.actions = parent.actions + [info['action']]
            self.goal_rewards = parent.goal_rewards + [info['goal_reward']]
            self.game_rewards = parent.game_rewards + [np.sum(info['game_rewards'])]
            self.done = info['done']
            self.win = info['win']
            self.lose = self.done and not self.win
            self.goal_reached = info['goal_reached']
        self.win_reward = 100
        self.total_reward = self.compute_total_reward()
        self.hidden_state = info['hidden_state']
        self.state = info['state']
        self.prev_state = info['prev_state']
        self.binary_rep = info['binary_rep']
        self.children = dict()

    def compute_total_reward(self):
        if len(self.goal_rewards) == 0:
            return 0
        total_reward = np.dot(self.goal_rewards, np.array([self.discount ** i for i in range(len(self.goal_rewards))]))
        if (self.goal_rewards[-1] - self.init_goal_reward) > 0 or self.init_goal_reward == 0:  # if we make progress towards the goal
            total_reward += np.dot(self.game_rewards, np.array([self.discount ** i for i in range(len(self.game_rewards))]))
        if self.win:
            total_reward += self.win_reward
        elif self.lose:
            total_reward -= self.win_reward
        return total_reward

    def add_child(self, info, id):
        child = Node(id, self.action_space, self, info, self.init_goal_reward, self.depth+1, self.discount)
        if info['action'] not in self.children.keys():
            self.children[info['action']] = []
        self.children[info['action']].append(child)
        return child

    def sample_action(self):
        sampled_actions = set(list(self.children.keys()))
        available_actions = self.available_actions - sampled_actions
        if len(available_actions) == 0:
            available_actions = self.available_actions
        return np.random.choice(sorted(available_actions))

    def remove_action(self, action):
        if action not in self.children.keys() and action in self.available_actions:
            if self.id == 0:
                stop = 1
            self.available_actions.remove(action)
        if len(self.available_actions) == 0:
            # this node is a dead-end
            self.dead = True
            # update parent available actions too
            if self.parent is not None:
                self.parent.remove_action(self.actions[-1])


class IteratedWidthRollout:
    def __init__(self, hidden_state, prev_state, state, mental_model, reward_function, planning_horizon, time_tracker, params):
        self.params = params
        self.verbose = params['verbose']
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.rank
        self.size = self.comm.size
        self.time_tracker = time_tracker
        self.reward_function = reward_function
        self.mental_model = mental_model
        self.planning_horizon = planning_horizon
        self.hidden_state = hidden_state
        self.is_stochastic = mental_model.is_stochastic  # whether the mental model is stochastic or deterministic
        self.n_expansions = 1 if self.is_stochastic else 1
        self.action_space = self.params['true_game_info']['valid_actions']
        self.budget = params['agent']['planner']['budget']
        self.time_budget = params['agent']['planner']['time_budget']
        self.discount = params['agent']['planner']['discount']
        self.null_action = self.params['true_game_info']['null_action']
        self.stickiness = params['agent']['planner']['stickiness']
        self.prev_state = prev_state
        self.state = state
        self.win_reward = 100

    def scatter(self):
        # we share the root node and the novelty graph?

        if self.rank == 0:

            n_steps = len(self.to_expand) * len(self.action_space)
            n_per_rank = n_steps // self.size
            input_per_rank = [dict() for _ in range(self.size)]
            counts = dict(zip(range(self.size), [0 for _ in range(self.size)]))
            for i_node, node in enumerate(self.to_expand):
                node = self.to_expand[i_node]
                for i_act in range(len(self.action_space)):
                    idx = i_node * len(self.action_space) + i_act
                    if idx < n_per_rank * self.size:
                        i_rank = idx // n_per_rank
                    else:
                        i_rank = idx - (n_per_rank * self.size)
                    if node.id not in input_per_rank[i_rank].keys():
                        input_per_rank[i_rank][node.id] = dict(node=node, actions=[])
                    input_per_rank[i_rank][node.id]['actions'].append(self.action_space[i_act])
                    counts[i_rank] += 1
        else:
            input_per_rank = None
        if self.size > 1:
            inputs = self.comm.scatter(input_per_rank, root=0)
        else:
            inputs = input_per_rank[0]
        return inputs


    def run(self):
        self.node_registry = dict()
        self.current_node_id = 0
        _, init_goal_reward, _ = self.reward_function.eval(self.prev_state, self.state)
        binary_rep = self.mental_model.compute_binary_rep(self.hidden_state, self.state)
        info = dict(hidden_state=self.hidden_state, state=self.state, prev_state=self.prev_state, binary_rep=binary_rep)
        self.novelty_tracker = [binary_rep]
        self.root = Node(self.current_node_id, self.action_space, None, info, init_goal_reward, discount=self.discount)  # create root node
        self.node_registry[self.current_node_id] = self.root
        self.current_node_id += 1


        simulated_steps = 0
        dropped = 0
        best_node = None
        over = False
        t_init = time.time()
        self.wining_node = None
        self.goal_node = None
        while not over:
            if False: #time.time() - t_init > self.time_budget:
                break
            # start from root node
            node = self.root
            if node.dead:
                break
            depth = 0
            self.mental_model.set_state(hidden_state=node.hidden_state, state=node.state)  # set the hidden state
            while True:
                if False: #time.time() - t_init > self.time_budget:
                    break
                # sample action
                depth += 1
                if depth > self.planning_horizon:
                    break
                action = node.sample_action()
                if len(self.novelty_tracker) <= depth:
                    self.novelty_tracker.append(self.novelty_tracker[-1].copy())
                # run the step forward
                isOver, obs, new_game_rew, goal_reward, goal_reached, new_sim_steps = self.run_step(self.mental_model, action, self.reward_function, node.state)
                simulated_steps += new_sim_steps
                # compute feature representation and aggregate results
                hidden_state = self.mental_model.get_state(return_orientation=True)
                binary_rep = self.mental_model.compute_binary_rep(hidden_state, obs['state'])
                results = dict(parent_id=node.id, action=action, goal_reward=goal_reward, game_rewards=new_game_rew, done=isOver, win=obs['won'],
                            goal_reached=goal_reached, prev_state=node.state, state=obs['state'], hidden_state=hidden_state, binary_rep=binary_rep,
                            simulated_steps=new_sim_steps)

                # is the state novel?
                mem = self.novelty_tracker[depth - 1][np.argwhere(binary_rep == 1).flatten()]
                is_novel = np.any(mem == 0)
                if is_novel:
                    # print('novel', node.id, action, binary_rep.sum())
                    for i_depth in range(depth, len(self.novelty_tracker)):
                        self.novelty_tracker[i_depth] = np.logical_or(self.novelty_tracker[i_depth], binary_rep)
                    child_node = self.node_registry[results['parent_id']].add_child(results, self.current_node_id)
                    self.node_registry[self.current_node_id] = child_node
                    node = child_node
                    if best_node is None or child_node.total_reward > best_node.total_reward:
                        best_node = child_node
                    self.current_node_id += 1
                    if isOver or goal_reached:
                        if results['win']:
                            if self.wining_node is None:
                                self.wining_node = (depth, self.current_node_id)
                            elif depth < self.wining_node[0]:
                                self.wining_node = (depth, self.current_node_id)
                        elif results['goal_reached']:
                            if self.goal_node is None:
                                self.goal_node = (depth, self.current_node_id)
                            elif depth < self.goal_node[0]:
                                self.goal_node = (depth, self.current_node_id)
                        break
                else:
                    # print('not novel', node.id, action, binary_rep.sum())
                    # remove that action from available one
                    node.remove_action(action)
                    break
            print(depth)
        if self.rank == 0:
            best_sim_results = dict(game_rewards=best_node.game_rewards,
                                    goal_rewards=best_node.goal_rewards,
                                    selection_reward=best_node.total_reward,
                                    total_goal_reward=np.sum(best_node.goal_rewards),
                                    actions=best_node.actions[:self.planning_horizon],
                                    total_game_reward=np.sum(best_node.game_rewards),
                                    success=best_node.win,
                                    failure=best_node.lose)
        else:
            best_sim_results = None



        #     if self.verbose and self.rank==0:
        #         print(f'IW progress\n'
        #               f'  > {self.current_node_id} / {len(self.binary_rep_memory)} ({int(self.current_node_id/len(self.binary_rep_memory)*100)}%) explored\n'
        #               f'  > depth {depth},\n'
        #               f'  > frontier size: {len(self.to_expand)}\n'
        #               f'  > dropped: {dropped}\n')
        #     outputs = dict()
        #     # run simulation
        #     for node_id, node_info in inputs.items():
        #         outputs[node_id] = dict()
        #         node = node_info['node']
        #         actions = node_info['actions']
        #         for action in actions:
        #             self.mental_model.set_state(hidden_state=node.hidden_state, state=node.state)  # set the hidden state
        #             isOver, obs, new_game_rew, goal_reward, goal_reached, new_sim_steps = self.run_step(self.mental_model, action, self.reward_function, node.state)
        #             # process outputs
        #             # process state
        #             hidden_state = self.mental_model.get_state(return_orientation=True)
        #             binary_rep = self.mental_model.compute_binary_rep(hidden_state, obs['state'])
        #             outputs[node_id][action] = dict(parent_id=node.id, action=action, goal_reward=goal_reward, game_rewards=new_game_rew, done=isOver, win=obs['won'],
        #                                             goal_reached=goal_reached, prev_state=node.state, state=obs['state'], hidden_state=hidden_state, binary_rep=binary_rep,
        #                                             simulated_steps=new_sim_steps)
        #
        #     if self.size > 1:
        #         outputs = self.comm.gather(outputs, root=0)
        #     else:
        #         outputs = [outputs]
        #     self.to_expand = []
        #
        #     # integrate results
        #     best_node = None
        #     if self.rank == 0:
        #         # grow the tree
        #         np.random.shuffle(outputs)
        #         for output in outputs:
        #             keys = list(output.keys())
        #             np.random.shuffle(keys)
        #             for node_id in keys:
        #                 node_info = output[node_id]
        #                 actions = list(node_info.keys())
        #                 np.random.shuffle(actions)
        #                 for action in actions:
        #                     results = node_info[action]
        #                     simulated_steps += results['simulated_steps']
        #                     binary_rep = results['binary_rep']
        #                     mem = self.binary_rep_memory[np.argwhere(binary_rep == 1).flatten()]
        #                     is_novel = np.any(mem == 0)
        #                     self.binary_rep_memory = np.logical_or(self.binary_rep_memory, binary_rep)
        #                     if is_novel:
        #                         child_node = self.node_registry[results['parent_id']].add_child(results, self.current_node_id)
        #                         self.node_registry[self.current_node_id] = child_node
        #                         self.to_expand.append(child_node)
        #                         if best_node is None or child_node.total_reward > best_node.total_reward:
        #                             best_node = child_node
        #                         if child_node.win:
        #                             done = True
        #                             reason = 'found wining state'
        #                         elif child_node.goal_reached:
        #                             done = True
        #                             reason = 'found goal state'
        #                         self.current_node_id += 1
        #                     dropped += 1
        #         # check if we're done
        #         if not done:
        #             if (time.time() - t_init) > self.time_budget:
        #                 done = True
        #                 reason = 'timeout'
        #             elif len(self.to_expand) == 0:
        #                 done = True
        #                 reason = 'searched all tree without result'
        #     done = self.comm.bcast(done, root=0)
        #     depth += 1
        #
        # if self.rank == 0:
        #     best_sim_results = dict(game_rewards=best_node.game_rewards,
        #                             goal_rewards=best_node.goal_rewards,
        #                             selection_reward=best_node.total_reward,
        #                             total_goal_reward=np.sum(best_node.goal_rewards),
        #                             actions=best_node.actions[:self.planning_horizon],
        #                             total_game_reward=np.sum(best_node.game_rewards),
        #                             success=best_node.win,
        #                             failure=best_node.lose, reason=reason)
        # else:
        #     best_sim_results = None
        return best_sim_results, simulated_steps

    def get_fresh_reward_func(self):
        return self.reward_function.copy()

    def run_step(self, mental_model, action, reward_func, prev_state, render=False):
        game_rewards = []
        simulated_steps = 0
        isOver = False
        # plan for a given planning horizon, stop if you reach the end (either you die or timelimit)
        n_steps_to_run = mental_model.get_steps_to_run(action)
        for _ in range(n_steps_to_run):
            self.time_tracker.tic('simulate_env_step')
            obs, reward, isOver, truncated = self.mental_model.step(action)
            self.time_tracker.toc('simulate_env_step')
            if render: self.mental_model.render()
            game_rewards.append(reward)
            # print(f'new reward: {reward}')
            action = self.null_action
            simulated_steps += 1
        self.time_tracker.tic('simulate_rew')
        goal_reached, goal_reward = reward_func.eval(prev_state, obs['state'])[:2]
        self.time_tracker.toc('simulate_rew')
        return isOver, obs, game_rewards, goal_reward, goal_reached, simulated_steps




    def simulate(self, hidden_state, actions, prev_state, state, init_goal_reward, render=False, debug=False):
        assert len(actions) > 0
        self.time_tracker.tic('simulate')
        self.time_tracker.tic('simulate_set')
        self.mental_model.set_state(hidden_state=hidden_state, state=state)  # set the hidden state once

        # print(f'Starting new simulation with score: {self.mental_model.env.unwrapped.game.score}')
        if render: self.mental_model.render()
        game_rewards = []
        goal_rewards = []
        success, failure = False, False
        remaining_steps = 0
        simulated_steps = 0
        reward_func = self.get_fresh_reward_func()
        self.time_tracker.toc('simulate_set')
        for i_action, action in enumerate(actions):
            isOver, obs, new_game_rew, goal_reward, goal_reached, new_sim_steps = self.run_step(self.mental_model, action, reward_func, prev_state, render)
            prev_state = obs['state']
            simulated_steps += new_sim_steps
            game_rewards += new_game_rew
            goal_rewards.append(goal_reward)
            if debug: time.sleep(1)
            if isOver or goal_reached:
                remaining_steps = len(actions) - (i_action + 1)
                break

        self.time_tracker.tic('simulate_wrapup')
        total_game_reward = np.sum(game_rewards)
        total_goal_reward = np.sum(goal_rewards)
        total_selection_reward = total_goal_reward
        if goal_rewards[-1] - init_goal_reward > 0 or init_goal_reward == 0:  # if we make progress towards the goal
            total_selection_reward += total_game_reward
        if obs['won']:
            total_selection_reward += self.win_reward * remaining_steps
            success = True
        elif isOver:
            total_selection_reward -= self.win_reward
            failure = True
        elif goal_reached:
            total_selection_reward += goal_rewards[-1] * remaining_steps
        simulation_results = dict(game_rewards=game_rewards,
                                  goal_rewards=goal_rewards,
                                  goal_rewards_diff=list(np.array(goal_rewards) - init_goal_reward),
                                  actions=list(actions),
                                  simulated_steps=simulated_steps,
                                  failure=failure,
                                  success=success,
                                  selection_reward=total_selection_reward,
                                  total_goal_reward=total_goal_reward,
                                  total_game_reward=total_game_reward)
        self.time_tracker.toc('simulate_wrapup')
        self.time_tracker.toc('simulate')
        return simulation_results


