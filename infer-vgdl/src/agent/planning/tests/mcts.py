import time
import numpy as np


class Node:
    def __init__(self, env_output, parent=None):
        self.hidden_state = env_output['hidden_state']
        self.terminal = env_output['done']
        self.game_reward = env_output['reward']
        self.goal_reward = env_output['goal_reward']
        self.success = env_output['won']
        self.state = env_output['state']
        self.parent = parent
        self.children = []
        self.children_by_actions = dict()
        self.total_rewards = 0
        self.visits = 0

class MCTS:
    def __init__(self, hidden_state, prev_state, state, mental_model, value_function, params):
        self.params = params
        self.value_function = value_function
        self.mental_model = mental_model
        self.hidden_state = hidden_state
        self.is_stochastic = self.mental_model.is_stochastic  # whether the mental model is stochastic or deterministic
        self.n_expansions = 3 if self.is_stochastic else 1
        self.mcts_exploration_param = self.params['agent']['planner']['mcts_exploration_param']
        self.action_space = self.params['true_game_info']['valid_actions']
        self.budget = params['agent']['planner']['budget']
        self.win_reward = 10
        goal_reached, goal_reward = self.value_function.eval(prev_state, state)
        env_output = dict(hidden_state=hidden_state, state=state, done=False, won=False, reward=0, goal_reward=goal_reward)
        self.root = Node(env_output)

    def fully_expanded(self, node):
        for a in self.action_space:
            if a not in node.children_by_actions.keys() or len(node.children_by_actions[a]) < self.n_expansions:
                return False
        else:
            return True
    def select_node(self, node):
        if not node.terminal and not self.fully_expanded(node):
            return node
        elif node.terminal:
            return None
        else:
            children = node.children.copy()
            while len(children) > 0:
                best_child_id = self.best_uct(children)
                selected_node = self.select_node(children[best_child_id])
                if selected_node:
                    # if a good node has been found, let's stop there
                    return selected_node
                else:
                    # if the node led to dead-ends (eg it's terminal or all its children are terminal), remove it from the list and try another
                    children.pop(best_child_id)
            # if none of the children worked, return None and explore somewhere else
            return None


    def run(self):
        success_once = False
        highest_score = - np.inf
        for i_step in range(self.budget):
            t_init_0 = time.time()

            print(i_step)
            node = self.root

            # select a node
            t_init = time.time()
            node = self.select_node(node)
            print('select', time.time() - t_init)

            if node is None:
                # the tree has been fully explored
                break

            # Expansion
            t_init = time.time()
            self.expand(node)
            node = np.random.choice(node.children)  # Select a random child for simulation
            print('expand', time.time() - t_init)

            # Simulation
            t_init = time.time()
            self.expand(node)
            success, result, node = self.simulate(node)
            success_once = success_once or success
            if result > highest_score:
                highest_score = result
            print('simulate', time.time() - t_init)
            # print(result)

            # Backpropagation
            t_init = time.time()
            self.backpropagate(node, result)
            print('backprop', time.time() - t_init)
            print('total', time.time() - t_init_0)

            stop = 1

        if not self.is_stochastic:
            return success_once, highest_score, self.best_actions(self.root)
        else:
            return success_once, highest_score, self.best_action(self.root)

    def best_actions(self, node, actions=[]):
        if node is None:
            return actions[:-1]
        elif node.terminal:
            return  actions

        best_node = None
        best_score = - np.inf
        best_action = None
        for a, a_children in node.children_by_actions.items():
            a_scores = []
            for n in a_children:
                if n.visits > 0:
                    a_scores.append(n.total_rewards / n.visits)
                else:
                    a_scores.append(0)
            a_score = np.mean(a_scores)
            if a_score > best_score:
                best_score = a_score
                best_node = a_children[np.argmax(a_scores)]
                best_action = a
        actions.append(best_action)
        return self.best_actions(best_node, actions)

    def best_action(self, node):
        actions = []
        action_scores = []
        for a, a_children in node.children_by_actions.items():
            action_scores.append(np.mean([n.total_rewards / n.visits for n in a_children]))
            actions.append(a)
        return actions[np.argmax(action_scores)]

    def simulate(self, node):
        total_reward = 0
        success = False
        goal_rewards = []
        if node.terminal:
            done = True
            won = node.success
        else:
            self.mental_model.set_state(hidden_state=node.hidden_state)  # set the hidden state once
            prev_state = node.state
            for i_step in range(self.mental_model.planning_horizon):
                # plan for a given planning horizon, stop if you reach the end (either you die or timelimit)
                action = np.random.choice(self.action_space)
                env_output = self.mental_model.simulate(action, hidden_state=None)  # do not set the state here
                goal_reached, goal_reward = self.value_function.eval(prev_state, env_output['state'])
                env_output['goal_reward'] = goal_reward
                child_node = Node(env_output, node)
                if action not in node.children_by_actions.keys():
                    node.children_by_actions[action] = []
                node.children_by_actions[action].append(child_node)
                node.children.append(child_node)
                node = child_node
                total_reward += env_output['reward']
                goal_rewards.append(goal_reward)
                prev_state = env_output['state']
                if env_output['done']:
                    break
            done = env_output['done']
            won = env_output['won']
        total_reward += np.mean(goal_rewards)
        if won:
            total_reward += self.win_reward
            success = True
        elif done:
            total_reward -= self.win_reward
        return success, total_reward, node


    def expand(self, node):
        for action in self.action_space:
            if action not in node.children_by_actions.keys():
                node.children_by_actions[action] = []
            prev_state = node.state
            for _ in range(self.n_expansions):
                env_output = self.mental_model.simulate(action, node.hidden_state)
                goal_reached, goal_reward = self.value_function.eval(prev_state, env_output['state'])
                env_output['goal_reward'] = goal_reward
                child_node = Node(env_output, node)
                node.children_by_actions[action].append(child_node)
                node.children.append(child_node)

    def backpropagate(self, node, result):
        while node is not None:
            node.visits += 1
            node.total_rewards += result
            node = node.parent

    def best_uct(self, children):
        best_value = float('-inf')
        best_node_id = None

        total_visits_of_parent = sum(child.visits for child in children)

        for i_child, child in enumerate(children):
            # Exploitation: average reward of the node
            exploitation_value = child.total_rewards / child.visits if child.visits > 0 else 0
            # Exploration: encourages exploring less visited nodes
            exploration_value = np.sqrt(np.log(total_visits_of_parent) / child.visits) if child.visits > 0 else float('inf')
            # UCT value
            uct_value = exploitation_value + self.mcts_exploration_param * exploration_value
            if uct_value > best_value:
                best_value = uct_value
                best_node_id = i_child
        return best_node_id
