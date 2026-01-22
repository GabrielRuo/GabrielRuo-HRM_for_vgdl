import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats  # Add this to your imports
from src.utils import get_repo_path

repo_path = get_repo_path()

path = repo_path + "/results/traj_analysis/"
conditions = ["machine_human_feedback", "human_human_feedback_video"]

with open(path + "my_message_features.json", "r") as f:
    message_features = json.load(f)

mappings = dict()
with open(repo_path + "/data_input/subject_and_seed_machine_feedback.json", 'r') as f:
    mappings['human_machine_feedback_video'] = json.load(f)
with open(repo_path + "/data_input/subject_and_seed_human_feedback.json", 'r') as f:
    mappings['human_human_feedback_video'] = json.load(f)

when_ids = ["life", "level_episode", "level_step", "life_step", "total_episode", "total_step", "episode_step", "level"]

linewidth = 4
colors = [[0, 0.447, 0.7410], [0.85, 0.325, 0.098], [0.466, 0.674, 0.188], [0.929, 0.694, 0.125],
          [0.494, 0.1844, 0.556], [0.3010, 0.745, 0.933], [0.635, 0.078, 0.184], 'deeppink', 'dimgray', 'teal']
plt.rcParams['axes.linewidth'] = 4  # Change the linewidth value as desired
plt.rcParams.update({'font.size': 25})  # Change the font size value as desired

# studies = dict(avoidGeorge=[dict(msg_key="dynamics_lose_lightblue_kills",
#                                  traj_key="avoidGeorge_touch_george",
#                                  traj_metric_type="count",
#                                  description="if msg mentions george kills you,\nnumber of times it happens"),
#                             dict(msg_key="dynamics_lose_lightblue_kills",
#                                  traj_key="avoidGeorge_touch_george",
#                                  traj_metric_type="total_step",
#                                  description="if msg mentions george kills you,\nnumber of steps before this happens (if ever)"),
#                             dict(msg_key="dynamics_lose_lightblue_kills",
#                                  traj_key="avoidGeorge_touch_george",
#                                  traj_metric_type="total_episode",
#                                  description="if msg mentions george kills you,\nnumber of episodes before this happens (if ever)"),
#                             dict(msg_key=[7],
#                                  traj_key="avoidGeorge_touch_quiet",
#                                  traj_metric_type="count_3",
#                                  description='msg error : "You will lose if any of the figures hit you",\nnumber of contact with object "quiet" (inoffensive) in the first 3 episodes',
#                                  ),
#                             # dict(msg_key=[8],
#                             #      traj_key="avoidGeorge_shoot_quiet",
#                             #      traj_metric_type="count",
#                             #      description='msg error: "Use the brown spacebar to turn the green squares back to purple",\nnumber of tentative to shoot "quiet" in the first 5 episodes',
#                             #      ),
#                             dict(msg_key='dynamics_ally',
#                                  traj_key="avoidGeorge_shoot_kennel",
#                                  traj_metric_type="level_2_level_step",
#                                  description='if msg mentions you can spawn an ally,\nnumber of steps before it happens for the first time in episodes where the ally is present',
#                                  ),
#                             ],
#                beesAndBirds=[dict(msg_key="dynamics_lose_yellow",
#                                   traj_key="beesAndBirds_killed_bees",
#                                   traj_metric_type="count",
#                                   description="if msg mentions bees kill you,\nnumber of times it happens"),
#                              dict(msg_key="dynamics_lose_orange",
#                                   traj_key="beesAndBirds_killed_obstacle",
#                                   traj_metric_type="count",
#                                   description="if msg mentions obstacles kill you,\nnumber of times it happens"),
#                              ],
#                # preconditions=[dict(msg_key="dynamics_lose_green_kills",
#                #                     traj_key="preconditions_killed_poison",
#                #                     traj_metric_type="count",
#                #                     description="if msg mentions poison may kill you,\nnumber of times it happens"),
#                #                dict(msg_key="dynamics_white_protects",
#                #                     traj_key="preconditions_collects_medicine",
#                #                     traj_metric_type="total_step",
#                #                     description="if msg mentions collecting medicine lets you pass through poison,\nnumber of steps before first medicine collection"),
#                #                ],
#                relational=[dict(msg_key="dynamics_lose_white",
#                                 traj_key="relational_killed_poison",
#                                 traj_metric_type="count",
#                                 description="if msg mentions poison kills you,\nnumber of times it happens"),
#                            dict(msg_key="dynamics_red",
#                                 traj_key="relational_converts_converter1_fire",
#                                 traj_metric_type="level_1_level_step",
#                                 description="if msg mentions tool #1,\nnumber of steps before it is used after it appears"),
#                            dict(msg_key="dynamics_pink",
#                                 traj_key="relational_converts_converter3_box",
#                                 traj_metric_type="level_3_level_step",
#                                 description="if msg mentions tool #3,\nnumber of steps before it is used after it appears"),
#                            dict(msg_key="dynamics_purple",
#                                 traj_key="relational_converts_converter2_fire",
#                                 traj_metric_type="level_2_level_step",
#                                 description="if msg mentions tool #2,\nnumber of steps before it is used after it appears"),
#                            ],
#                jaws=[dict(msg_key="dynamics_lose_orange",
#                                traj_key="jaws_killed_shark",
#                                traj_metric_type="count",
#                                description="if msg mentions shark kills you,\nnumber of times it happens"),
#                      dict(msg_key="dynamics_lose_brown",
#                           traj_key="jaws_killed_whale",
#                           traj_metric_type="count",
#                           description="if msg mentions whale kills you,\nnumber of times it happens"),
#                      # dict(msg_key="dynamics_lose_pink",
#                      #      traj_key="jaws_killed_piranha",
#                      #      traj_metric_type="count",
#                      #      description="if msg mentions piranha kills you,\nnumber of times it happens"),
#                      ],
#                aliens=[dict(msg_key="dynamics_lose_red",
#                             traj_key="aliens_killed_bomb",
#                             traj_metric_type="count",
#                             description="if msg mentions bombs kill you,\nnumber of times it happens"),
#                        # dict(msg_key="dynamics_lose_pink",
#                        #      traj_key="aliens_shoots_alien",
#                        #      traj_metric_type="total_step",
#                        #      description="if msg mentions aliens must be killed,\nnumber of steps before this happens for the first time"),
#                        # dict(msg_key=[11],
#                        #      traj_key="aliens_shoots_portal",
#                        #      traj_metric_type="count",
#                        #      description='msg error: "use spacebar to shoot the orange tiles",\nnumber of times it happens'),
#                        ],
#                portals=[dict(msg_key="dynamics_lose_green",
#                              traj_key="portals_killed_sitting",
#                              traj_metric_type="count",
#                              description="if msg mentions 'sitting' object can kill you,\nnumber of times it happens"),
#                         dict(msg_key="dynamics_lose_red",
#                              traj_key="portals_killed_horizontal",
#                              traj_metric_type="count",
#                              description="if msg mentions 'horizontal' object can kill you,\nnumber of times it happens"),
#                         dict(msg_key="dynamics_lose_pink",
#                              traj_key="portals_killed_vertical",
#                              traj_metric_type="count",
#                              description="if msg mentions 'vertical' object can kill you,\nnumber of times it happens"),
#                         # dict(msg_key=[4, 11],
#                         #      traj_key="portals_teleports",
#                         #      traj_metric_type="count",
#                         #      description='msg error: "Avoid the light orange, [..] and gold [portals] as much as possible as it will kill you."\nnumber of steps before the agent teleports for the first time'),
#                         # dict(msg_key="dynamics_portals",
#                         #      traj_key="portals_teleports",
#                         #      traj_metric_type="total_step",
#                         #      description="if msg mentions you can teleport through blue,\nnumber of steps before this happens for the first time"),
#                         ],
#                pushBoulders=[dict(msg_key="dynamics_lose_orange",
#                                   traj_key="pushBoulders_killed_poison1",
#                                   traj_metric_type="count",
#                                   description="if msg mentions poison1 object can kill you,\nnumber of times it happens"),
#                              dict(msg_key="dynamics_lose_pink",
#                                   traj_key="pushBoulders_killed_poison2",
#                                   traj_metric_type="count",
#                                   description="if msg mentions poison2 object can kill you,\nnumber of times it happens"),
#                              # dict(msg_key="dynamics_push_green",
#                              #      traj_key="pushBoulders_pushes_box1",
#                              #      traj_metric_type="total_step",
#                              #      description="if msg mentions box can (and should) be pushed,\nnumber of steps before this happens for the first time"),
#                              ],
#                plaqueAttack=[
#                             # dict(msg_key="dynamics_brown",
#                             #       traj_key="plaqueAttack_shoots_burger",
#                             #       traj_metric_type="total_step",
#                             #       description="if msg mentions burgers can be shot,\nnumber of steps before this happens for the first time"),
#                              dict(msg_key="dynamics_orange",
#                                   traj_key="plaqueAttack_shoots_hotdog",
#                                   traj_metric_type="total_step",
#                                   description="if msg mentions hotdogs can be shot,\nnumber of steps before this happens for the first time"),
#                              dict(msg_key="dynamics_convert_yellow",
#                                   traj_key="plaqueAttack_converts_deadMolarInf",
#                                   traj_metric_type="total_step",
#                                   description="if msg mentions you can convert back deadMolarInf,\nnumber of steps before this happens for the first time"),
#                              dict(msg_key="dynamics_convert_yellow",
#                                   traj_key="plaqueAttack_converts_deadMolarInf",
#                                   traj_metric_type="count",
#                                   description="if msg mentions you can convert back deadMolarInf,\nnumber of times it happens"),
#                              # dict(msg_key="dynamics_convert_red",
#                              #      traj_key="plaqueAttack_converts_deadMolarSup",
#                              #      traj_metric_type="total_step",
#                              #      description="if msg mentions you can convert back deadMolarSup,\nnumber of steps before this happens for the first time"),
#                              # dict(msg_key="dynamics_convert_red",
#                              #      traj_key="plaqueAttack_converts_deadMolarSup",
#                              #      traj_metric_type="count",
#                              #      description="if msg mentions you can convert back deadMolarSup,\nnumber of times it happens"),
#                              ],
#                missile_command=[
#                    # dict(msg_key="dynamics_red",
#                    #                   traj_key="missile_command_kills_incoming_slow",
#                    #                   traj_metric_type="total_step",
#                    #                   description="if msg mentions you can shoot slow missiles,\nnumber of steps before this happens for the first time"),
#                    #              dict(msg_key="dynamics_yellow",
#                    #                   traj_key="missile_command_kills_incoming_fast",
#                    #                   traj_metric_type="level_1_level_step",
#                    #                   description="if msg mentions you can shoot fast missiles,\nnumber of steps before this happens for the first time"),
#                                 dict(msg_key=[8, 19],
#                                      traj_key="missile_command_touch_incoming_slow",
#                                      traj_metric_type="total_step",
#                                      description='msg error: "make contact with as many falling gold or red cubes as possible",\nnumber of steps before this happens for the first time'),
#                                 dict(msg_key=[8, 19],
#                                      traj_key="missile_command_touch_incoming_fast",
#                                      traj_metric_type="level_1_level_step",
#                                      description='msg error: "make contact with as many falling gold or red cubes as possible",\nnumber of steps before this happens for the first time'),
#                                 ],
#                )

studies = dict(avoidGeorge=[dict(msg_key="dynamics_lose_lightblue_kills",
                                 traj_key="avoidGeorge_touch_george",
                                 traj_metric_type="count",
                                 description="if msg mentions george kills you,\n# of times it happens"),
                            dict(msg_key=[7],
                                 traj_key="avoidGeorge_touch_quiet",
                                 traj_metric_type="count_3",
                                 description='(error)\n"you lose if any of the figures hit you",\n# contact with "quiet" (inoffensive) in ep 1-3',
                                 ),
                            ],
               # beesAndBirds=[
               #               dict(msg_key="dynamics_lose_orange",
               #                    traj_key="beesAndBirds_killed_obstacle",
               #                    traj_metric_type="count",
               #                    description="if msg mentions obstacles kill you,\nnumber of times it happens"),
               #               ],
               relational=[dict(msg_key="dynamics_lose_white",
                                traj_key="relational_killed_poison",
                                traj_metric_type="count",
                                description="if msg mentions poison kills you,\n# of times it happens"),
                           dict(msg_key="dynamics_red",
                                traj_key="relational_converts_converter1_fire",
                                traj_metric_type="level_1_level_step",
                                description="if msg mentions tool #1,\n# of steps before it is used after it appears"),
                           # dict(msg_key="dynamics_pink",
                           #      traj_key="relational_converts_converter3_box",
                           #      traj_metric_type="level_3_level_step",
                           #      description="if msg mentions tool #3,\nnumber of steps before it is used after it appears"),
                           dict(msg_key="dynamics_purple",
                                traj_key="relational_converts_converter2_fire",
                                traj_metric_type="level_2_level_step",
                                description="if msg mentions tool #2,\n# of steps before it is used after it appears"),
                           ],
               jaws=[
                     dict(msg_key="dynamics_lose_brown",
                          traj_key="jaws_killed_whale",
                          traj_metric_type="count",
                          description="if msg mentions whale kills you,\n# of times it happens"),
                     ],
               aliens=[dict(msg_key="dynamics_lose_red",
                            traj_key="aliens_killed_bomb",
                            traj_metric_type="count",
                            description="if msg mentions bombs kill you,\n# of times it happens"),
                       ],
               # pushBoulders=[dict(msg_key="dynamics_lose_orange",
               #                    traj_key="pushBoulders_killed_poison1",
               #                    traj_metric_type="count",
               #                    description="if msg mentions poison1 object can kill you,\nnumber of times it happens"),
               #               ],
               plaqueAttack=[
                   # dict(msg_key="dynamics_brown",
                   #       traj_key="plaqueAttack_shoots_burger",
                   #       traj_metric_type="total_step",
                   #       description="if msg mentions burgers can be shot,\nnumber of steps before this happens for the first time"),
                   # dict(msg_key="dynamics_orange",
                   #      traj_key="plaqueAttack_shoots_hotdog",
                   #      traj_metric_type="total_step",
                   #      description="if msg mentions hotdogs can be shot,\nnumber of steps before this happens for the first time"),
                   dict(msg_key="dynamics_convert_yellow",
                        traj_key="plaqueAttack_converts_deadMolarInf",
                        traj_metric_type="total_step",
                        description="\nif msg mentions deadMolarInf conversions,\n# of steps before first occurrence"),
                   # dict(msg_key="dynamics_convert_yellow",
                   #      traj_key="plaqueAttack_converts_deadMolarInf",
                   #      traj_metric_type="count>0",
                   #      description="if msg mentions you can convert back deadMolarInf,\nfraction of players for which it happens"),
               ],
               )

with open(repo_path + "data_input/subject_and_seed_human_feedback.json", 'r') as f:
    human_subject_mapping = json.load(f)

with open(repo_path + "data_input/subject_and_seed_no_feedback.json", 'r') as f:
    machine_subject_mapping = json.load(f)


def get_seeds(msg_key, msg_data):
    tags = msg_data['tags']
    if isinstance(msg_key, str):
        assert msg_key in tags
        seeds = dict(true=[], false=[])
        for seed, seed_data in msg_data.items():
            if seed == 'tags':
                continue
            if seed_data['answers'][tags.index(msg_key)] == '1':
                seeds['true'].append(seed)
            else:
                seeds['false'].append(seed)
    else:
        assert isinstance(msg_key, list)
        if isinstance(msg_key[0], int):
            seeds = dict(true=[str(seed) for seed in msg_key], false=[seed for seed in msg_data.keys() if seed != 'tags' and int(seed) not in msg_key])
        else:
            stop = 1
            assert False
    return seeds

def get_scores(game, study, two_traj_data, msg_data):
    seeds = get_seeds(study['msg_key'], msg_data)
    results = dict(machine_true=[], human_false=[], human_true=[], machine_false=[])
    for player, traj_data in zip(['machine', 'human'], two_traj_data):
        for split in ['true', 'false']:
            for seed in seeds[split]:
                if player == 'human':
                    parent_hash = machine_subject_mapping[game]['seed2subject'][seed]
                    human_hash = human_subject_mapping[game]['prev_subject2subject'][parent_hash]
                    seed = human_hash
                data = traj_data[seed]['whens'][study['traj_key']]
                if 'count' in study['traj_metric_type']:
                    if ">" in study['traj_metric_type']:
                        at_least = int(study['traj_metric_type'].split('>')[-1])
                        value = 1 if len(data) > at_least else 0
                    elif '_' in study['traj_metric_type']:
                        first_n = int(study['traj_metric_type'].split('_')[-1])
                        value = len([d for d in data if d[when_ids.index('total_episode')] < (first_n - 1)])
                    else:
                        first_n = np.inf
                        value = len([d for d in data if d[when_ids.index('total_episode')] < (first_n - 1)])

                elif len(data) == 0:
                    value = np.nan
                elif study['traj_metric_type'][:6] == 'level_':
                    level = int(study['traj_metric_type'].split('_')[1])
                    rest = '_'.join(study['traj_metric_type'].split('_')[2:])
                    data = [d for d in data if d[when_ids.index('level') == level]]
                    value = data[0][when_ids.index(rest)]
                else:
                    value = data[0][when_ids.index(study['traj_metric_type'])]
                results[f"{player}_{split}"].append(value)
    max_value = np.max([np.nanmax(vals) for vals in results.values()])
    for key in results.keys():
        inds = np.argwhere(np.isnan(np.array(results[key]))).flatten()
        for i in inds:
            results[key][i] = max_value
    return results


# def plot_studies(game, traj_data, msg_data, game_studies):
#     n_studies = len(game_studies)
#     n_rows = int(np.ceil(n_studies / 4))
#     n_cols = min(4, n_studies)
#     fig, axs = plt.subplots(n_rows, n_cols, figsize=(30, 20))
#     i = 0
#     for i_row in range(n_rows):
#         for i_col in range(n_cols):
#             if i < len(game_studies):
#                 study = game_studies[i]
#                 scores = get_scores(game, study, traj_data, msg_data)
#                 if n_rows == 1:
#                     if n_cols == 1:
#                         success = plot_bar_with_stats(axs, scores, study['description'])
#                     else:
#                         success = plot_bar_with_stats(axs[i_col], scores, study['description'])
#                 else:
#                     success = plot_bar_with_stats(axs[i_row, i_col], scores, study['description'])
#                 if not success:
#                     print(study, scores)
#                     stop = 1
#                 i += 1
#     plt.tight_layout()
#     plt.savefig(path + f'{game}_study.png')
#     plt.close('all')


def plot_bar_with_stats(ax, data_dict, description, is_first_subplot=False):
    # Calculate means and SEMs for all groups
    machine_true_data = np.array([x for x in data_dict['machine_true'] if not np.isnan(x)])
    machine_false_data = np.array([x for x in data_dict['machine_false'] if not np.isnan(x)])
    human_true_data = np.array([x for x in data_dict['human_true'] if not np.isnan(x)])
    human_false_data = np.array([x for x in data_dict['human_false'] if not np.isnan(x)])

    ns = [len(machine_true_data), len(machine_false_data),
          len(human_true_data), len(human_false_data)]
    total_ns = [len(data_dict['machine_true']), len(data_dict['machine_false']), len(data_dict['human_true']), len(data_dict['human_false'])]

    means, sems = [], []
    for data in [machine_true_data, machine_false_data, human_true_data, human_false_data]:
        if len(data) == 0:
            means.append(0)
            sems.append(0)
        else:
            means.append(np.mean(data))
            sems.append(np.std(data)/np.sqrt(len(data)))

    # Add statistical testing
    machine_pval = stats.ttest_ind(machine_true_data, machine_false_data).pvalue if (len(machine_true_data) > 0 and len(machine_false_data) > 0) else 1.0
    human_pval = stats.ttest_ind(human_true_data, human_false_data).pvalue if (len(human_true_data) > 0 and len(human_false_data) > 0) else 1.0

    # Print p-values
    # print(f"{description}:")
    # print(f"Machine yes vs no: p = {machine_pval:.3f}")
    # print(f"Human yes vs no: p = {human_pval:.3f}")

    # Create bar plot with grouped bars
    x = np.arange(2)  # Two groups: machine and human
    width = 0.45  # Width of bars
    print('\n', description)
    machine_yes, machine_no, human_yes, human_no = means
    print('machine: ', machine_yes, machine_no, (machine_no - machine_yes) / machine_no)
    print('human: ', human_yes, human_no, (human_no - human_yes) / human_no)



    ax.set_title(description, fontweight='bold')
    bars1 = ax.bar(x - width / 2, [means[0], means[2]], width, yerr=[sems[0], sems[2]],
                   color=colors[0], capsize=8, error_kw=dict(elinewidth=5, capthick=5), label='yes' if is_first_subplot else None)
    bars2 = ax.bar(x + width / 2, [means[1], means[3]], width, yerr=[sems[1], sems[3]],
                   color=colors[1], capsize=8, error_kw=dict(elinewidth=5, capthick=5), label='no' if is_first_subplot else None)

    max_height = max(means) + max(sems)

    # Add significance markers
    def add_significance_marker(p_val, x_pos):
        if p_val < 0.001:
            marker = '***'
        elif p_val < 0.01:
            marker = '**'
        elif p_val < 0.05:
            marker = '*'
        else:
            marker = 'ns'

        # Calculate position (centered between the two bars)
        bar_height = max(means[0], means[1]) if x_pos == x[0] else max(means[2], means[3])
        sem_height = max(sems[0], sems[1]) if x_pos == x[0] else max(sems[2], sems[3])
        y_pos = bar_height + sem_height + (max_height * 0.05)  # Adjust the multiplier as needed

        # Add line and text
        ax.plot([x_pos - width / 2, x_pos + width / 2], [y_pos, y_pos], '-k', linewidth=2)
        ax.text(x_pos, y_pos + (max_height * 0.02), marker, ha='center', va='bottom', fontweight='bold')

    # Add markers for both machine and human groups
    # add_significance_marker(machine_pval, x[0])
    # add_significance_marker(human_pval, x[1])

    # Adjust ylim to make room for significance markers

    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels(['machine', 'human'], fontweight='bold')
    # ax.set_yticklabels(fontweight='bold')

    # Add sample size annotations
    annotation_height = -max_height * 0.11
    ax.set_ylim((0, max_height * 1.05))  # Adjust the upper limit multiplier as needed

    # Adjust x-positions for annotations to match bar positions
    # annotation_x = [x[0] - width / 2, x[0] + width / 2, x[1] - width / 2, x[1] + width / 2]
    # for i in range(len(ns)):
    #     n = ns[i]
    #     total_n = total_ns[i]
    #     ax.text(annotation_x[i], annotation_height, f'n={n}/{total_n}',
    #             ha='center', va='bottom', fontweight='bold')

    ax.set_yticklabels([int(a) for a in ax.get_yticks()], fontweight='bold')
    # Set tick parameters for this specific subplot
    ax.tick_params(axis='both', which='major', width=6, length=10)
    ax.tick_params(axis='both', which='minor', width=6, length=10)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add legend only for first subplot
    if is_first_subplot:
        ax.legend(prop={'weight': 'bold'})
    return True

def plot_all(traj_features, message_features, studies):
    n_studies = sum([len(game_studies) for game_studies in studies.values()])
    n_rows = int(np.ceil(n_studies / 4))
    n_cols = min(4, n_studies)
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(int(12 * n_cols), (6 * n_rows)))
    all_studies = []
    for game, game_studies in studies.items():
        for game_study in game_studies:
            all_studies.append((game, game_study))

    key_order = [('avoidGeorge', 'dynamics_lose_lightblue_kills'), ('relational', 'dynamics_lose_white'), ('jaws', 'dynamics_lose_brown'), ('aliens', 'dynamics_lose_red'),
                 ('relational', 'dynamics_red'), ('relational', 'dynamics_purple'), ('plaqueAttack', 'dynamics_convert_yellow'), ('avoidGeorge', [7]) ]
    all_studies_sorted = []
    for key in key_order:
        for study in all_studies:
            if study[0] == key[0] and study[1]['msg_key'] == key[1]:
                all_studies_sorted.append(study)
                break
    all_studies = all_studies_sorted

    i = 0
    for i_row in range(n_rows):
        for i_col in range(n_cols):
            if i < n_studies:
                game, study = all_studies[i]
                scores = get_scores(game, study, [traj_features[0][game], traj_features[1][game]], message_features[game])
                description = f"{game}: {study['description']}"
                if n_rows == 1:
                    if n_cols == 1:
                        success = plot_bar_with_stats(axs, scores, description, is_first_subplot=i==0)
                    else:
                        success = plot_bar_with_stats(axs[i_col], scores, description, is_first_subplot=i==0)
                else:
                    success = plot_bar_with_stats(axs[i_row, i_col], scores, description, is_first_subplot=i==0)
                if not success:
                    print(study, scores)
                    stop = 1
                i += 1
    plt.tight_layout()
    plt.savefig(path + f'study.png')
    plt.savefig(path + f'study.pdf')
    plt.close('all')

def run():
    all_traj_features = []
    for cond in conditions:
        with open(path + cond + '.pkl', 'rb') as f:
            all_traj_features.append(pickle.load(f))

    # for game in traj_features.keys():
    #     print(game)
    #     print(message_features[game]['tags'])
    #     print(traj_features[game]['0']['whens'].keys())
    #     print('\n\n')
    plot_all(all_traj_features, message_features, studies)
    # for cond, traj_features in zip(conditions, all_traj_features):
    #     for game in traj_features.keys():
    #         if game in studies.keys():
    #             plot_studies(game, traj_features, message_features[game], studies[game])





    stop = 1

if __name__ == '__main__':
    run()