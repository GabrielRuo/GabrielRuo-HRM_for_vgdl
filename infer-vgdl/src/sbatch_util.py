import argparse
import os
from utils import get_machine_id

repo_path = '/'.join(os.path.abspath(__file__).split('/')[:-2]) + '/'

all_games = [
    "avoidGeorge",  # ok
    "beesAndBirds",  # ok
    "preconditions",  # ok
    "relational",  # ok
    "portals",  # ok
    "plaqueAttack",  # ok
    "pushBoulders",
    "jaws",
    "aliens",
    "missile_command"
]



def create_sbatch(params):
    if params['game'] == 'all':
        games = all_games
    else:
        games = params['games'].split(',')

    for game in games:
        path = repo_path + f"src/{params['exp']}_{game}.sh"

        add_params = ""
        if params['language_likelihood']:
            add_params += ' --language-likelihood'
        if params['oracle']:
            add_params += ' --oracle'
        if params['data_proposal']:
            add_params += ' --data-proposal'
        if params['language_proposal']:
            add_params += ' --language-proposal'
        if params['comparison_immortal']:
            add_params += ' --comparison-immortal'
        add_params += f' --msg-to-load={params["msg_to_load"]}'
        if get_machine_id() == 'plafrim':
            if True:#params['language_likelihood'] or params['language_proposal']:
                add_params += f" --llm-model={params['llm_model']}"
                if '70B' in params['llm_model']:
                    node_line = f"#SBATCH -w sirocco[18-25]\n"
                else:
                    node_line = f"#SBATCH -w sirocco[14-25]\n"
            else:
                node_line = f"#SBATCH -C diablo|zonda|brise\n"
            s = (f"#!/bin/bash\n"
                 f"#SBATCH --job-name={params['exp']}_{game}\n"
                 f"#SBATCH --output={params['exp']}_{game}.out\n"
                 f"#SBATCH --error={params['exp']}_{game}.err\n"
                 f"#SBATCH --exclusive\n"
                 f"#SBATCH -n 64\n"
                 f"#SBATCH --mem=100G\n"
                 f"#SBATCH -N 1\n"
                 f"#SBATCH --time={params['time']}:00:00\n"
                 f"{node_line}"
                 f"conda activate infer-vgdl\n")
            for i in range(params['n_seeds']):
                 s += f"mpirun -n 30 python main.py --game={game} --n-cpus=30 --trial={params['trial']+i} --exp={params['exp']}{add_params}\n"
        elif get_machine_id() == 'openmind':
            if True:#params['language_likelihood'] or params['language_proposal']:
                add_params += f" --llm-model={params['llm_model']}"
                if '70B' in params['llm_model']:
                    node_line = f"#SBATCH --gres=gpu:a100:3\n"
                else:
                    node_line =(f"#SBATCH --gres=gpu:1\n"
                                f"#SBATCH --constraint=high-capacity")
            else:
                node_line = f""
            s = (f"#!/bin/bash\n"
                 f"#SBATCH --job-name={params['exp']}_{game}\n"
                 f"#SBATCH --output={params['exp']}_{game}.out\n"
                 f"#SBATCH --error={params['exp']}_{game}.err\n"
                 f"#SBATCH -n 40\n"
                 f"#SBATCH -N 1\n"
                 f"#SBATCH --mem=100G\n"
                 f"#SBATCH --time={params['time']}:00:00\n"
                 f"{node_line}"
                 f"source ~/.bashrc\n")
            for i in range(params['n_seeds']):
                s += f"mpirun -n 30 python main.py --game={game} --n-cpus=30 --trial={params['trial'] + i} --exp={params['exp']}{add_params}\n"
        with open(path, 'w') as f:
            f.write(s)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--game', type=str, default='all', help="eg JRNL_avoidGeorge")
    parser.add_argument('--exp', type=str, default='test', help="")
    parser.add_argument('--trial', type=int, default=0, help="")
    parser.add_argument('--msg-to-load', default='hand', type=str)
    parser.add_argument('--n-seeds', type=int, default=1, help="")
    parser.add_argument('--time', type=int, default=1, help='test')
    parser.add_argument('--language-likelihood', action='store_true')
    parser.add_argument('--comparison-immortal', action='store_true')
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--data-proposal', action='store_true')
    parser.add_argument('--language-proposal', action='store_true')
    parser.add_argument('--n-cpus', type=int, default=30, help='nb of cpus')
    parser.add_argument('--llm-model', type=str, default="Meta-Llama-3-70B-Instruct-GPTQ", help='nb of cpus')
    args = parser.parse_args()
    args = vars(args)
    create_sbatch(args)