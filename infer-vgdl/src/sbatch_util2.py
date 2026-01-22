import argparse
import os
import subprocess
from pathlib import Path
from typing import List, Dict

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

def create_job_name(exp: str, game: str, seed: int) -> str:
    """Create a shortened job name that's still identifiable."""
    # Take first letter of each word in experiment name
    exp_short = ''.join(word[0] for word in exp.split('_'))
    # Take first 3 letters of game name
    game_short = game[:3]
    return f"{exp_short}_{game_short}{seed}"


def create_single_job(game: str, seed: int, params: Dict, jobs_dir: Path) -> str:
    """Create a single SLURM job file for one game and seed combination."""

    job_name = create_job_name(params['exp'], game, seed)
    full_name = f"{params['exp']}_{game}_seed{seed}"  # For filename only
    job_path = jobs_dir / f"{full_name}.sh"

    # Build additional parameters string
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
    if params['language_likelihood'] or params['language_proposal']:
        add_params += f" --llm-model={params['llm_model']}"

    # Determine node requirements
    if params['language_likelihood'] or params['language_proposal']:
        if '70B' in params['llm_model']:
            node_line = "#SBATCH --gres=gpu:a100:3\n"
        else:
            node_line = "#SBATCH --gres=gpu:1\n#SBATCH --constraint=high-capacity"
    else:
        node_line = ""

    # Create job content
    job_content = (
        f"#!/bin/bash\n"
        f"#SBATCH --job-name={job_name}\n"
        f"#SBATCH --output={jobs_dir}/{full_name}.out\n"
        f"#SBATCH --error={jobs_dir}/{full_name}.err\n"
        f"#SBATCH -n {params['n_cpus'] + 10}\n"
        f"#SBATCH -N 1\n"
        f"#SBATCH --mem=100G\n"
        f"#SBATCH --time={params['time']}:00:00\n"
        f"{node_line}\n"
        f"source ~/.bashrc\n"
        f"mpirun -n {params['n_cpus']} python main.py "
        f"--game={game} --n-cpus={params['n_cpus']} "
        f"--trial={params['trial'] + seed} --exp={params['exp']}{add_params}\n"
    )

    # Write job file
    with open(job_path, 'w') as f:
        f.write(job_content)

    return str(job_path)


def create_all_jobs(params: Dict) -> Dict[str, List[str]]:
    """Create all job files and return a dictionary mapping games to their job files."""
    jobs_dir = Path("src/jobs")
    jobs_dir.mkdir(parents=True, exist_ok=True)

    game_jobs: Dict[str, List[str]] = {}
    games = all_games if params['game'] == 'all' else [params['game']]

    for game in games:
        game_jobs[game] = []
        for seed in range(params['n_seeds']):
            job_path = create_single_job(game, seed, params, jobs_dir)
            game_jobs[game].append(job_path)

    return game_jobs


def create_management_scripts(game_jobs: Dict[str, List[str]], jobs_dir: Path):
    """Create launcher and cancellation scripts."""

    # Create launcher script
    launcher_content = '''#!/usr/bin/env python3
import argparse
import subprocess
from typing import List

def launch_jobs(games: List[str], seeds: List[int], job_dict: dict):
    """Launch specified games and seeds."""
    for game in games:
        if game not in job_dict:
            print(f"Warning: Game {game} not found in available jobs")
            continue

        for seed in seeds:
            if seed >= len(job_dict[game]):
                print(f"Warning: Seed {seed} not available for game {game}")
                continue

            job_file = job_dict[game][seed]
            print(f"Launching {game} seed {seed}: {job_file}")
            subprocess.run(["sbatch", job_file])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch specific SLURM jobs")
    parser.add_argument("--games", nargs="+", default=[], help="List of games to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[], help="List of seeds to run")

    args = parser.parse_args()

    # Dictionary mapping games to their job files
    job_dict = {
'''

    # Add game jobs dictionary to launcher script
    for game, jobs in game_jobs.items():
        launcher_content += f'        "{game}": [\n'
        for job in jobs:
            launcher_content += f'            "{job}",\n'
        launcher_content += '        ],\n'

    launcher_content += '''    }

    # If no games specified, use all games
    games = args.games if args.games else list(job_dict.keys())
    # If no seeds specified, use all available seeds
    seeds = args.seeds if args.seeds else list(range(len(next(iter(job_dict.values())))))

    launch_jobs(games, seeds, job_dict)
'''

    # Create cancellation script
    cancel_content = '''#!/usr/bin/env python3
import argparse
import subprocess
import re
from typing import List, Optional

def get_job_id(job_name: str) -> Optional[str]:
    """Get job ID from squeue output for a given job name."""
    result = subprocess.run(["squeue", "-n", job_name, "-h", "-o", "%i"], 
                          capture_output=True, text=True)
    if result.stdout.strip():
        return result.stdout.strip()
    return None

def create_job_name(exp: str, game: str, seed: int) -> str:
    """Create job name in same format as job creator."""
    exp_short = ''.join(word[0] for word in exp.split('_'))
    game_short = game[:3]
    return f"{exp_short}_{game_short}{seed}"

def cancel_jobs(games: List[str], seeds: List[int], exp: str):
    """Cancel specified jobs based on experiment, games, and seeds."""
    cancelled = 0
    for game in games:
        for seed in seeds:
            job_name = create_job_name(exp, game, seed)
            job_id = get_job_id(job_name)

            if job_id:
                print(f"Cancelling job {job_name} (ID: {job_id})")
                subprocess.run(["scancel", job_id])
                cancelled += 1
            else:
                print(f"No running job found for {job_name}")

    print(f"Cancelled {cancelled} jobs")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cancel specific SLURM jobs")
    parser.add_argument("--exp", type=str, required=True, help="Experiment name")
    parser.add_argument("--games", nargs="+", default=[], help="List of games to cancel")
    parser.add_argument("--seeds", nargs="+", type=int, default=[], help="List of seeds to cancel")

    args = parser.parse_args()

    # If no games specified, use all games
    games = args.games if args.games else [
'''

    # Add list of all games to cancel script
    for game in game_jobs.keys():
        cancel_content += f'        "{game}",\n'

    cancel_content += '''    ]

    # If no seeds specified, assume all seeds from 0 to max seed in job files
    max_seeds = max(len(jobs) for jobs in job_dict.values())
    seeds = args.seeds if args.seeds else list(range(max_seeds))

    cancel_jobs(games, seeds, args.exp)
'''

    # Write scripts
    launcher_path = jobs_dir / "launch_jobs.py"
    cancel_path = jobs_dir / "cancel_jobs.py"

    with open(launcher_path, 'w') as f:
        f.write(launcher_content)
    with open(cancel_path, 'w') as f:
        f.write(cancel_content)

    # Make scripts executable
    launcher_path.chmod(0o755)
    cancel_path.chmod(0o755)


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
    params = vars(args)

    game_jobs = create_all_jobs(params)
    create_management_scripts(game_jobs, Path("src/jobs"))