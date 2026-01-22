# create_jobs.py
import argparse
from datetime import datetime
from pathlib import Path
from job_utils import load_job_tracking, save_job_tracking, create_job_name
import sys
import os
repo_path = '/'.join(os.path.abspath(__file__).split('/')[:-3]) + '/'
sys.path.append(repo_path)
from src.utils import get_repo_path

repo_path = get_repo_path()

def create_job_script(exp: str, game: str, seed: int, params: dict, jobs_dir: Path) -> str:
    """Create a single job script file."""
    job_name = create_job_name(exp, game, seed)
    full_name = f"{exp}_{game}_{seed}"
    job_path = jobs_dir / f"{full_name}.sh"

    # Build additional parameters string
    add_params = " ".join([
        f"--{param}" for param in [
            "language-likelihood", "oracle", "data-proposal",
            "language-proposal", "comparison-immortal", "chain", "agent-reset"
        ] if params.get(param.replace('-', '_'))
    ])
    if params.get('thinker_alg') == 'llm':
        params['n_cpus'] = 2
    elif params.get('thinker_alg') == 'dqn':
        params['n_cpus'] = 1
    # Determine node requirements
    if params.get('language_likelihood') or params.get('language_proposal') or params.get('thinker_alg') == 'llm':
        if params.get('chain') is None: assert len(params['msg_to_load']) > 0
        add_params += f" --llm-model={params['llm_model']}"
        if len(params['msg_to_load']) > 0:
            add_params += f" --msg-to-load={params['msg_to_load']}"
        if params['cluster'] == 'plafrim':
            node_line = ('#SBATCH -C a100\n'
                         '#SBATCH --exclusive\n')
        elif params['cluster'] == 'engaging':
            node_line = ('#SBATCH --gres=gpu:1\n'
                         '#SBATCH -p ou_bcs_normal\n'
                         '#SBATCH --exclude node2802\n')
        elif params['cluster'] == 'openmind':
            node_line = ('#SBATCH --gres=gpu:a100:1\n'
                         '#SBATCH -p tenenbaum\n')
        else:
            raise NotImplementedError
    else:
        if params['cluster'] == 'plafrim':
            node_line = ("#SBATCH -C bora|zonda|souris|diablo|enbata|suet\n"
                         '#SBATCH --exclude "diablo03,diablo02,zonda17,zonda02"\n'
                         )
        else:
            node_line = ""

    # Add watchdog script
    watchdog_script = f"""
# Start output watchdog
touch {jobs_dir}/{full_name}.watchdog
sleep 30
(while true; do
    if [ ! -f "{jobs_dir}/{full_name}.watchdog" ]; then
        echo "Watchdog file deleted, killing job" >&2
        scancel $SLURM_JOB_ID || echo "scancel failed with $?" >&2
        exit 1
    fi
    if [ -f "{jobs_dir}/{full_name}.out" ]; then
        current_size=$(wc -c < {jobs_dir}/{full_name}.out) || echo "wc failed with $?" >&2
        sleep 600  # 10 minutes
        if [ -f "{jobs_dir}/{full_name}.out" ]; then
            new_size=$(wc -c < {jobs_dir}/{full_name}.out) || echo "wc failed with $?" >&2
            if [ "$current_size" -eq "$new_size" ]; then
                echo "No output for 10 minutes, killing job" >&2
                scancel $SLURM_JOB_ID || echo "scancel failed with $?" >&2
                exit 1
            fi
        fi
    fi
    sleep 1  # Prevent CPU thrashing if file checks fail
done) &
    """

    memory_tracking = """
# Function to log memory status
log_memory() {
    echo "=== $(date) ===" >> jobs/memory_${SLURM_JOB_ID}.log
    free -h >> jobs/memory_${SLURM_JOB_ID}.log
    ps aux | grep $(whoami) | awk '{sum+=$6} END {print "Total RAM used by user (MB): "sum/1024}' >> jobs/memory_${SLURM_JOB_ID}.log
    }

# Log every 5 minutes
while true; do
    log_memory || echo "Memory logging failed with $?" >&2
    sleep 300
done &
MONITOR_PID=$!"""
    mem = 150 if "chain" not in add_params else 70
    if params.get('thinker_alg') == 'dqn':
        mem = 32

    # Create job content
    job_content = (
        f"#!/bin/bash\n"
        f"#SBATCH --job-name={job_name}\n"
        f"#SBATCH --output={jobs_dir}/{full_name}.out\n"
        f"#SBATCH --error={jobs_dir}/{full_name}.err\n"
        f"#SBATCH -n {params['n_cpus'] + 5}\n"
        f"#SBATCH --no-requeue\n"
        f"#SBATCH -N 1\n"
        f"#SBATCH --mem={mem}G\n"
        f"#SBATCH --time={params['time']}:00:00\n"
        f"{node_line}"
        f'echo "Running on node: $HOSTNAME"\n'
        f"source ~/.bashrc\n"
        f"{watchdog_script}\n"
        f"{memory_tracking}\n\n"
        f"mpirun -n {params['n_cpus']} python {repo_path}/src/main.py "
        f'--game={game} --trial={seed} --exp={exp} {add_params} --thinker-alg={params["thinker_alg"]} || echo "mpirun failed with $?"\n'
        f"rm {jobs_dir}/{full_name}.watchdog\n"
        f"kill $MONITOR_PID\n"

    )

    with open(job_path, 'w') as f:
        f.write(job_content)

    return str(job_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Create SLURM job scripts")
    parser.add_argument('--exp', type=str, required=True)
    parser.add_argument('--games', nargs='+', default=[], help="List of games (default: all)")
    parser.add_argument('--cluster', type=str, default='plafrim', help="cluster name")
    parser.add_argument('--seeds', nargs='+', type=int, default=[], help="List of seeds (default: 0)")
    parser.add_argument('--time', type=int, default=15)
    parser.add_argument('--n-cpus', type=int, default=20)
    parser.add_argument('--language-likelihood', action='store_true')
    parser.add_argument('--oracle', action='store_true')
    parser.add_argument('--data-proposal', action='store_true')
    parser.add_argument('--language-proposal', action='store_true')
    parser.add_argument('--comparison-immortal', action='store_true')
    parser.add_argument('--chain', action='store_true')
    parser.add_argument('--agent-reset', action='store_true')
    parser.add_argument('--override', action='store_true')
    parser.add_argument('--thinker-alg', type=str, default='smc')
    parser.add_argument('--msg-to-load', type=str, default='')
    parser.add_argument('--llm-model', type=str, default="Meta-Llama-3.1-70B-Instruct-quantized.w4a16")

    args = parser.parse_args()
    params = vars(args)

    # Use all games if none specified
    all_games = ["avoidGeorge", "beesAndBirds", "preconditions", "relational",
                 "portals", "plaqueAttack", "pushBoulders", "jaws", "aliens",
                 "missile_command"]
    games = args.games if args.games else all_games
    seeds = args.seeds if args.seeds else list(range(10))

    # Load existing tracking
    tracking = load_job_tracking()

    # Initialize experiment in tracking if needed
    if args.exp not in tracking["experiments"]:
        tracking["experiments"][args.exp] = {
            "created_at": datetime.now().isoformat(),
            "games": {}
        }

    # Create job scripts and update tracking
    jobs_dir = Path("jobs")
    jobs_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:

        for game in games:
            if game not in tracking["experiments"][args.exp]["games"]:
                tracking["experiments"][args.exp]["games"][game] = {}

            job_file = create_job_script(args.exp, game, seed, params, jobs_dir)
            job_name = create_job_name(args.exp, game, seed)

            if job_name in tracking['jobs'] and tracking["jobs"][job_name]['status'] != 'created' and not args.override:
                assert False, "trying to override existing jobs"

            tracking["jobs"][job_name] = {
                "exp": args.exp,
                "exp_path": None,
                "game": game,
                "seed": seed,
                "file": job_file,
                "status": "created",
                "job_id": None,
                "node": None,
                "created_at": datetime.now().isoformat()
            }
            tracking["experiments"][args.exp]["games"][game][str(seed)] = job_name

    save_job_tracking(tracking)
    print(f"Created job scripts for experiment {args.exp}")
    for game in games:
        print(f"  {game}: seeds {seeds}")
