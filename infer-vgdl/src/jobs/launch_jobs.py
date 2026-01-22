# launch_jobs.py
import argparse
from job_utils import load_job_tracking, save_job_tracking
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch SLURM jobs")
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--games", nargs="+", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[])

    args = parser.parse_args()
    tracking = load_job_tracking()

    if args.exp not in tracking["experiments"]:
        print(f"No jobs found for experiment {args.exp}")
        exit(1)

    exp_data = tracking["experiments"][args.exp]
    games = args.games if args.games else list(exp_data["games"].keys())
    launched = 0
    games_seed = dict()
    max_seed = 0
    for game in games:
        if game not in exp_data["games"]:
            print(f"Warning: Game {game} not found in experiment {args.exp}")
            continue
        game_data = exp_data["games"][game]
        seeds = args.seeds if args.seeds else [int(s) for s in game_data.keys()]
        games_seed[game] = seeds
        max_seed = max(max(seeds), max_seed)

    for seed in range(max_seed + 1):

        for game in games:
            if game not in exp_data["games"]:
                print(f"Warning: Game {game} not found in experiment {args.exp}")
                continue

            game_data = exp_data["games"][game]
            seed_str = str(seed)
            if seed not in games_seed[game]:
                continue
            if seed_str not in game_data:
                print(f"Warning: Seed {seed} not found for game {game}")
                continue

            job_name = game_data[seed_str]
            job_info = tracking["jobs"][job_name]

            if job_info["status"] not in ["created", "cancelled"]:
                print(f"Warning: Job {job_name} is already {job_info['status']}")
                continue

            job_file = job_info["file"]
            result = subprocess.run(["sbatch", job_file], capture_output=True, text=True)

            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                job_info["status"] = "queued"
                job_info["job_id"] = job_id
                print(f"Launched {job_name} (ID: {job_id})")
                launched += 1
            else:
                print(f"Failed to launch {job_name}: {result.stderr}")

    save_job_tracking(tracking)
    print(f"Launched {launched} jobs")
