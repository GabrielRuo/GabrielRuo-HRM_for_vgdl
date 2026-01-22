# cancel_jobs.py
import argparse
from job_utils import load_job_tracking, save_job_tracking, get_slurm_job_info
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cancel SLURM jobs")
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
    cancelled = 0

    for game in games:
        if game not in exp_data["games"]:
            print(f"Warning: Game {game} not found in experiment {args.exp}")
            continue

        game_data = exp_data["games"][game]
        seeds = args.seeds if args.seeds else [int(s) for s in game_data.keys()]

        for seed in seeds:
            seed_str = str(seed)
            if seed_str not in game_data:
                print(f"Warning: Seed {seed} not found for game {game}")
                continue

            job_name = game_data[seed_str]
            job_info = tracking["jobs"][job_name]

            if job_info["status"] not in ["running", 'queued'] or not job_info["job_id"]:
                print(f"Job {job_name} is not running (status: {job_info['status']})")
                continue

            # Check if job is still in SLURM
            slurm_info = get_slurm_job_info(job_info["job_id"])
            if not slurm_info:
                print(f"Job {job_name} is no longer in SLURM queue")
                job_info["status"] = "completed"
                continue

            print(f"Cancelling {job_name} (ID: {job_info['job_id']})")
            subprocess.run(["scancel", job_info["job_id"]])
            job_info["status"] = "cancelled"
            cancelled += 1

    save_job_tracking(tracking)
    print(f"Cancelled {cancelled} jobs")
