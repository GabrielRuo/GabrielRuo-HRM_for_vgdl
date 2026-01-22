#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path
import shutil
from job_utils import load_job_tracking, save_job_tracking


def confirm_action(message: str) -> bool:
    """Ask for user confirmation."""
    response = input(f"{message} (press Enter to confirm, any other key to cancel): ")
    return response.strip() == ""


def clean_and_reset_jobs(exp: str, games: list = None, seeds: list = None, clean_completed: bool = False, pursue: bool=True):
    """Clean failed/cancelled job files (except .sh) and reset their status.
    Returns list of cleaned job names."""
    tracking = load_job_tracking()
    if exp not in tracking["experiments"]:
        print(f"No jobs found for experiment {exp}")
        return []

    exp_data = tracking["experiments"][exp]
    games = games if games else list(exp_data["games"].keys())
    # print(games)
    # Collect all items to clean
    to_clean = []
    for game in games:
        print(game)
        if game not in exp_data["games"]:
            continue

        game_data = exp_data["games"][game]
        seeds_list = seeds if seeds else [int(s) for s in game_data.keys()]
        # print(game_data.keys(), seeds_list)
        for seed in seeds_list:
            # print(seed)
            seed_str = str(seed)
            if seed_str not in game_data:
                # print('  skipping')
                continue

            job_name = game_data[seed_str]
            job_info = tracking["jobs"][job_name]
            # print(game, seed, job_info['status'])
            # Only process failed or cancelled jobs
            if job_info["status"] not in ["failed", "cancelled"] and not (job_info['status'] == 'completed' and clean_completed):
                continue

            # Collect files and folders to clean
            files_to_clean = []
            base_path = Path(job_info["file"])

            # Clean everything except .sh
            for ext in [".out", ".err", ".watchdog"]:
                file_path = base_path.with_suffix(ext)
                if file_path.exists():
                    files_to_clean.append(file_path)

            # Add experiment data path if it exists
            if not pursue:
                exp_path = job_info.get("exp_path")
                if exp_path and Path(exp_path).exists():
                    files_to_clean.append(Path(exp_path))

            to_clean.append((job_name, job_info, files_to_clean))

    if not to_clean:
        print("No failed or cancelled jobs to clean")
        return []

    # Show what will be cleaned
    print("\nWill clean the following failed/cancelled jobs:")
    for job_name, job_info, files in to_clean:
        print(f"\n{job_name} (status: {job_info['status']}):")
        for f in files:
            print(f"  {f}")

    # Ask for confirmation
    if not confirm_action("\nProceed with cleaning?"):
        print("Cleaning cancelled")
        return []

    # Perform cleaning
    cleaned_files = 0
    cleaned_folders = 0
    cleaned_jobs = []
    for job_name, job_info, files in to_clean:
        for file_path in files:
            try:
                if file_path.is_dir():
                    shutil.rmtree(file_path)
                    cleaned_folders += 1
                else:
                    file_path.unlink()
                    cleaned_files += 1
            except Exception as e:
                print(f"Error cleaning {file_path}: {e}")

        # Reset job info in tracking
        job_info["status"] = "created"
        job_info["job_id"] = None
        job_info["exp_path"] = None
        cleaned_jobs.append(job_name)

    # Save updated tracking
    save_job_tracking(tracking)

    print(f"Cleaned {cleaned_files} files and {cleaned_folders} folders")
    print("Reset cleaned jobs to 'created' status")

    return cleaned_jobs


def relaunch_jobs(exp: str, cleaned_jobs: list, games: list = None, seeds: list = None):
    """Relaunch specific cleaned jobs."""
    tracking = load_job_tracking()
    if exp not in tracking["experiments"]:
        print(f"No jobs found for experiment {exp}")
        return

    relaunched = 0
    for job_name in cleaned_jobs:
        job_info = tracking["jobs"][job_name]

        # Double check the job is in created status
        if job_info["status"] != "created":
            continue

        job_file = job_info["file"]
        if Path(job_file).exists():
            print(f"Launching {job_name} ({job_file})")
            result = subprocess.run(["sbatch", job_file], capture_output=True, text=True)
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                job_info["status"] = "running"
                job_info["job_id"] = job_id
                relaunched += 1
            else:
                print(f"Failed to launch {job_name}: {result.stderr}")
        else:
            print(f"Job script not found: {job_file}")

    # Save updated tracking
    if relaunched > 0:
        save_job_tracking(tracking)
    print(f"Launched {relaunched} jobs")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage SLURM jobs")
    parser.add_argument("--exp", type=str, required=True, help="Experiment name")
    parser.add_argument("--games", nargs="+", default=[], help="List of games (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[], help="List of seeds (default: all)")
    parser.add_argument("--relaunch", action="store_true", help="Relaunch cleaned jobs")
    parser.add_argument("--pursue", action="store_true", help="continue cleaned jobs")
    parser.add_argument("--clean-completed", action="store_true", help="Clean complete jobs too")

    args = parser.parse_args()

    # Clean and reset failed/cancelled jobs
    cleaned_jobs = clean_and_reset_jobs(args.exp, args.games, args.seeds, args.clean_completed, args.pursue)

    # Optionally relaunch only the jobs that were just cleaned
    if args.relaunch and cleaned_jobs:
        if confirm_action("\nProceed with relaunching cleaned jobs?"):
            relaunch_jobs(args.exp, cleaned_jobs, args.games, args.seeds)
        else:
            print("Relaunching cancelled")
