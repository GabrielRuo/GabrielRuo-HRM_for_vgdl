import argparse
from pathlib import Path
from job_utils import load_job_tracking, get_job_status, get_slurm_job_info, save_job_tracking, check_job_output
from tabulate import tabulate
from collections import defaultdict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show job status summary")
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--games", nargs="+", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[])
    parser.add_argument("--filter-completed", action="store_true")
    parser.add_argument("--show-errors", action="store_true", help="Show error file contents")

    args = parser.parse_args()
    tracking = load_job_tracking()

    if args.exp not in tracking["experiments"]:
        print(f"No jobs found for experiment {args.exp}")
        exit(1)

    exp_data = tracking["experiments"][args.exp]
    games = args.games if args.games else list(exp_data["games"].keys())

    # Collect status information
    rows = []
    status_counts = defaultdict(int)

    for game in sorted(games):
        if game not in exp_data["games"]:
            print(f"Warning: Game {game} not found in experiment {args.exp}")
            continue

        game_data = exp_data["games"][game]
        seeds = args.seeds if args.seeds else sorted([int(s) for s in game_data.keys()])

        for seed in seeds:
            seed_str = str(seed)
            if seed_str not in game_data:
                continue

            job_name = game_data[seed_str]
            job_info = tracking["jobs"][job_name]

            # Get current status and progress
            status, progress = get_job_status(job_info["job_id"], job_info["file"])

            # Update stored status
            if status != job_info["status"]:
                job_info["status"] = status
                tracking["jobs"][job_name] = job_info


            # Get node if running
            node = tracking["jobs"][job_name]['node']
            if node is None and status == "running" and job_info["job_id"]:
                slurm_info = get_slurm_job_info(job_info["job_id"])
                if slurm_info:
                    node = slurm_info.get("NodeList", None)
                    if node is not None:
                        tracking["jobs"][job_name]['node'] = node

            status_counts[status] += 1
            tracking["jobs"][job_name]['exp_path'] = progress['exp_path']
            job_id = tracking["jobs"][job_name]['job_id']

            # Create progress string
            valid = ["running", "completed", "failed", "cancelled"]
            if args.filter_completed:
                valid.remove("completed")
            if status in valid:
                progress_str = f""
                for gen, lvls, life in zip(range(1, progress['n_gens']+1), progress['n_lvls_solved'], progress['current_life']):
                    if gen == progress['n_gens']:
                        progress_str += f"{lvls} (G{gen}, L{life})"
                    else:
                        progress_str += f"{lvls}-"
                if any(progress['game_solved']):
                    progress_str += " (SOLVED!)"
            else:
                continue
                # progress_str = "N/A"

            # Add error info if requested
            error_info = ""
            if args.show_errors and status == "failed":
                output_info = check_job_output(job_info["file"])
                if output_info["errors"]:
                    error_info = "\n".join(output_info["errors"][:3])

            row = [game, seed, job_name, job_id, status, progress["runtime"], node, progress_str]
            if args.show_errors:
                row.append(error_info)
            rows.append(row)

    # Save updated status information
    save_job_tracking(tracking)

    # Prepare headers
    headers = ["Game", "Seed", "Job Name", "Job id", "Status", "Runtime", "Node", "Progress"]
    if args.show_errors:
        headers.append("Errors")

    # Print summary
    print(f"\nExperiment: {args.exp}")
    print("\nStatus Summary:")
    for status, count in sorted(status_counts.items()):
        print(f"  {status}: {count}")

    print("\nDetailed Job Status:")
    print(tabulate(rows, headers=headers, tablefmt="grid"))