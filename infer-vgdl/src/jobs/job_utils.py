import subprocess
import json
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime
import re


def load_job_tracking() -> dict:
    """Load job tracking data from file."""
    tracking_file = Path("jobs/job_tracking.json")
    if tracking_file.exists():
        with open(tracking_file) as f:
            return json.load(f)
    return {"jobs": {}, "experiments": {}}


def save_job_tracking(tracking: dict):
    """Save job tracking data to file."""
    tracking_file = Path("jobs/job_tracking.json")
    tracking_file.parent.mkdir(parents=True, exist_ok=True)
    with open(tracking_file, 'w') as f:
        json.dump(tracking, f, indent=2)


def create_job_name(exp: str, game: str, seed: int) -> str:
    """Create shortened job name."""
    exp_short = ''.join(word[:3] for word in exp.split('_'))
    game_short = game[:3]
    return f"{exp_short}_{game_short}_{seed}"


def get_slurm_job_info(job_id: str) -> Optional[dict]:
    """Get detailed information about a SLURM job."""
    try:
        result = subprocess.run(
            ["scontrol", "show", "job", job_id],
            capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout:
            info = {}
            for line in result.stdout.split():
                if '=' in line:
                    key, value = line.split('=', 1)
                    info[key] = value
            return info
        return None
    except:
        return None


def get_runtime_from_slurm_info(slurm_info: dict) -> str:
    """Extract runtime from SLURM job info."""
    if not slurm_info:
        return "N/A"

    # For running jobs
    if slurm_info.get("JobState") == "RUNNING":
        return slurm_info.get("RunTime", "N/A")

    # For completed/cancelled jobs
    try:
        start_time = datetime.strptime(slurm_info.get("StartTime", ""), "%Y-%m-%dT%H:%M:%S")
        if slurm_info.get("JobState") == "COMPLETED":
            end_time = datetime.strptime(slurm_info.get("EndTime", ""), "%Y-%m-%dT%H:%M:%S")
        else:  # Use submission time for jobs still in queue
            end_time = datetime.now()

        delta = end_time - start_time
        hours, remainder = divmod(delta.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    except:
        return "N/A"



def check_job_output(job_file: str) -> Dict:
    """Check job output files for completion and game progress."""
    out_file = Path(job_file).with_suffix('.out')
    err_file = Path(job_file).with_suffix('.err')

    result = {
        "output_exists": out_file.exists(),
        "error_exists": err_file.exists(),
        "last_lines": [],
        "errors": [],
        "is_completed": False,
        "game_solved": [],
        "n_lvls_solved": [],
        "current_life": [],
        "n_gens": 1,
        "runtime": "N/A",
        "exp_path": None,
    }

    if result["output_exists"]:
        try:
            with open(out_file) as f:
                content = f.readlines()
                result["last_lines"] = content[-10:] if content else []
                content_str = ''.join(content)

                # Check for experiment completion
                result["is_completed"] = "Experiment is complete" in content_str

                # Look for various timing patterns, including our new one
                pattern = r'Total elapsed time: (\d+:\d+:\d+)'
                # Scan content from the end since the timing information will be at the end
                for line in reversed(content):
                    if match := re.search(pattern, line):
                        result["runtime"] = match.group(1)
                        break

                # Extract experiment path
                exp_path_pattern = r"'exp_path':\s*'([^']*?/[^']*?)'"
                matches = re.finditer(exp_path_pattern, content_str)
                for match in matches:
                    result["exp_path"] = match.group(1)

                generation_content_strs = content_str.split('GENERATION')[1::2]
                for content_str in generation_content_strs:
                    # Find last solved level
                    level_pattern = r"lvl (\d+) solved"
                    matches = re.finditer(level_pattern, content_str)
                    last_level = 0
                    for match in matches:
                        level = int(match.group(1)) + 1
                        if 1 <= level <= 4:  # Valid level range
                            last_level = max(last_level, level)
                    result["n_lvls_solved"].append(last_level)

                    # Find current life
                    life_pattern = r"life #(\d+)/"
                    matches = re.finditer(life_pattern, content_str)
                    current_life = 0
                    for match in matches:
                        current_life = int(match.group(1))
                    result["current_life"].append(current_life)

                    # Check if game was solved
                    result["game_solved"].append("GAME SOLVED!!" in content_str)
                result['n_gens'] = len(generation_content_strs)


        except Exception as e:
            print(f"Error reading output file: {e}")

    if result["error_exists"]:
        try:
            with open(err_file) as f:
                result["errors"] = [line for line in f.readlines() if "error" in line.lower()]
        except Exception as e:
            print(f"Error reading error file: {e}")

    return result


def get_job_status(job_id: str, job_file: str) -> tuple[str, dict]:
    """Get current job status and progress metrics."""
    # First check SLURM status
    slurm_info = get_slurm_job_info(job_id) if job_id else None

    # Initialize progress metrics
    progress = {
        "i_gen": 0,
        "n_lvls_solved": [],
        "current_life": [],
        "game_solved": [],
        "runtime": 'N/A',
        "exp_path": None
    }

    # Get runtime from SLURM if available
    if slurm_info:
        progress["runtime"] = get_runtime_from_slurm_info(slurm_info)

    # Check output files for progress regardless of status
    completed, error = False, False
    if Path(job_file).exists():
        output_info = check_job_output(job_file)
        progress['n_lvls_solved'] = output_info["n_lvls_solved"]
        progress['current_life'] = output_info["current_life"]
        progress['n_gens'] = output_info['n_gens']
        progress['game_solved'] = output_info["game_solved"]
        progress['exp_path'] = output_info["exp_path"]
        completed = output_info["is_completed"]
        error = output_info["error_exists"] and output_info["errors"]
        if output_info['runtime'] != "N/A":
            progress['runtime'] = output_info['runtime']

    # Determine status
    if slurm_info:
        if slurm_info.get("JobState") == "RUNNING":
            return "running", progress
        elif slurm_info.get("JobState") in ["CANCELLED"]:
            return "cancelled", progress
        elif slurm_info.get("JobState") in ['PENDING', 'CONFIGURING']:
            return "queued", progress

    # If not in SLURM or other state, check output files
    if completed:
        return "completed", progress
    elif error:
        return "failed", progress

    # If job_id exists but job not in SLURM and not completed
    if job_id and not slurm_info:
        return "failed", progress

    return "created", progress