import json
import argparse
from job_utils import load_job_tracking, save_job_tracking


# squeue -u $USER -h -o "%i %j" | grep '^[0-9]* *ind_' | awk '{print $1}' | xargs scancel

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Clean jobs")
    parser.add_argument('--exp', type=str, required=True)

    args = parser.parse_args()
    path = 'jobs/job_tracking.json'
    tracking = load_job_tracking()
    exp_short = ''.join(word[:3] for word in args.exp.split('_'))
    del tracking['experiments'][args.exp]
    keys = list(tracking['jobs'].keys()).copy()
    for k in keys:
        if k[:len(exp_short)] == exp_short:
            del tracking['jobs'][k]
    save_job_tracking(tracking)