#!/usr/bin/env python3
"""
Entry point for the VGDL replay engine.

Usage:
    python -m src.llm_eval.run_replay out/bait_vgfmri4_lvl0_20260116_202132.json
    python -m src.llm_eval.run_replay --list  # List available logs
"""

import argparse
import os
import sys
from pathlib import Path

from src.llm_eval.replay import ReplayEngine


def list_logs(output_dir: str = 'out/', sort_by_mtime: bool = False) -> list[str]:
    """List all JSON log files in the output directory.

    Args:
        output_dir: Directory to search for log files
        sort_by_mtime: If True, sort by modification time (oldest first).
                       If False, sort by filename.

    Returns:
        List of log file paths
    """
    if not os.path.exists(output_dir):
        return []

    logs = []
    for f in os.listdir(output_dir):
        if f.endswith('.json'):
            logs.append(os.path.join(output_dir, f))

    if sort_by_mtime:
        logs.sort(key=lambda x: os.path.getmtime(x))
    else:
        logs.sort()

    return logs


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Visual replay engine for VGDL agent logs.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Controls:
  Space/Enter    Toggle play/pause
  Right Arrow    Step forward
  Left Arrow     Step backward
  Home           Jump to start
  End            Jump to end
  Page Up/Down   Jump 10 steps
  Q/Escape       Quit

Examples:
  python -m src.llm_eval.run_replay out/bait_vgfmri4_lvl0_20260116_202132.json
  python -m src.llm_eval.run_replay --list
  python -m src.llm_eval.run_replay --latest
"""
    )

    parser.add_argument(
        'log_file',
        nargs='?',
        help='Path to JSON log file to replay'
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available log files in out/ directory'
    )
    parser.add_argument(
        '--latest',
        action='store_true',
        help='Replay the most recent log file'
    )
    parser.add_argument(
        '--block-size',
        type=int,
        default=50,
        help='Size of each game tile in pixels (default: 50)'
    )
    parser.add_argument(
        '--panel-width',
        type=int,
        default=550,
        help='Width of each side panel (default: 550)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='out/',
        help='Directory containing log files (default: out/)'
    )

    args = parser.parse_args()

    # List available logs
    if args.list:
        logs = list_logs(args.output_dir)
        if not logs:
            print(f"No log files found in {args.output_dir}")
            sys.exit(1)

        print(f"Available logs in {args.output_dir}:")
        for log in logs:
            # Get file size
            size = os.path.getsize(log)
            size_str = f"{size / 1024:.1f}KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f}MB"
            print(f"  {os.path.basename(log)}  ({size_str})")
        sys.exit(0)

    # Get log file path
    log_file = args.log_file

    if args.latest:
        logs = list_logs(args.output_dir, sort_by_mtime=True)
        if not logs:
            print(f"No log files found in {args.output_dir}")
            sys.exit(1)
        log_file = logs[-1]  # Sorted by modification time, so latest is last
        print(f"Using latest log: {log_file}")

    if not log_file:
        parser.print_help()
        print("\nError: Please specify a log file or use --list/--latest")
        sys.exit(1)

    if not os.path.exists(log_file):
        print(f"Error: Log file not found: {log_file}")
        sys.exit(1)

    # Run replay
    print(f"Loading: {log_file}")
    engine = ReplayEngine(
        log_path=log_file,
        block_size=args.block_size,
        panel_width=args.panel_width,
    )

    print(f"Game: {engine.game_name}")
    print(f"Steps: {engine.total_steps}")
    print(f"Outcome: {engine.log_data.get('outcome', 'unknown')}")
    print()
    print("Starting replay...")
    print("Press Space to play/pause, Arrow keys to step, Q to quit")

    engine.run()


if __name__ == '__main__':
    main()
