#!/usr/bin/env python
"""
Entry point script for running LLM scaffolding evaluations on VGDL games.

Usage:
    python -m src.llm_eval.run --game bait_vgfmri4 --model /path/to/model
    python -m src.llm_eval.run --game bait_vgfmri4 --mock  # Test without LLM
"""

import argparse
import sys
import os

# Add repo path for imports
repo_path = '/'.join(os.path.abspath(__file__).split('/')[:-3]) + '/'
sys.path.insert(0, repo_path)

from src.llm_eval.agent import ScaffoldingAgent, run_game


def main():
    parser = argparse.ArgumentParser(
        description='Run LLM scaffolding evaluation on VGDL games'
    )
    parser.add_argument(
        '--game',
        type=str,
        default='bait_vgfmri4',
        help='Game name (e.g., bait_vgfmri4, zelda_vgfmri4)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to LLM model (runs in mock mode if not provided)'
    )
    parser.add_argument(
        '--level',
        type=int,
        default=0,
        help='Starting level (default: 0)'
    )
    parser.add_argument(
        '--history-k',
        type=int,
        default=20,
        help='Number of recent actions to include in prompt'
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=600,
        help='Maximum steps before timeout'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='out/',
        help='Output directory for JSON logs (default: out/)'
    )
    parser.add_argument(
        '--mock',
        action='store_true',
        help='Run in mock mode with random actions (no LLM)'
    )
    parser.add_argument(
        '--max-model-len',
        type=int,
        default=2**14,
        help='Max context length in tokens'
    )
    parser.add_argument(
        '--n-gpus',
        type=int,
        default=None,
        help='Number of GPUs for tensor parallelism (default: all available)'
    )
    parser.add_argument(
        '--list-games',
        action='store_true',
        help='List available games and exit'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output: show full reasoning, note_to_self, and commitment'
    )
    parser.add_argument(
        '--system-prompt',
        type=str,
        default=None,
        help='Path to system prompt file (uses default prompt if not set)'
    )
    parser.add_argument(
        '--wandb-project',
        type=str,
        default='vgdl-llm',
        help='W&B project name'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed for reproducibility'
    )

    args = parser.parse_args()

    # List games mode
    if args.list_games:
        from src.utils import get_repo_path
        games_dir = get_repo_path() + 'games/'
        games = [d.replace('_v0', '') for d in os.listdir(games_dir)
                 if os.path.isdir(os.path.join(games_dir, d)) and d.endswith('_v0')]
        print("Available games:")
        for game in sorted(games):
            print(f"  - {game}")
        return

    # Validate game exists
    from src.utils import get_repo_path
    game_path = get_repo_path() + f'games/{args.game}_v0/'
    if not os.path.exists(game_path):
        print(f"Error: Game '{args.game}' not found at {game_path}")
        print("Use --list-games to see available games")
        sys.exit(1)

    # Determine model path
    model_path = None if args.mock else args.model

    if model_path is None and not args.mock:
        print("Warning: No model specified, running in mock mode with random actions")
        print("Use --model to specify an LLM model path, or --mock to suppress this warning")

    # Run evaluation
    print(f"\n{'='*60}")
    print(f"Running LLM Scaffolding Evaluation")
    print(f"{'='*60}")
    print(f"Game: {args.game}")
    print(f"Model: {model_path or 'MOCK (random actions)'}")
    print(f"Starting Level: {args.level}")
    print(f"History K: {args.history_k}")
    print(f"Max Steps: {args.max_steps}")
    print(f"Output Dir: {args.output_dir}")
    if model_path:
        n_gpus_str = str(args.n_gpus) if args.n_gpus else 'all available'
        print(f"Max Context: {args.max_model_len}")
        print(f"N GPUs: {n_gpus_str}")
    if args.system_prompt:
        print(f"System Prompt: {args.system_prompt}")
    if args.wandb_project:
        print(f"W&B Project: {args.wandb_project}")
    print(f"Seed: {args.seed}")
    print(f"{'='*60}\n")

    results = run_game(
        game_name=args.game,
        model_path=model_path,
        start_level=args.level,
        history_k=args.history_k,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        max_model_len=args.max_model_len,
        n_gpus=args.n_gpus,
        verbose=args.verbose,
        system_prompt_path=args.system_prompt,
        wandb_project=args.wandb_project,
        seed=args.seed,
    )

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Outcome: {results['outcome']}")
    print(f"Final Level: {results['final_level']}")
    print(f"Total Steps: {results['total_steps']}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
