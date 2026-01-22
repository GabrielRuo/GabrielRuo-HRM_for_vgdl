#!/usr/bin/env python3
"""
Integration test for converted VGDL games.
Tests that converted games can be loaded with the Game class.
"""

import sys
import os
from pathlib import Path

# Add repo path
sys.path.append('/home/ubuntu/infer-vgdl')

from src.utils import get_repo_path, load_vgdl, TimeDict
from src.game.game import Game
import src.vgdl as vgdl


def test_game_loads(game_dir: Path) -> bool:
    """Test that a game directory loads and initializes correctly."""

    game_name_full = game_dir.name.replace('_v0', '')
    print(f"Testing {game_name_full}...", end=" ")

    # Build minimal params
    params = {
        'path': get_repo_path(),
        'time_tracker': TimeDict(),
        'max_steps': 100,
        'game_params': {'block_size': 50},
        'agent': {'reaction_time': 4},
    }

    # Find rule file and level files
    all_files = list(game_dir.glob('*.txt'))
    rule_files = [f for f in all_files if '_lvl' not in f.name]
    level_files = [f for f in all_files if '_lvl' in f.name]

    if not rule_files:
        print(f"FAILED: No rule file found")
        return False

    rule_file = rule_files[0]

    # Sort level files
    import re
    level_files.sort(key=lambda f: int(re.search(r'_lvl(\d+)', f.name).group(1)))

    # Load VGDL script
    vgdl_script = load_vgdl(str(rule_file))

    # Load layouts
    layouts = []
    formats = []
    for lf in level_files:
        with open(lf, 'r') as f:
            layout = f.read()
        layout_split = layout.strip().split('\n')
        if layout_split:
            formats.append((len(layout_split[0]), len(layout_split)))
        layouts.append(layout)

    if not layouts:
        print(f"FAILED: No level files found")
        return False

    # Parse VGDL to get character mapping and colors
    try:
        sprites, interactions, mapping, terminations, args = \
            vgdl.VGDLParser().parse_game_for_theory(vgdl_script)

        character_mapping = {}
        for map_entry in mapping:
            names, character = map_entry
            names = [n for n in names if n != 'floor']
            if names:
                character_mapping[character] = names

        colors = {}
        for sprite in sprites:
            if sprite[0] != 'floor':
                colors[sprite[0]] = sprite[2]['img'].split('/')[1]

    except Exception as e:
        print(f"FAILED: Error parsing VGDL: {e}")
        return False

    # Build true_game_info
    params['true_game_info'] = {
        'vgdl_script': vgdl_script,
        'layouts': layouts,
        'formats': formats,
        'character_mapping': character_mapping,
        'colors': colors,
        'step_by_step': False,
        'fps': 20,
        'null_action': 4,
    }

    # Create game instance
    try:
        game = Game(params, vgdl_script=vgdl_script, is_true=True)
    except Exception as e:
        print(f"FAILED: Error creating Game: {e}")
        return False

    # Test reset
    try:
        info = game.reset(lvl=0)
    except Exception as e:
        print(f"FAILED: Error resetting game: {e}")
        return False

    # Test step
    try:
        info, reward, done, truncated = game.step(1)  # Try moving down
    except Exception as e:
        print(f"FAILED: Error stepping game: {e}")
        return False

    print(f"PASSED")
    return True


def main():
    """Test all converted games."""
    games_dir = Path('/home/ubuntu/infer-vgdl/games')

    # Find all converted game directories (those with vgfmri in the name)
    converted_games = sorted([d for d in games_dir.iterdir()
                             if d.is_dir() and 'vgfmri' in d.name])

    print(f"Found {len(converted_games)} converted games to test\n")

    passed = 0
    failed = 0

    for game_dir in converted_games:
        if test_game_loads(game_dir):
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(converted_games)} games")
    print(f"{'='*60}")

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
