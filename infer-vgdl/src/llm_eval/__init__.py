"""
LLM Evaluation Scaffolding for VGDL Games.

This module provides a scaffolding system that:
1. Runs VGDL games and captures state/events
2. Formats game state and action history into LLM prompts
3. Parses LLM responses (JSON with reasoning, note_to_self, commitment, action)
4. Executes actions and maintains history across turns
5. Auto-restarts on death, auto-advances on level win

Components:
    EventLogger: Converts game events to action log strings
    StateFormatter: Formats current state for prompt
    PromptBuilder: Builds complete user prompts
    ResponseParser: Parses LLM JSON responses
    ScaffoldingAgent: Main game loop

Usage:
    from src.llm_eval import ScaffoldingAgent, run_game

    # Run with mock actions (no LLM)
    results = run_game('bait_vgfmri4')

    # Run with LLM
    results = run_game('bait_vgfmri4', model_path='/path/to/model')
"""

from src.llm_eval.event_logger import EventLogger
from src.llm_eval.state_formatter import StateFormatter
from src.llm_eval.prompt_builder import PromptBuilder
from src.llm_eval.response_parser import ResponseParser
from src.llm_eval.agent import ScaffoldingAgent, run_game

__all__ = [
    'EventLogger',
    'StateFormatter',
    'PromptBuilder',
    'ResponseParser',
    'ScaffoldingAgent',
    'run_game',
]
