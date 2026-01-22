"""
ScaffoldingAgent: Main game loop orchestrating all LLM scaffolding components.

Handles:
- Running VGDL games and capturing state/events
- Formatting prompts and parsing LLM responses
- Auto-restart on death, auto-advance on level win
- Incremental JSON logging
"""

import hashlib
import json
import os
from datetime import datetime

import gym

from src.utils import register_game, get_repo_path
from src.llm_eval.event_logger import EventLogger
from src.llm_eval.state_formatter import StateFormatter
from src.llm_eval.prompt_builder import PromptBuilder
from src.llm_eval.response_parser import ResponseParser
from src.llm_eval.coordinates import create_transformer_from_state


class ObjectIDMapper:
    """Maps internal VGDL object IDs (e.g., 'goal.1') to abstract IDs ('obj_1').

    This hides the object type names from the LLM, forcing it to learn
    rules through trial and error based on colors only.
    """

    def __init__(self):
        self._internal_to_abstract: dict[str, str] = {}
        self._next_id: int = 1

    def get_abstract_id(self, internal_id: str) -> str:
        """Get or create abstract ID for an internal VGDL ID.

        Args:
            internal_id: Internal VGDL ID like 'goal.1', 'key.1', etc.

        Returns:
            Abstract ID like 'obj_1', 'obj_2', etc.
        """
        if internal_id not in self._internal_to_abstract:
            self._internal_to_abstract[internal_id] = f"obj_{self._next_id}"
            self._next_id += 1
        return self._internal_to_abstract[internal_id]

    def reset(self):
        """Reset mapping for new level."""
        self._internal_to_abstract.clear()
        self._next_id = 1


# Define known interactions per game for coverage tracking
# Each interaction is (color1, effect_name, color2) tuple
# Format: (affected_sprite_color, effect, causing_sprite_color)
# For killSprite: color1 is killed BY color2
# For stepBack: color1 is blocked BY color2
# For bounceForward: color1 is pushed BY color2
#
# TODO: Verify and add interactions for other games (zelda, chase, helper, etc.)
#       Currently only bait_vgfmri4 is verified against the game definition file.
#       See games/<game>_v0/<game>.txt InteractionSet for ground truth.
GAME_INTERACTIONS: dict[str, set[tuple[str, str, str]]] = {
    # Verified against games/bait_vgfmri4_v0/bait_vgfmri4.txt
    'bait_vgfmri4': {
        ('YELLOW', 'killSprite', 'BLUE'),     # avatar killed by hole (avatar hole > killSprite)
        ('YELLOW', 'stepBack', 'PINK'),       # avatar blocked by wall (avatar wall > stepBack)
        ('BROWN', 'bounceForward', 'YELLOW'), # box pushed by avatar (box avatar > bounceForward)
        ('BROWN', 'killSprite', 'BLUE'),      # box killed by hole (box hole > killSprite)
        ('BLUE', 'killSprite', 'BROWN'),      # hole killed by box (hole box > killSprite)
        ('ORANGE', 'killSprite', 'YELLOW'),   # key collected by avatar (key avatar > killSprite)
        ('PURPLE', 'killIfOtherHasMore', 'YELLOW'),  # goal killed if avatar has key
        ('BLACK', 'killSprite', 'YELLOW'),    # mushroom collected by avatar, +10
    },
}


class InteractionTracker:
    """Track unique interactions discovered from game events."""

    def __init__(self, game_name: str):
        """
        Initialize InteractionTracker.

        Args:
            game_name: Name of the game (e.g., 'bait_vgfmri4')
        """
        self.game_name = game_name
        self.seen: set[tuple[str, str, str]] = set()  # (color1, effect, color2)
        self.discovery_order: list[tuple[int, tuple[str, str, str]]] = []  # (step, interaction)
        self.total = len(GAME_INTERACTIONS.get(game_name, set()))

    def record_events(
        self,
        events: list,
        prev_state: list,
        step: int,
    ) -> None:
        """Extract and record unique interactions from game events.

        Args:
            events: List of event tuples from game step
            prev_state: State before the action (to look up colors)
            step: Current step number
        """
        for event in events:
            effect_name = event[0]
            sprite1 = event[1]  # (name, obj_id)
            sprite2 = event[2]  # (name, obj_id)

            color1 = self._get_color_from_state(prev_state, sprite1[1])
            color2 = self._get_color_from_state(prev_state, sprite2[1])

            if color1 is None or color2 is None:
                continue

            interaction = (color1, effect_name, color2)
            if interaction not in self.seen:
                self.seen.add(interaction)
                self.discovery_order.append((step, interaction))

    def _get_color_from_state(self, state: list, obj_id: str) -> str | None:
        """Get color name for an object by ID."""
        if state is None:
            return None
        for column in state:
            for cell in column:
                for obj in cell:
                    if obj['obj_id'] == obj_id:
                        color = obj.get('color')
                        if color is None:
                            return None
                        if isinstance(color, str):
                            return color
                        # Convert RGB tuple to color name
                        from src.utils import COLOR_DICT
                        rgb_to_color = {v: k for k, v in COLOR_DICT.items()}
                        rgb_tuple = tuple(color) if isinstance(color, list) else color
                        return rgb_to_color.get(rgb_tuple)
        return None

    @property
    def coverage(self) -> float:
        """Return fraction of known interactions discovered."""
        return len(self.seen) / self.total if self.total else 0.0

    @property
    def interactions_discovered(self) -> int:
        """Return number of unique interactions discovered."""
        return len(self.seen)

    def reset(self) -> None:
        """Reset tracker for a new run (but keep game_name and total)."""
        self.seen.clear()
        self.discovery_order.clear()


class ScaffoldingAgent:
    """Main scaffolding agent that orchestrates LLM gameplay."""

    def __init__(
        self,
        game_name: str,
        model_path: str | None = None,
        history_k: int = 7,
        max_steps: int = 200,
        output_dir: str = 'out/',
        llm: object | None = None,
        max_model_len: int | None = None,
        n_gpus: int | None = None,
        verbose: bool = False,
        system_prompt_path: str | None = None,
        wandb_project: str | None = None,
        seed: int = 0,
    ):
        """
        Initialize ScaffoldingAgent.

        Args:
            game_name: Name of the game (e.g., 'bait_vgfmri4')
            model_path: Path to LLM model (for lazy loading)
            history_k: Number of recent actions to include in prompt
            max_steps: Maximum steps before timeout
            output_dir: Directory for JSON logs
            llm: Optional pre-initialized LLM instance
            max_model_len: Optional max context length (auto-detect if None)
            n_gpus: Number of GPUs for tensor parallelism (auto-detect all if None)
            verbose: If True, print full responses without truncation
            system_prompt_path: Path to system prompt file (uses default if None)
            wandb_project: W&B project name (disables W&B if None)
            seed: Random seed for reproducibility
        """
        self.game_name = game_name
        self.model_path = model_path
        self.history_k = history_k
        self.max_steps = max_steps
        self.output_dir = output_dir
        self.max_model_len = max_model_len
        self.n_gpus = n_gpus
        self.verbose = verbose
        self.system_prompt_path = system_prompt_path
        self.wandb_project = wandb_project

        # Load system prompt from file if specified
        system_prompt = None
        self.system_prompt_hash = None
        if system_prompt_path:
            with open(system_prompt_path, 'r') as f:
                system_prompt = f.read()
            self.system_prompt_hash = hashlib.sha256(system_prompt.encode()).hexdigest()[:8]

        # Components
        self.event_logger = EventLogger()
        self.state_formatter = StateFormatter()
        self.prompt_builder = PromptBuilder(system_prompt=system_prompt)
        self.response_parser = ResponseParser()
        self._llm = llm

        # Interaction tracker
        self.interaction_tracker = InteractionTracker(game_name)

        # W&B integration
        self._wandb_run = None
        self._wandb_save_interval = 20  # Save JSON file every N steps
        self._last_wandb_save_step = 0
        self._log_filepath = None  # Track current log file path
        if wandb_project:
            import wandb
            self._wandb_run = wandb.init(
                project=wandb_project,
                config={
                    'game': game_name,
                    'model': model_path,
                    'system_prompt_path': system_prompt_path,
                    'system_prompt_hash': self.system_prompt_hash,
                    'history_k': history_k,
                    'max_steps': max_steps,
                    'seed': seed,
                },
            )
            # Initialize Weave for LLM call tracing (integrates with W&B run)
            self._init_weave()

        # State (reset in run())
        self.action_history: list[str] = []
        self.note_to_self: str = ""
        self.commitment: str = ""
        self.total_score: int = 0
        self.step_num: int = 0
        self.current_level: int = 0
        self.attempt: int = 1

        # Object ID mapper (hides internal VGDL object names from LLM)
        self.id_mapper = ObjectIDMapper()

        # Track resource name -> color mapping (for inventory display)
        self.resource_colors: dict[str, str] = {}

        # Logging
        self.log_data: dict = {}

        # Track last valid LLM response for fallback on parse errors
        self._last_valid_response: dict | None = None

        # Game environment
        self.env = None
        self._game_registered = False

    @property
    def llm(self):
        """Lazy-load LLM when first needed."""
        if self._llm is None and self.model_path:
            from src.llm_eval.llm_wrapper import LLMWrapper
            self._llm = LLMWrapper(
                self.model_path,
                max_model_len=self.max_model_len,
                n_gpus=self.n_gpus,
            )
        return self._llm

    def _init_weave(self) -> None:
        """Initialize Weave for LLM call tracing."""
        import weave
        # Initialize weave - it will automatically connect to the active W&B run
        weave.init(self.wandb_project)
        print("[W&B] Weave initialized for LLM tracing")

    def _register_and_make_env(self, level: int = 0) -> None:
        """Register game with gym and create environment."""
        repo_path = get_repo_path()
        game_path = f"{repo_path}games/{self.game_name}_v0/"

        # Check if game exists
        game_file = os.path.join(game_path, f"{self.game_name}.txt")
        level_file = os.path.join(game_path, f"{self.game_name}_lvl{level}.txt")

        if not os.path.exists(game_file):
            raise FileNotFoundError(f"Game file not found: {game_file}")
        if not os.path.exists(level_file):
            raise FileNotFoundError(f"Level file not found: {level_file}")

        game_id = f'{self.game_name}-v0'

        # Register game (gym handles re-registration gracefully)
        if not self._game_registered:
            register_game(self.game_name, level=level)
            self._game_registered = True

        # Create environment
        self.env = gym.make(game_id, level_file=level_file)

    def _count_levels(self) -> int:
        """Count available levels for this game."""
        repo_path = get_repo_path()
        game_path = f"{repo_path}games/{self.game_name}_v0/"

        level = 0
        while os.path.exists(os.path.join(game_path, f"{self.game_name}_lvl{level}.txt")):
            level += 1
        return level

    def run(self, start_level: int = 0) -> dict:
        """
        Run game from start_level until all levels complete or max_steps.

        Args:
            start_level: Level to start from

        Returns:
            Dict with final results including outcome, total_steps, final_level
        """
        # Initialize state
        self.action_history = []
        self.note_to_self = ""
        self.commitment = ""
        self.total_score = 0
        self.step_num = 0
        self.current_level = start_level
        self.attempt = 1
        self._last_valid_response = None

        # Initialize log
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_data = {
            'game': self.game_name,
            'model': self.model_path,
            'start_level': start_level,
            'history_k': self.history_k,
            'max_steps': self.max_steps,
            'started_at': timestamp,
            'steps': [],
            'final_level': start_level,
            'total_steps': 0,
            'outcome': 'running',
        }

        # Determine number of levels
        num_levels = self._count_levels()
        print(f"Game {self.game_name} has {num_levels} levels")

        # Main game loop
        while self.step_num < self.max_steps and self.current_level < num_levels:
            print(f"\n=== Level {self.current_level}, Attempt {self.attempt} ===")

            level_start_step = self.step_num
            won, died = self._run_level(self.current_level)
            level_steps = self.step_num - level_start_step

            if won:
                print(f"Level {self.current_level} WON!")
                # Log level completion to W&B
                if self._wandb_run:
                    import wandb
                    wandb.log({
                        'level_completed': self.current_level,
                        'level_steps': level_steps,
                        'level_attempts': self.attempt,
                        'level_outcome': 'won',
                    })
                self.current_level += 1
                self.attempt = 1
                self.commitment = ""
                self.total_score = 0
            elif died:
                print(f"Level {self.current_level} - DIED, restarting...")
                # Log level attempt to W&B
                if self._wandb_run:
                    import wandb
                    wandb.log({
                        'level_completed': self.current_level,
                        'level_steps': level_steps,
                        'level_attempts': self.attempt,
                        'level_outcome': 'died',
                    })
                self.attempt += 1
                self.commitment = ""
                self.total_score = 0

        # Determine final outcome
        if self.current_level >= num_levels:
            self.log_data['outcome'] = 'won_all'
        elif self.step_num >= self.max_steps:
            self.log_data['outcome'] = 'timeout'
        else:
            self.log_data['outcome'] = 'incomplete'

        self.log_data['final_level'] = self.current_level
        self.log_data['total_steps'] = self.step_num
        self.log_data['finished_at'] = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Add interaction coverage to log
        self.log_data['interactions_discovered'] = self.interaction_tracker.interactions_discovered
        self.log_data['interaction_coverage'] = self.interaction_tracker.coverage
        self.log_data['discovery_order'] = [
            {'step': step, 'interaction': list(interaction)}
            for step, interaction in self.interaction_tracker.discovery_order
        ]

        self._save_log_final()

        # Finish W&B run
        if self._wandb_run:
            import wandb
            wandb.log({
                'final_outcome': self.log_data['outcome'],
                'final_level': self.current_level,
                'total_steps': self.step_num,
                'final_interactions_discovered': self.interaction_tracker.interactions_discovered,
                'final_interaction_coverage': self.interaction_tracker.coverage,
            })
            wandb.finish()

        return {
            'outcome': self.log_data['outcome'],
            'final_level': self.current_level,
            'total_steps': self.step_num,
        }

    def _run_level(self, lvl: int) -> tuple[bool, bool]:
        """
        Run single level.

        Args:
            lvl: Level number to run

        Returns:
            Tuple of (won, died)
        """
        # Reset object ID mapper and resource colors for new level
        self.id_mapper.reset()
        self.resource_colors = {}

        # Setup environment for this level
        self._register_and_make_env(lvl)
        obs, info = self.env.unwrapped.reset()

        prev_state = info['state']
        prev_score = 0
        won = False
        died = False

        while self.step_num < self.max_steps and not won and not died:
            self.step_num += 1

            # Get current state info
            state = info['state']

            # Get avatar resources if available
            resources = self._get_avatar_resources(state)

            # Format state for prompt
            formatted_state = self.state_formatter.format_state(
                state=state,
                score=self.total_score,
                reward=0,  # Will be updated after action
                resources=resources,
                resource_colors=self.resource_colors,
                id_mapper=self.id_mapper,
            )

            # Build prompt
            messages = self.prompt_builder.build_messages(
                step_num=self.step_num,
                action_history=self.action_history[-self.history_k:],
                formatted_state=formatted_state,
                note_to_self=self.note_to_self,
                commitment=self.commitment,
                level=lvl,
                attempt=self.attempt,
            )

            # Get LLM response
            response_dict, raw_response = self._get_llm_response(messages)

            # Parse action
            action_str = response_dict['action']
            action_idx = self.response_parser.action_to_index(action_str)

            # Execute action (use unwrapped to avoid gym wrapper compatibility issues)
            state_img, reward, is_over, truncated, info = self.env.unwrapped.step(action_idx)

            # Check win/lose
            self.env.unwrapped.game._check_terminations()
            won = self.env.unwrapped.game.won
            lose = self.env.unwrapped.game.lose
            died = lose

            # Get events
            events = info.get('events_triggered', [])

            # Track interactions for coverage metrics
            self.interaction_tracker.record_events(events, prev_state, self.step_num)

            # Track resource colors from collect events
            new_resources = self._get_avatar_resources(info['state']) or {}
            self._update_resource_colors(resources or {}, new_resources, events, prev_state)

            # Update score
            self.total_score += int(reward)

            # Log action
            action_log = self.event_logger.log_action(
                step_num=self.step_num,
                action=action_idx,
                prev_state=prev_state,
                curr_state=info['state'],
                events=events,
                reward=reward,
                won=won,
                lose=lose,
                prev_score=prev_score,
                curr_score=self.total_score,
                id_mapper=self.id_mapper,
            )

            # Update history
            self.action_history.append(action_log)

            # Update scaffolding state from response
            self.note_to_self = response_dict['note_to_self']
            self.commitment = response_dict['commitment']

            # Log step
            step_log = {
                'step': self.step_num,
                'level': lvl,
                'attempt': self.attempt,
                'action': action_str,
                'action_log': action_log,
                'response': response_dict,
                'state_summary': f"Avatar at {self._get_avatar_pos(info['state'])}, Score: {self.total_score}",
                'reward': reward,
                'won': won,
                'lose': lose,
                # Debug: raw prompts and response
                'system_prompt': messages[0]['content'],
                'user_prompt': messages[1]['content'],
                'raw_response': raw_response,
            }
            self.log_data['steps'].append(step_log)

            # Log to W&B
            if self._wandb_run:
                import wandb
                wandb.log({
                    'step': self.step_num,
                    'level': lvl,
                    'attempt': self.attempt,
                    'reward': reward,
                    'cumulative_score': self.total_score,
                    'won': won,
                    'lose': lose,
                    'interactions_discovered': self.interaction_tracker.interactions_discovered,
                    'interaction_coverage': self.interaction_tracker.coverage,
                })

            # Print progress
            self._print_progress(action_log, response_dict)

            # Save incrementally
            self._save_log_incremental()

            # Update for next iteration
            prev_state = info['state']
            prev_score = self.total_score

            if is_over or won or lose:
                break

        return won, died

    def _get_llm_response(self, messages: list[dict]) -> tuple[dict, str]:
        """Get response from LLM and parse it.

        Returns:
            Tuple of (parsed_response_dict, raw_response_string)

        Raises:
            ValueError: If response cannot be parsed, with context usage info included
        """
        if self.llm is None:
            # Mock response for testing without LLM
            mock = self._mock_response()
            return mock, "(mock response)"

        # Get raw response from LLM
        raw_response, context_info = self.llm.generate(messages)

        # Store context info for error reporting (accessed in except block below)
        self._last_context_info = context_info

        # Parse response - on failure, return "wait" action with last valid fields
        try:
            parsed = self.response_parser.parse(raw_response)
            # Store successful response for fallback
            self._last_valid_response = parsed
        except ValueError as e:
            print(
                f"[WARN] Parse error: {e}\n"
                f"Raw response: {raw_response}\n"
                f"Context usage: {context_info['input_tokens']:,} / {context_info['max_tokens']:,} tokens "
                f"({context_info['pct_capacity']:.1f}%)\n"
                f"Falling back to 'wait' action."
            )
            # Build fallback response with "wait" action
            if self._last_valid_response:
                parsed = {
                    'reasoning': f"[Parse error - waiting] {self._last_valid_response.get('reasoning', '')}",
                    'note_to_self': self._last_valid_response.get('note_to_self', ''),
                    'commitment': self._last_valid_response.get('commitment', ''),
                    'action': 'wait',
                }
            else:
                parsed = {
                    'reasoning': '[Parse error - no previous response to carry forward]',
                    'note_to_self': '',
                    'commitment': '',
                    'action': 'wait',
                }

        return parsed, raw_response

    def _mock_response(self) -> dict:
        """Return mock response for testing without LLM."""
        import random
        actions = ['up', 'down', 'left', 'right', 'wait']
        return {
            'reasoning': 'Testing without LLM - random action',
            'note_to_self': '- Testing mode',
            'commitment': 'Random exploration',
            'action': random.choice(actions),
        }

    def _get_avatar_pos(self, state: list) -> tuple | None:
        """Get avatar position from state in Cartesian coordinates."""
        if state is None:
            return None
        transformer = create_transformer_from_state(state)
        for x, column in enumerate(state):
            for y, cell in enumerate(column):
                for obj in cell:
                    if obj['name'] == 'avatar':
                        return transformer.to_cartesian(x, y)
        return None

    def _get_avatar_resources(self, state: list) -> dict | None:
        """Get avatar resources from state."""
        if state is None:
            return None
        for column in state:
            for cell in column:
                for obj in cell:
                    if obj['name'] == 'avatar':
                        return obj.get('resources', {})
        return None

    def _update_resource_colors(
        self,
        prev_resources: dict,
        new_resources: dict,
        events: list,
        prev_state: list,
    ) -> None:
        """Track resource colors when objects are collected.

        When a resource count increases and there's a killSprite event where
        the avatar killed something, we associate that object's color with
        the resource.
        """
        # Find resources that increased
        for res_name, new_count in new_resources.items():
            old_count = prev_resources.get(res_name, 0)
            if new_count > old_count and res_name not in self.resource_colors:
                # Resource increased - find the collected object's color
                for event in events:
                    effect_name = event[0]
                    if effect_name == 'killSprite':
                        sprite1 = event[1]  # (name, obj_id) - killed sprite
                        sprite2 = event[2]  # (name, obj_id) - killer
                        name1, obj_id1 = sprite1
                        name2, obj_id2 = sprite2
                        # Check if avatar killed something (collect event)
                        if name2 == 'avatar':
                            color = self._get_object_color_by_id(prev_state, obj_id1)
                            if color:
                                self.resource_colors[res_name] = color
                                break

    def _get_object_color_by_id(self, state: list, obj_id: str) -> str | None:
        """Get color name for an object by ID."""
        if state is None:
            return None
        for column in state:
            for cell in column:
                for obj in cell:
                    if obj['obj_id'] == obj_id:
                        color = obj.get('color')
                        if color is None:
                            return None
                        if isinstance(color, str):
                            return color
                        # Convert RGB tuple to color name
                        from src.utils import COLOR_DICT
                        rgb_to_color = {v: k for k, v in COLOR_DICT.items()}
                        rgb_tuple = tuple(color) if isinstance(color, list) else color
                        return rgb_to_color.get(rgb_tuple)
        return None

    def _print_progress(self, action_log: str, response: dict) -> None:
        """Print step progress to console."""
        print(f"\n[Step {self.step_num}]")
        if self.verbose:
            print(f"  Reasoning: {response['reasoning']}")
            print(f"  Note to self: {response['note_to_self']}")
            print(f"  Commitment: {response['commitment']}")
        else:
            print(f"  Reasoning: {response['reasoning'][:100]}...")
            if response['commitment']:
                print(f"  Commitment: {response['commitment'][:60]}")
        print(f"  Action: {response['action']}")
        print(f"  Result: {action_log}")

    def _save_log_incremental(self) -> None:
        """Save current log_data to JSON file (overwrites) and sync to W&B."""
        os.makedirs(self.output_dir, exist_ok=True)

        timestamp = self.log_data.get('started_at', datetime.now().strftime("%Y%m%d_%H%M%S"))
        filename = f"{self.game_name}_lvl{self.log_data['start_level']}_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        self._log_filepath = filepath

        with open(filepath, 'w') as f:
            json.dump(self.log_data, f, indent=2)

        # Periodically save to W&B
        if self._wandb_run and (self.step_num - self._last_wandb_save_step >= self._wandb_save_interval):
            self._save_to_wandb()
            self._last_wandb_save_step = self.step_num

    def _save_to_wandb(self) -> None:
        """Save JSON file to W&B."""
        if not self._wandb_run or not self._log_filepath:
            return

        import wandb

        # Save the JSON file to the run
        wandb.save(self._log_filepath, policy="live")

    def _save_log_final(self) -> None:
        """Save final log with completion info and upload to W&B."""
        self._save_log_incremental()

        # Final W&B save
        if self._wandb_run and self._log_filepath:
            import wandb
            wandb.save(self._log_filepath, policy="end")

        print(f"\nLog saved to {self.output_dir}")


def run_game(
    game_name: str,
    model_path: str | None = None,
    start_level: int = 0,
    history_k: int = 7,
    max_steps: int = 200,
    output_dir: str = 'out/',
    max_model_len: int | None = None,
    n_gpus: int | None = None,
    verbose: bool = False,
    system_prompt_path: str | None = None,
    wandb_project: str | None = None,
    seed: int = 0,
) -> dict:
    """
    Convenience function to run a game evaluation.

    Args:
        game_name: Name of the game
        model_path: Path to LLM model (optional, runs in mock mode if None)
        start_level: Level to start from
        history_k: Number of actions to include in history
        max_steps: Maximum steps before timeout
        output_dir: Directory for output logs
        max_model_len: Optional max context length (auto-detect if None)
        n_gpus: Number of GPUs for tensor parallelism (auto-detect all if None)
        verbose: If True, print full responses without truncation
        system_prompt_path: Path to system prompt file (uses default if None)
        wandb_project: W&B project name (disables W&B if None)
        seed: Random seed for reproducibility

    Returns:
        Results dict with outcome, final_level, total_steps
    """
    # Set random seeds for reproducibility
    import random
    random.seed(seed)

    agent = ScaffoldingAgent(
        game_name=game_name,
        model_path=model_path,
        history_k=history_k,
        max_steps=max_steps,
        output_dir=output_dir,
        max_model_len=max_model_len,
        n_gpus=n_gpus,
        system_prompt_path=system_prompt_path,
        wandb_project=wandb_project,
        verbose=verbose,
        seed=seed,
    )

    return agent.run(start_level=start_level)
