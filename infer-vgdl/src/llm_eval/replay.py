"""
ReplayEngine: Visual replay of VGDL agent logs.

Loads JSON output logs and allows manual inspection of agent decisions,
displaying the game state alongside reasoning, note_to_self, and commitment messages.
"""

import json
import os

import pygame

import gym
from src.utils import register_game, get_repo_path
from src.vgdl.render.pygame import PygameRenderer
from src.llm_eval.response_parser import ResponseParser


class PromptPanel:
    """Renders the left panel showing the user prompt fed to the LLM."""

    def __init__(self, width: int, height: int, font_size: int = 14):
        self.width = width
        self.height = height
        self.font_size = font_size

        pygame.font.init()
        self.font = pygame.font.SysFont('monospace', font_size)
        self.small_font = pygame.font.SysFont('monospace', font_size - 2)

        # Colors
        self.bg_color = (35, 40, 45)
        self.text_color = (200, 200, 200)
        self.header_color = (100, 180, 255)
        self.section_color = (180, 140, 255)

    def _wrap_text(self, text: str, max_width: int) -> list[str]:
        """Word-wrap text to fit within max_width pixels."""
        words = text.split()
        lines = []
        current_line = ""

        for word in words:
            test_line = current_line + " " + word if current_line else word
            if self.font.size(test_line)[0] <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                if self.font.size(word)[0] > max_width:
                    while word:
                        for i in range(len(word), 0, -1):
                            if self.font.size(word[:i])[0] <= max_width:
                                lines.append(word[:i])
                                word = word[i:]
                                break
                        else:
                            lines.append(word[0])
                            word = word[1:]
                    current_line = ""
                else:
                    current_line = word

        if current_line:
            lines.append(current_line)

        return lines if lines else [""]

    def render(self, step_info: dict | None) -> pygame.Surface:
        """Render the prompt panel.

        Args:
            step_info: Current step data from log, or None for initial state

        Returns:
            pygame.Surface with rendered prompt panel
        """
        surface = pygame.Surface((self.width, self.height))
        surface.fill(self.bg_color)

        padding = 10
        max_text_width = self.width - 2 * padding
        y = padding

        # Header
        header = "USER PROMPT"
        header_surf = self.font.render(header, True, self.header_color)
        surface.blit(header_surf, (padding, y))
        y += self.font_size + 10

        if step_info is None:
            msg = "(No prompt yet - initial state)"
            msg_surf = self.small_font.render(msg, True, self.text_color)
            surface.blit(msg_surf, (padding, y))
        else:
            user_prompt = step_info.get('user_prompt', '')
            if not user_prompt:
                user_prompt = "(user_prompt not found in log)"

            # Render prompt with line wrapping
            # Handle existing newlines in the prompt
            for line in user_prompt.split('\n'):
                if not line.strip():
                    y += self.font_size // 2
                    continue

                wrapped = self._wrap_text(line, max_text_width)
                for wrapped_line in wrapped:
                    if y > self.height - padding - self.font_size:
                        # Out of space, show ellipsis
                        ellipsis = self.small_font.render("...", True, self.text_color)
                        surface.blit(ellipsis, (padding, y))
                        return surface

                    text_surf = self.small_font.render(wrapped_line, True, self.text_color)
                    surface.blit(text_surf, (padding, y))
                    y += self.font_size

        return surface


class TextPanel:
    """Renders the right text info panel with word wrapping."""

    def __init__(self, width: int, height: int, font_size: int = 16):
        self.width = width
        self.height = height
        self.font_size = font_size

        pygame.font.init()
        self.font = pygame.font.SysFont('monospace', font_size)
        self.small_font = pygame.font.SysFont('monospace', font_size - 2)

        # Colors
        self.bg_color = (40, 40, 50)
        self.text_color = (220, 220, 220)
        self.header_color = (100, 180, 255)
        self.section_color = (255, 200, 100)
        self.action_color = (100, 255, 150)
        self.help_color = (150, 150, 170)

    def _wrap_text(self, text: str, max_width: int) -> list[str]:
        """Word-wrap text to fit within max_width pixels."""
        words = text.split()
        lines = []
        current_line = ""

        for word in words:
            test_line = current_line + " " + word if current_line else word
            if self.font.size(test_line)[0] <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                if self.font.size(word)[0] > max_width:
                    while word:
                        for i in range(len(word), 0, -1):
                            if self.font.size(word[:i])[0] <= max_width:
                                lines.append(word[:i])
                                word = word[i:]
                                break
                        else:
                            lines.append(word[0])
                            word = word[1:]
                    current_line = ""
                else:
                    current_line = word

        if current_line:
            lines.append(current_line)

        return lines if lines else [""]

    def render(
        self,
        step_info: dict | None,
        total_steps: int,
        current_step: int,
        paused: bool,
        level: int,
        attempt: int,
    ) -> pygame.Surface:
        """Render the text panel.

        Args:
            step_info: Current step data from log, or None for initial state
            total_steps: Total number of steps in the log
            current_step: Current step index (0-based)
            paused: Whether playback is paused
            level: Current level
            attempt: Current attempt

        Returns:
            pygame.Surface with rendered text panel
        """
        surface = pygame.Surface((self.width, self.height))
        surface.fill(self.bg_color)

        padding = 10
        max_text_width = self.width - 2 * padding
        y = padding

        # Header: Step and status
        status_str = "[PAUSED]" if paused else "[PLAYING]"
        header = f"Step: {current_step}/{total_steps}  {status_str}"
        header_surf = self.font.render(header, True, self.header_color)
        surface.blit(header_surf, (padding, y))
        y += self.font_size + 8

        # Level and attempt
        level_str = f"Level: {level}  Attempt: {attempt}"
        level_surf = self.font.render(level_str, True, self.text_color)
        surface.blit(level_surf, (padding, y))
        y += self.font_size + 15

        if step_info is None:
            msg = "(Initial state - press Right to step forward)"
            msg_surf = self.font.render(msg, True, self.help_color)
            surface.blit(msg_surf, (padding, y))
            y += self.font_size + 20
        else:
            response = step_info.get('response', {})

            # REASONING section
            y = self._render_section(
                surface, "REASONING:", response.get('reasoning', ''),
                padding, y, max_text_width, max_lines=8
            )

            # NOTE TO SELF section - display as-is without transformation
            note = response.get('note_to_self', '')
            if isinstance(note, list):
                # If it's a list, just join with newlines
                note = '\n'.join(str(item) for item in note)
            else:
                note = str(note)
            y = self._render_section(
                surface, "NOTE TO SELF:", note,
                padding, y, max_text_width, max_lines=10
            )

            # COMMITMENT section
            y = self._render_section(
                surface, "COMMITMENT:", response.get('commitment', ''),
                padding, y, max_text_width, max_lines=2
            )

            # ACTION and RESULT section
            action_str = step_info.get('action', '').upper()
            action_log = step_info.get('action_log', '')

            y += 5
            action_header = self.font.render("ACTION:", True, self.section_color)
            surface.blit(action_header, (padding, y))
            y += self.font_size + 2

            action_surf = self.font.render(f"  {action_str}", True, self.action_color)
            surface.blit(action_surf, (padding, y))
            y += self.font_size + 8

            result_header = self.font.render("RESULT:", True, self.section_color)
            surface.blit(result_header, (padding, y))
            y += self.font_size + 2

            for line in self._wrap_text(action_log, max_text_width - 20):
                result_surf = self.font.render(f"  {line}", True, self.text_color)
                surface.blit(result_surf, (padding, y))
                y += self.font_size + 2

            # Win/Lose indicator
            if step_info.get('won'):
                y += 10
                win_surf = self.font.render("[WIN]", True, (50, 255, 50))
                surface.blit(win_surf, (padding, y))
                y += self.font_size + 5
            elif step_info.get('lose'):
                y += 10
                lose_surf = self.font.render("[LOSE]", True, (255, 50, 50))
                surface.blit(lose_surf, (padding, y))
                y += self.font_size + 5

        # Render help at bottom
        self._render_help(surface, padding)

        return surface

    def _render_section(
        self,
        surface: pygame.Surface,
        header: str,
        content: str,
        padding: int,
        y: int,
        max_width: int,
        max_lines: int = 10,
    ) -> int:
        """Render a section with header and wrapped content."""
        header_surf = self.font.render(header, True, self.section_color)
        surface.blit(header_surf, (padding, y))
        y += self.font_size + 4

        if not content:
            content = "(none)"

        # Handle newlines in content
        content_lines = []
        for line in content.split('\n'):
            content_lines.extend(self._wrap_text(line.strip(), max_width - 20))

        # Limit lines
        if len(content_lines) > max_lines:
            content_lines = content_lines[:max_lines - 1] + ["..."]

        for line in content_lines:
            if line:
                text_surf = self.small_font.render(f"  {line}", True, self.text_color)
                surface.blit(text_surf, (padding, y))
                y += self.font_size

        y += 10
        return y

    def _render_help(self, surface: pygame.Surface, padding: int) -> None:
        """Render help text at bottom of panel."""
        help_lines = [
            "--------------------------------",
            "Space/Enter: Play/Pause",
            "Right/Left: Step fwd/back",
            "a/e: Jump to start/end",
            "Up/Down: Jump 10 steps",
            "Q/Escape: Quit",
        ]

        y = self.height - len(help_lines) * (self.font_size + 2) - padding
        for line in help_lines:
            help_surf = self.small_font.render(line, True, self.help_color)
            surface.blit(help_surf, (padding, y))
            y += self.font_size + 2


class ReplayEngine:
    """Main replay engine for VGDL agent logs."""

    def __init__(
        self,
        log_path: str,
        block_size: int = 50,
        panel_width: int = 550,
    ):
        """Initialize replay engine.

        Args:
            log_path: Path to JSON log file
            block_size: Size of each game tile in pixels
            panel_width: Width of each side panel (left and right)
        """
        self.log_path = log_path
        self.block_size = block_size
        self.panel_width = panel_width

        # Load log data
        with open(log_path, 'r') as f:
            self.log_data = json.load(f)

        self.game_name = self.log_data['game']
        self.steps = self.log_data['steps']
        self.total_steps = len(self.steps)

        # Current playback state
        self.current_step = 0  # 0 = initial state, 1 = after first action
        self.paused = True
        self.current_level = self.log_data.get('start_level', 0)
        self.current_attempt = 1

        # Game environment
        self.env = None
        self._game_registered = False

        # Pygame state
        self.screen = None
        self.clock = None
        self.renderer = None
        self.prompt_panel = None  # Left panel for user prompt
        self.text_panel = None    # Right panel for response
        self.running = False

        # Action mapping (from response_parser)
        self.action_map = ResponseParser.ACTION_MAP

    def _setup_environment(self, level: int) -> None:
        """Set up game environment for specified level."""
        repo_path = get_repo_path()
        game_path = f"{repo_path}games/{self.game_name}_v0/"
        level_file = os.path.join(game_path, f"{self.game_name}_lvl{level}.txt")

        if not os.path.exists(level_file):
            raise FileNotFoundError(f"Level file not found: {level_file}")

        game_id = f'{self.game_name}-v0'

        if not self._game_registered:
            register_game(self.game_name, level=level)
            self._game_registered = True

        self.env = gym.make(game_id, level_file=level_file)
        self.env.unwrapped.reset()

        # Create renderer
        self.renderer = PygameRenderer(
            self.env.unwrapped.game,
            self.block_size,
            render_sprites=True
        )

        # Initialize renderer's internal surface for drawing
        # We manually set up the screen surface to avoid calling init_screen
        # which would resize the display and lose our panels
        self.renderer.headless = False
        self.renderer.screen = pygame.Surface(self.renderer.screen_dims)
        self.renderer.screen.fill((255, 255, 255))
        self.renderer.background = self.renderer.screen.copy()

    def _init_pygame(self) -> None:
        """Initialize pygame display."""
        pygame.init()

        # First, set up environment to get game dimensions
        self._setup_environment(self.current_level)

        game_width = self.env.unwrapped.game.width * self.block_size
        game_height = self.env.unwrapped.game.height * self.block_size

        # Total width: left panel + game + right panel
        total_width = self.panel_width + game_width + self.panel_width
        total_height = max(game_height, 700)  # Minimum height for panels

        # Store dimensions for later use
        self._game_width = game_width
        self._game_height = game_height
        self._total_height = total_height

        # Create the main combined window
        self.screen = pygame.display.set_mode((total_width, total_height))
        pygame.display.set_caption(f"VGDL Replay - {self.game_name}")

        self.clock = pygame.time.Clock()

        # Create left panel (user prompt)
        self.prompt_panel = PromptPanel(
            self.panel_width,
            total_height,
            font_size=14
        )

        # Create right panel (response info)
        self.text_panel = TextPanel(
            self.panel_width,
            total_height,
            font_size=16
        )

    def _get_step_info(self) -> dict | None:
        """Get info for current step (or None if before step 1).

        When current_step = N (N >= 1), returns step N's info.
        The game state should show what the LLM saw when making step N's decision.
        """
        if self.current_step < 1 or self.current_step > self.total_steps:
            return None
        return self.steps[self.current_step - 1]

    def _replay_to_step(self, target_step: int) -> None:
        """Replay game to show target step's info with corresponding game state.

        target_step = 0: initial state, no step info shown
        target_step = N (N >= 1): show step N's info, game shows state BEFORE step N's action

        This ensures the game display matches the state the LLM saw when making the decision.
        """
        if target_step < 0:
            target_step = 0
        if target_step > self.total_steps:
            target_step = self.total_steps

        # Handle initial state (step 0)
        if target_step == 0:
            level = self.log_data.get('start_level', 0)
            self.current_level = level
            self.current_attempt = 1
            self._setup_environment(level)
            self.current_step = 0
            return

        # Determine which level/attempt target step is on
        target_info = self.steps[target_step - 1]
        target_level = target_info.get('level', self.log_data.get('start_level', 0))
        target_attempt = target_info.get('attempt', 1)

        # Find where this level/attempt started by looking at steps before target
        boundary_idx = 0  # 0-indexed step to start replaying from
        current_level = self.log_data.get('start_level', 0)
        current_attempt = 1

        for i in range(target_step - 1):  # Look at steps 0 to target_step-2 (0-indexed)
            step = self.steps[i]
            step_level = step.get('level', current_level)
            step_attempt = step.get('attempt', current_attempt)

            if step_level != current_level or step_attempt != current_attempt:
                # Level/attempt changed - update boundary
                boundary_idx = i
                current_level = step_level
                current_attempt = step_attempt

        # If target step is on a different level/attempt, it's the first step on new level
        if target_level != current_level or target_attempt != current_attempt:
            boundary_idx = target_step - 1  # Start fresh at target step

        # Set up the environment for target's level
        self.current_level = target_level
        self.current_attempt = target_attempt
        self._setup_environment(target_level)

        # Execute steps from boundary to target-1 (to get state BEFORE target's action)
        # For target_step = N, we want state after steps boundary to N-2 (0-indexed)
        for i in range(boundary_idx, target_step - 1):
            step = self.steps[i]
            action_str = step['action']
            action_idx = self.action_map.get(action_str.lower(), 4)
            self.env.unwrapped.step(action_idx)

        self.current_step = target_step

    def step_forward(self) -> None:
        """Move to next step, executing the current step's action first."""
        if self.current_step >= self.total_steps:
            return

        # If we're past step 0, execute the current step's action to advance game
        if self.current_step > 0:
            current_info = self.steps[self.current_step - 1]
            action_str = current_info['action']
            action_idx = self.action_map.get(action_str.lower(), 4)
            self.env.unwrapped.step(action_idx)

        # Move to next step
        self.current_step += 1

        # Check for level/attempt change at the new step
        new_info = self.steps[self.current_step - 1]
        new_level = new_info.get('level', self.current_level)
        new_attempt = new_info.get('attempt', self.current_attempt)

        if new_level != self.current_level or new_attempt != self.current_attempt:
            # Level or attempt changed - set up new environment
            self.current_level = new_level
            self.current_attempt = new_attempt
            self._setup_environment(new_level)

    def step_backward(self) -> None:
        """Go one step backward (requires replay from boundary)."""
        if self.current_step <= 0:
            return

        self._replay_to_step(self.current_step - 1)

    def jump_to_step(self, target: int) -> None:
        """Jump to a specific step."""
        self._replay_to_step(target)

    def _draw_grid_coordinates(self, surface: pygame.Surface) -> None:
        """Draw small coordinate labels in each grid cell corner (Cartesian coordinates)."""
        if not hasattr(self, '_coord_font'):
            self._coord_font = pygame.font.SysFont('monospace', 10)

        game_width = self.env.unwrapped.game.width
        game_height = self.env.unwrapped.game.height

        for y in range(game_height):
            for x in range(game_width):
                # Position in pixels (top-left corner of cell)
                px = x * self.block_size + 2
                py = y * self.block_size + 1

                # Convert to Cartesian coordinates for display
                cartesian_y = (game_height - 1) - y
                coord_text = f"{x},{cartesian_y}"
                text_surf = self._coord_font.render(coord_text, True, (80, 80, 80))

                # Draw with slight transparency by blending
                surface.blit(text_surf, (px, py))

    def _render(self) -> None:
        """Render current state to screen."""
        # Clear screen
        self.screen.fill((30, 30, 30))

        step_info = self._get_step_info()

        # Render left panel (user prompt)
        prompt_surface = self.prompt_panel.render(step_info)
        self.screen.blit(prompt_surface, (0, 0))

        # Render game in the center
        self.renderer.draw_all()
        game_surface = self.renderer.screen

        # Draw coordinate labels on game surface
        self._draw_grid_coordinates(game_surface)

        self.screen.blit(game_surface, (self.panel_width, 0))

        # Render right panel (response)
        text_surface = self.text_panel.render(
            step_info=step_info,
            total_steps=self.total_steps,
            current_step=self.current_step,
            paused=self.paused,
            level=self.current_level,
            attempt=self.current_attempt,
        )
        self.screen.blit(text_surface, (self.panel_width + self._game_width, 0))

        pygame.display.flip()

    def _handle_events(self) -> None:
        """Handle keyboard events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    self.running = False
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    self.paused = not self.paused
                elif event.key == pygame.K_RIGHT:
                    self.step_forward()
                elif event.key == pygame.K_LEFT:
                    self.step_backward()
                elif event.key == pygame.K_a:
                    self.jump_to_step(0)
                elif event.key == pygame.K_e:
                    self.jump_to_step(self.total_steps)
                elif event.key == pygame.K_DOWN:
                    self.jump_to_step(min(self.current_step + 10, self.total_steps))
                elif event.key == pygame.K_UP:
                    self.jump_to_step(max(self.current_step - 10, 0))

    def run(self) -> None:
        """Run the replay engine main loop."""
        self._init_pygame()
        self.running = True

        play_timer = 0
        play_interval = 500  # ms between auto-steps when playing

        while self.running:
            self._handle_events()

            # Auto-advance when playing
            if not self.paused:
                play_timer += self.clock.get_time()
                if play_timer >= play_interval:
                    play_timer = 0
                    if self.current_step < self.total_steps:
                        self.step_forward()
                    else:
                        self.paused = True

            self._render()
            self.clock.tick(30)

        self.close()

    def close(self) -> None:
        """Clean up resources."""
        if self.env:
            # The VGDL env might try to close a renderer that doesn't exist.
            # Check if it has a renderer before closing.
            env_renderer = getattr(self.env.unwrapped, 'renderer', None)
            if env_renderer is None:
                # Skip env.close() as it will fail trying to close None renderer
                pass
            else:
                self.env.close()
        pygame.quit()
