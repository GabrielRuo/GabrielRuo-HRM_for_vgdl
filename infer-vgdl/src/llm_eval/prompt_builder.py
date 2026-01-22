"""
PromptBuilder: Builds complete user prompts combining history, state, and scaffolding fields.

Produces prompts following the format specified in plan-for-scaffolding.md.
"""


SYSTEM_PROMPT = """# VGDL Game Agent

You are playing a grid-based video game. Your goal is to win by discovering the rules through trial and error.

## Critical Context
This is a single-turn dialogue. Only your `note_to_self` and `commitment` carry forward between turns.
The game state is fully observable (no fog of war), so there's no need to move around "just to explore".

## What You Know
- You control an avatar on a grid
- Objects are identified by color (e.g., ORANGE, BROWN, GREEN)
- Color determines behavior - all objects of the same color follow the same rules
- You don't know the rules in advance - you must infer them from observations

## Actions
- `up`, `down`, `left`, `right` - Move in that direction
- `action` - Use ability (e.g., fire projectile)
- `wait` - Do nothing for one tick

## Action Log Format
Your recent actions appear as:
`[N] ACTION -> <result> || <world events>`

Examples:
- `[1] RIGHT -> avatar moved (3,3)->(4,3)` - simple move
- `[2] RIGHT -> avatar moved (3,3)->(4,3) pushing obj_8 (RED) (4,3)->(5,3)` - pushed object
- `[3] RIGHT -> avatar moved (3,3)->(4,3) collecting obj_7 (ORANGE), +5` - collected item
- `[4] RIGHT -> avatar blocked by obj_5 (DARKGRAY)` - blocked
- `[5] UP -> avatar moved (2,3)->(2,4), touched obj_4 (GOLD), avatar died, -1 [LOSE]` - death
- `[6] ACTION -> avatar fired WHITE projectile RIGHT, hit obj_4 (PINK), both removed, +2` - projectile
- `[7] WAIT -> no action || obj_4 (GOLD) moved (5,5)->(4,5); obj_15 (RED) spawned at (1,1)` - world events

The `||` separator divides your action's result from independent world events.

## Response Format
Respond with valid JSON only:
```json
{
  "reasoning": "<step-by-step analysis of situation and how to resolve your commitment>",
  "note_to_self": "<tested hypotheses: max 15 items, 10 words each; untested hypotheses: max 20 items, 10 words each>",
  "commitment": "<current goal or what you're testing, max 150 chars>",
  "action": "<up|down|left|right|action|wait>",
}
```

## Game Flow
- [WIN] appears when you complete the level - level number increases, attempt resets to 1
- [LOSE] appears on death or timeout - attempt number increases, level stays the same
- Your `note_to_self` persists across wins and losses - use it to track discoveries

## Strategy
- You should primarily seek out interactions with objects
- Plan your path explicitly and add that to your commitment
- Every object is listed, no need to explore areas
- Avoid repeating the same plans if it doesn't result in new observation
- Explore systematically; track which color interactions you've tested
- NPC objects can interact too, e.g. sometimes you can push one colour into another
- Score changes indicate important interactions
- Use `note_to_self` to remember discoveries across turns
- Use `commitment` to maintain multi-step plans

## Coordinate System
Cartesian coordinates:
- X-axis: left=0, increases rightward. `left` decreases x, `right` increases x.
- Y-axis: bottom=0, increases upward. `up` increases y, `down` decreases y.
Examples:
- (5,2) to (5,4) requires `up` twice (y increases).
- (0, 0) bottom left corner
- (W, H) top right corner

"""


class PromptBuilder:
    """Builds complete user prompts combining history, state, and scaffolding fields."""

    def __init__(self, system_prompt: str | None = None):
        """
        Initialize PromptBuilder.

        Args:
            system_prompt: Optional custom system prompt. Uses default if None.
        """
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def get_system_prompt(self) -> str:
        """Return the system prompt."""
        return self.system_prompt

    def build_user_prompt(
        self,
        step_num: int,
        action_history: list[str],
        formatted_state: str,
        note_to_self: str,
        commitment: str,
        level: int = 0,
        attempt: int = 1,
    ) -> str:
        """
        Build complete user prompt.

        Args:
            step_num: Current step number
            action_history: List of action log strings (already limited to last K)
            formatted_state: Pre-formatted state string from StateFormatter
            note_to_self: Previous turn's note (or empty)
            commitment: Previous turn's commitment (or empty)
            level: Current level number
            attempt: Current attempt number (for this level)

        Returns:
            Complete user prompt string
        """
        lines = []

        # Header with step info
        lines.append(f"# STEP {step_num} (Level {level}, Attempt {attempt})")
        lines.append("")

        # Action history (reversed so most recent is first in display)
        lines.append(f"## LAST {len(action_history)} ACTIONS:")
        if action_history:
            # Show in reverse chronological order (most recent first)
            for log in reversed(action_history):
                lines.append(log)
        else:
            lines.append("(no previous actions)")
        lines.append("")

        # Current state
        lines.append("## CURRENT STATE:")
        lines.append(formatted_state)
        lines.append("")

        # Note to self from previous step
        lines.append("## NOTE TO SELF (from previous STEP):")
        if note_to_self.strip():
            lines.append(note_to_self)
        else:
            lines.append("(none yet)")
        lines.append("")

        # Commitment from previous step
        lines.append("## COMMITMENT (from previous):")
        if commitment.strip():
            lines.append(commitment)
        else:
            lines.append("(none yet)")
        lines.append("")

        # Response instruction
        lines.append("---")
        lines.append("Respond in JSON:")
        lines.append("")

        return "\n".join(lines)

    def build_messages(
        self,
        step_num: int,
        action_history: list[str],
        formatted_state: str,
        note_to_self: str,
        commitment: str,
        level: int = 0,
        attempt: int = 1,
    ) -> list[dict]:
        """
        Build complete message list for LLM.

        Args:
            step_num: Current step number
            action_history: List of action log strings
            formatted_state: Pre-formatted state string
            note_to_self: Previous turn's note
            commitment: Previous turn's commitment
            level: Current level number
            attempt: Current attempt number

        Returns:
            List of message dicts with 'role' and 'content' keys
        """
        user_prompt = self.build_user_prompt(
            step_num=step_num,
            action_history=action_history,
            formatted_state=formatted_state,
            note_to_self=note_to_self,
            commitment=commitment,
            level=level,
            attempt=attempt,
        )

        return [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': user_prompt},
        ]
