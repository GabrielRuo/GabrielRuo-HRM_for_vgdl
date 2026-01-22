"""
EventLogger: Converts game events into human-readable action log strings.

Transforms raw game events (from info['events_triggered']) and state changes
into formatted strings like:
  "[1] RIGHT -> avatar moved (3,3)->(4,3) pushing obj_8 (BROWN)"
"""

from typing import TYPE_CHECKING

from src.utils import COLOR_DICT
from src.llm_eval.coordinates import create_transformer_from_state, CoordinateTransformer

if TYPE_CHECKING:
    from src.llm_eval.agent import ObjectIDMapper

# Map RGB tuples to color names
RGB_TO_COLOR = {v: k for k, v in COLOR_DICT.items()}


class EventLogger:
    """Converts game events to human-readable action log strings."""

    def __init__(self):
        self.action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'WAIT', 'ACTION']
        self._transformer: CoordinateTransformer | None = None

    def _get_display_id(self, internal_id: str, id_mapper: "ObjectIDMapper | None", name: str | None = None) -> str:
        """Get display ID (abstract or internal) for an object.

        Walls and other structural objects are exempt from ID mapping.
        """
        # Walls don't get abstract IDs - just show as "wall"
        if name in ('wall', 'floor', 'background'):
            return name
        if id_mapper is not None:
            return id_mapper.get_abstract_id(internal_id)
        return internal_id

    def log_action(
        self,
        step_num: int,
        action: int,
        prev_state: list,
        curr_state: list,
        events: list,
        reward: float,
        won: bool,
        lose: bool,
        prev_score: int,
        curr_score: int,
        id_mapper: "ObjectIDMapper | None" = None,
    ) -> str:
        """
        Returns formatted action log string.

        Args:
            step_num: Current step number
            action: Action index (0-5)
            prev_state: 2D grid before action
            curr_state: 2D grid after action
            events: List of (effect_name, (name1, obj_id1), (name2, obj_id2))
            reward: Score delta for this step
            won: Whether game was won
            lose: Whether game was lost
            prev_score: Score before action
            curr_score: Score after action
            id_mapper: ObjectIDMapper to convert internal IDs to abstract IDs

        Returns:
            Formatted action log string
        """
        action_name = self.action_names[action]
        parts = []

        # Create transformer for Cartesian coordinates
        # Use curr_state if available, else prev_state
        state_for_dims = curr_state if curr_state else prev_state
        if state_for_dims:
            self._transformer = create_transformer_from_state(state_for_dims)
        else:
            self._transformer = None

        # Get avatar positions
        prev_avatar_pos = self._get_avatar_position(prev_state)
        curr_avatar_pos = self._get_avatar_position(curr_state)

        # Build the main action result
        avatar_events = []
        world_events = []

        # Process events to categorize them
        event_results = self._process_events(
            events, prev_state, curr_state, prev_avatar_pos, curr_avatar_pos, id_mapper
        )

        # Avatar movement
        if prev_avatar_pos and curr_avatar_pos:
            if prev_avatar_pos != curr_avatar_pos:
                avatar_events.append(
                    f"avatar moved {self._format_pos(prev_avatar_pos)}->{self._format_pos(curr_avatar_pos)}"
                )
            else:
                # Avatar didn't move - check if blocked or just waited
                if any(e['type'] == 'blocked' for e in event_results['avatar']):
                    blocked_by = [e for e in event_results['avatar'] if e['type'] == 'blocked']
                    if blocked_by:
                        e = blocked_by[0]
                        avatar_events.append(f"avatar blocked by {e['obj_id']} ({e['color']})")
                elif action == 4:  # WAIT
                    avatar_events.append("no action")
                elif action == 5:  # ACTION
                    # Check for projectile firing
                    fired = [e for e in event_results['avatar'] if e['type'] == 'fire']
                    if fired:
                        e = fired[0]
                        avatar_events.append(f"avatar fired {e['color']} projectile {e['direction']}")
                    else:
                        avatar_events.append("nothing happened")
                else:
                    avatar_events.append("avatar blocked")
        elif prev_avatar_pos and not curr_avatar_pos:
            # Avatar died - check for death_touch event to explain why
            death_events = [e for e in event_results['avatar'] if e['type'] == 'death_touch']
            if death_events:
                e = death_events[0]
                avatar_events.append(f"avatar touched {e['obj_id']} ({e['color']}), died")
            else:
                avatar_events.append("avatar died")

        # Add other avatar-related events
        for e in event_results['avatar']:
            if e['type'] == 'collect':
                avatar_events.append(f"collecting {e['obj_id']} ({e['color']})")
            elif e['type'] == 'push':
                avatar_events.append(
                    f"pushing {e['obj_id']} ({e['color']}) {self._format_pos(e['from_pos'])}->{self._format_pos(e['to_pos'])}"
                )
            elif e['type'] == 'death_touch':
                # Already handled above when checking prev_avatar_pos/curr_avatar_pos
                pass
            elif e['type'] == 'transform':
                avatar_events.append(f"{e['obj_id']} ({e['from_color']}) became ({e['to_color']})")
            elif e['type'] == 'conditional_remove':
                avatar_events.append(f"{e['obj_id']} ({e['color']}) removed")

        # World events (NPC movements, spawns, etc.)
        for e in event_results['world']:
            if e['type'] == 'move':
                world_events.append(
                    f"{e['obj_id']} ({e['color']}) moved {self._format_pos(e['from_pos'])}->{self._format_pos(e['to_pos'])}"
                )
            elif e['type'] == 'spawn':
                world_events.append(f"{e['obj_id']} ({e['color']}) spawned at {self._format_pos(e['pos'])}")
            elif e['type'] == 'npc_transform':
                world_events.append(f"{e['obj_id']} ({e['from_color']}) became ({e['to_color']})")
            elif e['type'] == 'npc_death':
                world_events.append(f"{e['obj_id']} ({e['color']}) died")

        # Build the log string
        avatar_str = ", ".join(avatar_events) if avatar_events else "no change"

        # Add score delta if non-zero
        if reward != 0:
            sign = "+" if reward > 0 else ""
            avatar_str += f", {sign}{int(reward)}"

        # Add win/lose indicators
        if won:
            avatar_str += " [WIN]"
        elif lose:
            avatar_str += " [LOSE]"

        # Combine with world events
        if world_events:
            world_str = "; ".join(world_events)
            result = f"[{step_num}] {action_name} -> {avatar_str} || {world_str}"
        else:
            result = f"[{step_num}] {action_name} -> {avatar_str}"

        return result

    def _process_events(
        self,
        events: list,
        prev_state: list,
        curr_state: list,
        prev_avatar_pos: tuple | None,
        curr_avatar_pos: tuple | None,
        id_mapper: "ObjectIDMapper | None" = None,
    ) -> dict:
        """Process raw events into categorized avatar and world events."""
        result = {'avatar': [], 'world': []}

        # Track objects that existed before and after
        prev_objects = self._get_all_objects(prev_state)
        curr_objects = self._get_all_objects(curr_state)

        # Find avatar ID
        avatar_id = None
        for obj in prev_objects.values():
            if obj['name'] == 'avatar':
                avatar_id = obj['obj_id']
                break

        # Process triggered events
        for event in events:
            effect_name = event[0]
            sprite1 = event[1]  # (name, obj_id)
            sprite2 = event[2]  # (name, obj_id)

            name1, obj_id1 = sprite1
            name2, obj_id2 = sprite2

            # Determine if avatar is involved
            avatar_involved = (obj_id1 == avatar_id or obj_id2 == avatar_id)

            if effect_name == 'stepBack':
                # Blocking event
                if avatar_involved:
                    # Find which object blocked avatar
                    blocked_by_id = obj_id1 if obj_id1 != avatar_id else obj_id2
                    blocked_by_name = name1 if obj_id1 != avatar_id else name2
                    color = self._get_object_color_by_id(prev_state, blocked_by_id)
                    result['avatar'].append({
                        'type': 'blocked',
                        'obj_id': self._get_display_id(blocked_by_id, id_mapper, blocked_by_name),
                        'color': color or blocked_by_name.upper()
                    })

            elif effect_name == 'bounceForward':
                # Push event - sprite1 is pushed by sprite2
                if obj_id2 == avatar_id:
                    # Avatar pushed something
                    prev_pos = self._get_object_position(prev_state, obj_id1)
                    curr_pos = self._get_object_position(curr_state, obj_id1)
                    color = self._get_object_color_by_id(prev_state, obj_id1)
                    if prev_pos:
                        # If object was killed during push, calculate expected destination
                        # from avatar's movement direction
                        if curr_pos is None and prev_avatar_pos and curr_avatar_pos:
                            dx = curr_avatar_pos[0] - prev_avatar_pos[0]
                            dy = curr_avatar_pos[1] - prev_avatar_pos[1]
                            curr_pos = (prev_pos[0] + dx, prev_pos[1] + dy)
                        if curr_pos:
                            result['avatar'].append({
                                'type': 'push',
                                'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                                'color': color or name1.upper(),
                                'from_pos': prev_pos,
                                'to_pos': curr_pos
                            })

            elif effect_name == 'killSprite':
                # Something died - sprite1 is killed by collision with sprite2
                color = self._get_object_color_by_id(prev_state, obj_id1)

                if obj_id1 == avatar_id:
                    # Avatar died
                    killer_color = self._get_object_color_by_id(prev_state, obj_id2)
                    result['avatar'].append({
                        'type': 'death_touch',
                        'obj_id': self._get_display_id(obj_id2, id_mapper, name2),
                        'color': killer_color or name2.upper()
                    })
                elif obj_id2 == avatar_id:
                    # Avatar collected/killed something
                    result['avatar'].append({
                        'type': 'collect',
                        'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                        'color': color or name1.upper()
                    })
                else:
                    # World event - something died without avatar involvement
                    result['world'].append({
                        'type': 'npc_death',
                        'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                        'color': color or name1.upper()
                    })

            elif effect_name == 'killIfOtherHasMore':
                # Conditional kill (e.g., reaching goal with key)
                # Only log if the object was actually removed (condition was met)
                obj_still_exists = self._get_object_position(curr_state, obj_id1) is not None
                if not obj_still_exists:
                    color = self._get_object_color_by_id(prev_state, obj_id1)
                    result['avatar'].append({
                        'type': 'conditional_remove',
                        'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                        'color': color or name1.upper()
                    })

            elif effect_name == 'transformTo':
                # Transformation - need to detect new color
                old_color = self._get_object_color_by_id(prev_state, obj_id1)
                new_color = self._get_object_color_by_id(curr_state, obj_id1)
                if avatar_involved:
                    result['avatar'].append({
                        'type': 'transform',
                        'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                        'from_color': old_color or name1.upper(),
                        'to_color': new_color or 'UNKNOWN'
                    })
                else:
                    result['world'].append({
                        'type': 'npc_transform',
                        'obj_id': self._get_display_id(obj_id1, id_mapper, name1),
                        'from_color': old_color or name1.upper(),
                        'to_color': new_color or 'UNKNOWN'
                    })

        # Detect NPC movements and spawns by comparing states
        self._detect_world_changes(prev_objects, curr_objects, avatar_id, result, id_mapper)

        return result

    def _detect_world_changes(
        self,
        prev_objects: dict,
        curr_objects: dict,
        avatar_id: str | None,
        result: dict,
        id_mapper: "ObjectIDMapper | None" = None,
    ) -> None:
        """Detect NPC movements and spawns by comparing object states."""
        # Find objects that moved (excluding avatar)
        for obj_id, curr_obj in curr_objects.items():
            if obj_id == avatar_id or curr_obj['name'] in ('wall', 'floor', 'avatar'):
                continue

            display_id = self._get_display_id(obj_id, id_mapper, curr_obj['name'])

            if obj_id in prev_objects:
                prev_obj = prev_objects[obj_id]
                if prev_obj['pos'] != curr_obj['pos']:
                    # Object moved
                    # Check if this wasn't already logged (e.g., as a push)
                    already_logged = any(
                        e.get('obj_id') == display_id and e.get('type') in ('push', 'move')
                        for e in result['avatar'] + result['world']
                    )
                    if not already_logged:
                        result['world'].append({
                            'type': 'move',
                            'obj_id': display_id,
                            'color': curr_obj['color'],
                            'from_pos': prev_obj['pos'],
                            'to_pos': curr_obj['pos']
                        })
            else:
                # New object spawned
                result['world'].append({
                    'type': 'spawn',
                    'obj_id': display_id,
                    'color': curr_obj['color'],
                    'pos': curr_obj['pos']
                })

    def _get_avatar_position(self, state: list) -> tuple | None:
        """Extract avatar position from state grid."""
        if state is None:
            return None
        for x, column in enumerate(state):
            for y, cell in enumerate(column):
                for obj in cell:
                    if obj['name'] == 'avatar':
                        return (x, y)
        return None

    def _get_object_position(self, state: list, obj_id: str) -> tuple | None:
        """Get position of an object by ID."""
        if state is None:
            return None
        for x, column in enumerate(state):
            for y, cell in enumerate(column):
                for obj in cell:
                    if obj['obj_id'] == obj_id:
                        return (x, y)
        return None

    def _get_object_color_by_id(self, state: list, obj_id: str) -> str | None:
        """Get color name for an object by ID."""
        if state is None:
            return None
        for column in state:
            for cell in column:
                for obj in cell:
                    if obj['obj_id'] == obj_id:
                        return self._get_color_name(obj.get('color'))
        return None

    def _get_all_objects(self, state: list) -> dict:
        """Get all objects in state as dict keyed by obj_id."""
        objects = {}
        if state is None:
            return objects
        for x, column in enumerate(state):
            for y, cell in enumerate(column):
                for obj in cell:
                    color = self._get_color_name(obj.get('color'))
                    objects[obj['obj_id']] = {
                        'name': obj['name'],
                        'obj_id': obj['obj_id'],
                        'pos': (x, y),
                        'color': color or obj['name'].upper()
                    }
        return objects

    def _get_color_name(self, color: tuple | list | str | None) -> str | None:
        """Get color name from various formats (RGB tuple, list, or string)."""
        if color is None:
            return None
        # If already a string, return it directly
        if isinstance(color, str):
            return color
        # Otherwise try to convert from RGB tuple
        rgb_tuple = tuple(color) if isinstance(color, list) else color
        return RGB_TO_COLOR.get(rgb_tuple)

    def _format_pos(self, pos: tuple | None) -> str:
        """Format position tuple as string in Cartesian coordinates."""
        if pos is None:
            return "(?)"
        if self._transformer is not None:
            cx, cy = self._transformer.to_cartesian(pos[0], pos[1])
            return f"({cx},{cy})"
        return f"({pos[0]},{pos[1]})"
