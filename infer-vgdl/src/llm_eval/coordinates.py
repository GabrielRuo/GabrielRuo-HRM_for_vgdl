"""
Coordinate transformation utilities for LLM display layer.

Transforms screen coordinates (Y=0 at top, UP decreases Y) to
Cartesian coordinates (Y=0 at bottom, UP increases Y) for LLM prompts.

The game engine uses screen coordinates internally. This module transforms
coordinates only at the display layer when presenting information to the LLM.
"""


class CoordinateTransformer:
    """Transforms screen coordinates to Cartesian coordinates.

    Screen:    Y=0 at top, increases downward
    Cartesian: Y=0 at bottom, increases upward

    Formula: cartesian_y = (grid_height - 1) - screen_y
    """

    def __init__(self, grid_height: int):
        """Initialize transformer with grid height.

        Args:
            grid_height: Height of the grid (number of rows)
        """
        if grid_height < 1:
            raise ValueError(f"Grid height must be >= 1, got {grid_height}")
        self.grid_height = grid_height

    def to_cartesian(self, x: int, y: int) -> tuple[int, int]:
        """Transform screen coordinates to Cartesian coordinates.

        Args:
            x: X coordinate (unchanged)
            y: Y coordinate in screen space (0 = top)

        Returns:
            Tuple of (x, cartesian_y) where cartesian_y has 0 at bottom
        """
        cartesian_y = (self.grid_height - 1) - y
        return (x, cartesian_y)

    def format_pos(self, x: int, y: int) -> str:
        """Format position as string in Cartesian coordinates.

        Args:
            x: X coordinate
            y: Y coordinate in screen space

        Returns:
            Formatted string like "(3,5)" in Cartesian coordinates
        """
        cx, cy = self.to_cartesian(x, y)
        return f"({cx},{cy})"


def create_transformer_from_state(state: list) -> CoordinateTransformer:
    """Create transformer from game state grid.

    Args:
        state: 2D grid from info['state'], indexed as state[x][y]

    Returns:
        CoordinateTransformer initialized with grid height
    """
    if not state:
        raise ValueError("Empty state grid")
    if not state[0]:
        raise ValueError("Empty state column")

    # state is indexed as state[x][y], so height = len(state[0])
    grid_height = len(state[0])
    return CoordinateTransformer(grid_height)
