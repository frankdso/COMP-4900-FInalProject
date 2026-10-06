"""The goal tile for the maze-navigation research task."""

from dataclasses import dataclass

if __package__:
    from .constants import TILEHEIGHT, TILEWIDTH
    from .vector import Vector2
else:
    from constants import TILEHEIGHT, TILEWIDTH
    from vector import Vector2


@dataclass(frozen=True)
class ExitTile:
    """Identify an exit by its maze column and row, using center-based tiles."""

    column: int
    row: int

    def containsPosition(self, position: Vector2) -> bool:
        """Return whether the entity center is inside this tile's boundaries."""
        return (
            (self.column - 0.5) * TILEWIDTH <= position.x < (self.column + 0.5) * TILEWIDTH
            and (self.row - 0.5) * TILEHEIGHT <= position.y < (self.row + 0.5) * TILEHEIGHT
        )
