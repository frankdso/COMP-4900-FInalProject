"""Optional view: renders snapshots and never executes game mechanics."""
from pathlib import Path
import numpy as np
import pygame

from Game.constants import TILEWIDTH, TILEHEIGHT, SCREENSIZE, BLACK, WHITE
from Game.sprites import MazeSprites, Spritesheet
from Source.Environment.Action import Action
from Source.Environment.GameState import GameState


class GameRenderer:
    def __init__(self, mazeIndex: int, mazeData: tuple[tuple[str, ...], ...]) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode(SCREENSIZE)
        pygame.display.set_caption("Pac-Man: two-exit environment spike")
        self._font = pygame.font.Font(None, 22)
        self._sprites = Spritesheet()
        self._pacmanSprites = Spritesheet("spritesheet.png")
        assets = Path(__file__).resolve().parents[2] / "Game"
        name = "maze1" if mazeIndex == 0 else "maze2"
        sprites = MazeSprites(assets / (name + ".txt"), assets / (name + "_rotation.txt"), np.array(mazeData))
        self._background = pygame.Surface(SCREENSIZE).convert()
        self._background.fill(BLACK)
        sprites.constructBackground(self._background, mazeIndex)
        for row, values in enumerate(mazeData):
            for column, value in enumerate(values):
                if value == "E":
                    self._background.fill(BLACK, pygame.Rect((column - 1) * TILEWIDTH, row * TILEHEIGHT,
                                                           2 * TILEWIDTH, TILEHEIGHT))

    def render(self, state: GameState) -> None:
        """Draw the supplied immutable state, including the two exit gaps."""
        self.screen.blit(self._background, (0, 0))
        for index, actor in enumerate(state.agents):
            if index and not state.ghostsEnabled:
                continue
            position = tuple(round(value - TILEWIDTH / 2) for value in actor.position)
            if index == 0:
                frames = {
                    Action.LEFT: ((8, 0), (0, 0), (0, 2), (0, 0)),
                    Action.RIGHT: ((10, 0), (2, 0), (2, 2), (2, 0)),
                    Action.UP: ((10, 2), (6, 0), (6, 2), (6, 0)),
                    Action.DOWN: ((8, 2), (4, 0), (4, 2), (4, 0)),
                }
                animation = frames.get(actor.direction, ((8, 0),))
                x, y = animation[int(state.elapsedSeconds * 10) % len(animation)]
            else:
                x = (index - 1) * 2
                y = {Action.LEFT: 8, Action.RIGHT: 10, Action.DOWN: 6, Action.UP: 4}.get(actor.direction, 4)
            sprites = self._pacmanSprites if index == 0 else self._sprites
            sprite = sprites.getImage(x, y, 2 * TILEWIDTH, 2 * TILEHEIGHT)
            self.screen.blit(sprite, position)
        label = f"Time {state.elapsedSeconds:.1f}s   Lives {state.lives}"
        if state.outcome:
            label += "   " + state.outcome
        self.screen.blit(self._font.render(label, True, WHITE), (5, 8))
        lifeSprite = self._pacmanSprites.getImage(0, 0, 2 * TILEWIDTH, 2 * TILEHEIGHT)
        for index in range(state.lives):
            self.screen.blit(lifeSprite, (index * 2 * TILEWIDTH, SCREENSIZE[1] - 2 * TILEHEIGHT))
        pygame.display.flip()

    def saveFrame(self, path: Path) -> None:
        """Save the most recently rendered frame for inspection."""
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(path))

    def close(self) -> None:
        pygame.quit()
