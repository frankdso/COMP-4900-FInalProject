import pygame
from pygame.locals import *
from constants import *
from pacman import Pacman
from nodes import NodeGroup
from ExitTile import ExitTile
from ghosts import GhostGroup
from pauser import Pause
from text import TextGroup
from sprites import LifeSprites
from sprites import MazeSprites
from mazedata import MazeData

class GameController(object):
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode(SCREENSIZE, 0, 32)
        self.background = None
        self.clock = pygame.time.Clock()
        self.pause = Pause(True)
        self.level = 0
        self.lives = 5
        self.textgroup = TextGroup()
        self.lifesprites = LifeSprites(self.lives)
        self.mazedata = MazeData()

    def setBackground(self):
        self.background = pygame.surface.Surface(SCREENSIZE).convert()
        self.background.fill(BLACK)
        self.background = self.mazesprites.constructBackground(self.background, self.level % 5)
        # Entity positions are tile centers; clear the wall around the exit center.
        column, row = self.mazedata.obj.exitPosition
        gapRect = pygame.Rect((column - 1) * TILEWIDTH, row * TILEHEIGHT,
                              2 * TILEWIDTH, TILEHEIGHT)
        self.background.fill(BLACK, gapRect)

    def startGame(self):      
        self.mazedata.loadMaze(self.level)
        self.mazesprites = MazeSprites(self.mazedata.obj.name+".txt", self.mazedata.obj.name+"_rotation.txt")
        self.setBackground()
        self.nodes = NodeGroup(self.mazedata.obj.name+".txt")
        self.mazedata.obj.setPortalPairs(self.nodes)
        self.mazedata.obj.connectHomeNodes(self.nodes)
        self.pacman = Pacman(self.nodes.getNodeFromTiles(*self.mazedata.obj.pacmanStart))
        self.exitTile = ExitTile(*self.mazedata.obj.exitPosition)
        self.roundElapsed = 0.0
        self.releaseElapsed = 0.0
        self.textgroup.updateTime(self.roundElapsed)
        self.ghosts = GhostGroup(self.nodes.getStartTempNode(), self.pacman)

        self.ghosts.pinky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 3)))
        self.ghosts.inky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(0, 3)))
        self.ghosts.clyde.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(4, 3)))
        self.ghosts.setSpawnNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 3)))
        self.ghosts.blinky.setStartNode(self.nodes.getNodeFromTiles(*self.mazedata.obj.addOffset(2, 0)))

        self.nodes.denyHomeAccess(self.pacman)
        self.nodes.denyHomeAccessList(self.ghosts)
        self.ghosts.inky.startNode.denyAccess(RIGHT, self.ghosts.inky)
        self.ghosts.clyde.startNode.denyAccess(LEFT, self.ghosts.clyde)
        self.mazedata.obj.denyGhostsAccess(self.ghosts, self.nodes)

    def update(self, dt: float | None = None) -> None:
        """Advance a fixed simulation step, or an explicit step for scenarios."""
        if dt is None:
            self.clock.tick(SIMULATION_FPS)
            dt = 1.0 / SIMULATION_FPS
        self.textgroup.update(dt)
        if not self.pause.paused:
            self.roundElapsed += dt
            self.updateGhostRelease(dt)
            self.ghosts.update(dt)
            self.pacman.update(dt)
            # Contact takes precedence over reaching the exit in the same step.
            self.checkGhostEvents()
            if self.pacman.alive:
                self.checkExitEvents()
        elif not self.pacman.alive:
            self.pacman.sprites.update(dt)
        self.textgroup.updateTime(self.roundElapsed)
        afterPauseMethod = self.pause.update(dt)
        if afterPauseMethod is not None:
            afterPauseMethod()
        self.checkEvents()
        self.render()

    def updateGhostRelease(self, dt: float) -> None:
        """Release house ghosts after active simulation delays, not pellet counts."""
        self.releaseElapsed += dt
        if self.releaseElapsed >= INKY_RELEASE_SECONDS:
            self.ghosts.inky.startNode.allowAccess(RIGHT, self.ghosts.inky)
        if self.releaseElapsed >= CLYDE_RELEASE_SECONDS:
            self.ghosts.clyde.startNode.allowAccess(LEFT, self.ghosts.clyde)

    def checkExitEvents(self) -> None:
        """Start the next round immediately when a living Pac-Man enters the exit."""
        if self.pacman.alive and self.exitTile.containsPosition(self.pacman.position):
            self.nextLevel()

    def checkEvents(self):
        for event in pygame.event.get():
            if event.type == QUIT:
                exit()
            elif event.type == KEYDOWN:
                if event.key == K_SPACE:
                    if self.pacman.alive:
                        self.pause.setPause(playerPaused=True)
                        if not self.pause.paused:
                            self.textgroup.hideText()
                            self.showEntities()
                        else:
                            self.textgroup.showText(PAUSETXT)
                            #self.hideEntities()

    def checkGhostEvents(self) -> None:
        """Preserve lethal contact and life-loss resets without power-ups."""
        for ghost in self.ghosts:
            if self.pacman.alive and self.pacman.collideGhost(ghost):
                self.lives -= 1
                self.lifesprites.removeImage()
                self.pacman.die()
                self.ghosts.hide()
                if self.lives <= 0:
                    self.textgroup.showText(GAMEOVERTXT)
                    self.pause.setPause(pauseTime=3, func=self.restartGame)
                else:
                    self.pause.setPause(pauseTime=3, func=self.resetLevel)
                break

    def showEntities(self):
        self.pacman.visible = True
        self.ghosts.show()

    def hideEntities(self):
        self.pacman.visible = False
        self.ghosts.hide()

    def nextLevel(self):
        self.showEntities()
        self.level += 1
        self.startGame()
        self.pause.paused = False
        self.textgroup.hideText()
        self.textgroup.updateLevel(self.level)

    def restartGame(self):
        self.lives = 5
        self.level = 0
        self.pause.paused = True
        self.startGame()
        self.textgroup.updateLevel(self.level)
        self.textgroup.showText(READYTXT)
        self.lifesprites.resetLives(self.lives)

    def resetLevel(self):
        self.pause.paused = True
        self.pacman.reset()
        self.ghosts.reset()
        self.releaseElapsed = 0.0
        self.ghosts.inky.startNode.denyAccess(RIGHT, self.ghosts.inky)
        self.ghosts.clyde.startNode.denyAccess(LEFT, self.ghosts.clyde)
        self.textgroup.showText(READYTXT)

    def render(self):
        self.screen.blit(self.background, (0, 0))
        #self.nodes.render(self.screen)
        self.pacman.render(self.screen)
        self.ghosts.render(self.screen)
        self.textgroup.render(self.screen)

        for i in range(len(self.lifesprites.images)):
            x = self.lifesprites.images[i].get_width() * i
            y = SCREENHEIGHT - self.lifesprites.images[i].get_height()
            self.screen.blit(self.lifesprites.images[i], (x, y))

        pygame.display.update()


if __name__ == "__main__":
    game = GameController()
    game.startGame()
    while True:
        game.update()



