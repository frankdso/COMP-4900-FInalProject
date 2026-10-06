"""Original sprites plus visible ghost intentions; no simulation mutations."""
import pygame
from Source.Presentation.GameRenderer import GameRenderer


class CommunicationRenderer(GameRenderer):
    def renderMessages(self, state, messages):
        self.render(state)
        font = pygame.font.Font(None, 18)
        names = ('Blinky', 'Pinky', 'Inky', 'Clyde')
        meanings = ('A', 'B', '-')
        text = 'Messages: ' + '  '.join(f'{name}:{meanings[int(intent)]}' for name, intent in zip(names, messages))
        self.screen.blit(font.render(text, True, (255, 255, 255)), (5, 28))
        for label, position in zip(('A', 'B'), state.exits):
            self.screen.blit(font.render(label, True, (255, 255, 255)), (round(position[0]) - 4, round(position[1]) + 1))
        pygame.display.flip()
