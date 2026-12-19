# The game window: the board on the left, a text panel on the right. How things look
# comes from the siege theme (graphics/siege/).
# Keys: up arrow = faster, down arrow = slower, P = pause, T = show what the agent thinks.
# Every game tick is drawn as a few frames, so the enemies move smoothly between cells.

import pygame

# realistic: wizards and archers defend a castle on a clear spring noon
from graphics.siege import day as look

SUBSTEPS = 3


class GameView:
    def __init__(self, env, fps=20, title="Tower defense RL"):
        pygame.init()
        self.look = look
        self.top = look.TOP  # space above the board for the tall towers
        self.env = env
        self.fps = fps
        self.screen = pygame.display.set_mode((env.width * self.look.CELL + self.look.PANEL,
                                               env.height * self.look.CELL + self.top))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont(None, 24)
        self.clock = pygame.time.Clock()
        self.closed = False
        self.paused = False
        self.message = ""
        self.thoughts = None      # action scores of the agent, set by play.py
        self.show_thoughts = True

    def events(self):
        # handles quitting and the speed keys, returns the other events for the caller
        others = []
        if self.closed:
            return others
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return []
            if event.type == pygame.KEYDOWN and event.key == pygame.K_UP:
                self.fps = min(120, self.fps * 2)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_DOWN:
                self.fps = max(1, self.fps // 2)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.paused = not self.paused
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_t:
                self.show_thoughts = not self.show_thoughts
            else:
                others.append(event)
        return others

    def cell_at(self, pixel):
        r = (pixel[1] - self.top) // self.look.CELL
        c = pixel[0] // self.look.CELL
        if 0 <= r < self.env.height and c < self.env.width:
            return (r, c)
        return None

    def draw(self, enemies=None, shots=None, hover=None, progress=0.0):
        if self.closed:
            return
        thoughts = self.thoughts if (self.show_thoughts and enemies is None) else None
        self.look.draw_frame(self.screen, self.env, enemies, shots, hover, progress, thoughts,
                             self.message, self.fps, self.paused)
        pygame.display.flip()

    def on_tick(self, enemies, shots):
        # called by the wave every tick
        for i in range(SUBSTEPS):
            self.draw(enemies, shots, progress=i / SUBSTEPS)
            self.events()
            while self.paused and not self.closed:
                self.draw(enemies, shots, progress=i / SUBSTEPS)
                self.events()
                self.clock.tick(20)
            self.clock.tick(self.fps * SUBSTEPS)

    def linger(self, milliseconds):
        # like wait, but keeps drawing, so themes with animations (fireworks) keep moving
        end = pygame.time.get_ticks() + milliseconds
        while not self.closed and pygame.time.get_ticks() < end:
            self.draw()
            self.events()
            self.clock.tick(30)

    def wait(self, milliseconds):
        if not self.closed:
            pygame.time.wait(milliseconds)

    def close(self):
        if not self.closed:
            self.closed = True
            pygame.quit()
