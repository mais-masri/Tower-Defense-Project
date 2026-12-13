# The game window: the board on the left, a text panel on the right. How things look
# comes from one of the themes in this folder.
# Keys: up arrow = faster, down arrow = slower, P = pause, T = show what the agent thinks.
# Every game tick is drawn as a few frames, so the enemies move smoothly between cells.

import importlib
import os

import pygame

# medieval: pixel art (graphics/medieval/)
# classic:  the first pixel art of the project (graphics/classic/)
# simple:   plain squares and circles (graphics/simple.py)
# fantasy:  smooth painted medieval (graphics/fantasy.py)
# museum:   a night heist in an art gallery (graphics/museum.py)
# siege:    realistic, wizards and archers defend a castle (graphics/siege/), a clear spring noon; the default
# siege_sunset: the same at sunset
THEMES = {"medieval": "graphics.medieval.theme", "classic": "graphics.classic.theme", "simple": "graphics.simple",
          "fantasy": "graphics.fantasy", "museum": "graphics.museum", "siege": "graphics.siege.day",
          "siege_sunset": "graphics.siege.sunset"}

SUBSTEPS = 3


class GameView:
    def __init__(self, env, fps=20, title="Tower defense RL", theme=None):
        pygame.init()
        if theme is None:
            theme = os.environ.get("TD_THEME", "siege")
        self.look = importlib.import_module(THEMES[theme])
        self.top = getattr(self.look, "TOP", 0)  # space above the board, if the theme has some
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
        if hasattr(self.look, "draw_frame"):  # the detailed themes draw everything at once
            thoughts = self.thoughts if (self.show_thoughts and enemies is None) else None
            self.look.draw_frame(self.screen, self.env, enemies, shots, hover, progress, thoughts,
                                 self.message, self.fps, self.paused)
            pygame.display.flip()
            return
        self.look.draw_board(self.screen, self.env, self.font)
        self.look.draw_hover(self.screen, self.env, hover)
        if enemies is not None:
            self.look.draw_wave(self.screen, self.env, enemies, shots, progress)
        elif self.thoughts is not None and self.show_thoughts:
            self.look.draw_thoughts(self.screen, self.env, self.thoughts, self.font)
        self.look.draw_panel(self.screen, self.env, self.font, self.message, self.fps, self.paused)
        pygame.display.flip()

    def new_tick(self, enemies, shots):
        # themes with effects that follow the game tick by tick (classic) get told about each tick
        if hasattr(self.look, "new_tick"):
            self.look.new_tick(self.env, enemies, shots)

    def on_tick(self, enemies, shots):
        # called by the wave every tick
        self.new_tick(enemies, shots)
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
