# The realistic siege theme at sunset: low orange sun, long shadows, glowing staffs. Everything is in theme.py.
from graphics.siege.theme import CELL, PANEL, TOP, Siege  # noqa: F401  (the window reads these)

_look = Siege("sunset")
draw_frame = _look.draw_frame
