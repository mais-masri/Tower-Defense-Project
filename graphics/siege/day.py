# The realistic siege theme on a clear spring day at noon. Everything is in theme.py.
from graphics.siege.theme import CELL, PANEL, TOP, Siege  # noqa: F401  (the window reads these)

_look = Siege("day")
draw_frame = _look.draw_frame
