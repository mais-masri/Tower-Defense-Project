# The pictures of the buildings, 14 x 14 pixels (one board cell). The letters are the
# colors of PALETTE in pixel_art.py, "." is see-through.

TOWER = [
    ".......kk.....",
    ".......kBBk...",
    ".......kBBBk..",
    ".......k......",
    "..kk.kkkkk.kk.",
    "..kSkkSSSkkSk.",
    "..kSSSSSSSSSk.",
    "...ksssssssk..",
    "...kSSSnSSSk..",
    "...kSSSnSSSk..",
    "...ksssssssk..",
    "...kSSSSSSSk..",
    "..kdddddddddk.",
    "...kkkkkkkkk..",
]

ARCHER = [  # drawn in the tower's window while it shoots
    "YY",
    "FY",
]

WALL = [
    "..............",
    "..............",
    "..k...k...k...",
    ".kWk.kWk.kWk..",
    ".kWwkkWwkkWwk.",
    ".kWwkkWwkkWwk.",
    "bbbbbbbbbbbbbb",
    ".kWwkkWwkkWwk.",
    ".kWwkkWwkkWwk.",
    ".kWwkkWwkkWwk.",
    "bbbbbbbbbbbbbb",
    ".kWwkkWwkkWwk.",
    ".kkkkkkkkkkkk.",
    "..............",
]

ROCK = [
    "..............",
    "..............",
    ".....kkkk.....",
    "...kkSSSSkk...",
    "..kSSSSssssk..",
    ".kSSSsssssssk.",
    ".kSsssssssddk.",
    ".ksssssddddsk.",
    ".kssddddddddk.",
    "..kdddddddkk..",
    "...kkkkkkk....",
    "..............",
    "..............",
    "..............",
]

CASTLE = [
    "...k......k...",
    "...kBB....kBB.",
    "...kB.....kB..",
    ".kkkkk..kkkkk.",
    ".kSSSk..kSSSk.",
    ".kSnSkkkkSnSk.",
    ".kSSSSSSSSSSk.",
    ".kSSSssssSSSk.",
    ".kSSkkkkkkSSk.",
    ".kSkwwwwwwkSk.",
    ".kSkwwYwwwkSk.",
    ".kskwwwwwwksk.",
    ".kddddddddddk.",
    "..kkkkkkkkkk..",
]

CAMP = [  # where the enemies come from: a dark tent with a red banner
    "..............",
    "......k.......",
    "......kRR.....",
    "......kRRR....",
    "......k.......",
    "......k.......",
    ".....kbk......",
    "....kbwbk.....",
    "...kbwwwbk....",
    "..kbwwnwwbk...",
    ".kbwwnnnwwbk..",
    "kbbwwnnnwwbbk.",
    "kkkkkkkkkkkkk.",
    "..............",
]

HEART = [
    ".kk.kk.",
    "kRRkRRk",
    "kRRRRRk",
    ".kRRRk.",
    "..kRk..",
    "...k...",
]

COIN = [
    ".kkkk.",
    "kYYYYk",
    "kYwYYk",
    "kYwYYk",
    "kYYYYk",
    ".kkkk.",
]
