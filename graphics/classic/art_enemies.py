# The pictures of the enemies, looking right. Each one has a body and two pictures of
# the legs, which take turns while it walks.
#   runner  = a goblin (small and fast)
#   soldier = a footman with a helmet and a spear
#   tank    = an ogre with a club (slow, strong)

GOBLIN_BODY = [
    "k......k",
    "kGkkkkGk",
    ".kGGGGk.",
    ".kGKGKk.",
    ".kGGGGk.",
    "..kbbk..",
    ".GkbbkG.",
]
GOBLIN_LEGS = [
    [".kb..bk.",
     ".k....k."],
    ["..kbbk..",
     "..k..k.."],
]

FOOTMAN_BODY = [
    "...kkkk..M",
    "..kMMMMk.M",
    "..kMmmMk.m",
    "..kFKFKk.m",
    "..kFFFFk.m",
    ".kRRLRRkFm",
    ".kRLLLRk.m",
    ".kRRLRRk.m",
]
FOOTMAN_LEGS = [
    ["..kb.bk...",
     "..kk.kk..."],
    ["...kbk....",
     "...kkk...."],
]

OGRE_BODY = [
    "....kkkk....",
    "...kOOOOk...",
    "...kOKOKk...",
    "...kOOOOk..w",
    "..kkOLLOkkww",
    ".kOOooooOOkw",
    ".kOkbbbbkOw.",
    ".kOkbbbbkOk.",
    "..kkbbbbkk..",
    "...kooook...",
]
OGRE_LEGS = [
    ["..kok..kok..",
     "..kkk..kkk.."],
    ["...kok.kok..",
     "...kkk.kkk.."],
]

SPRITES = {
    "runner": (GOBLIN_BODY, GOBLIN_LEGS),
    "soldier": (FOOTMAN_BODY, FOOTMAN_LEGS),
    "tank": (OGRE_BODY, OGRE_LEGS),
}
