# The people and creatures of the "siege" theme: the grey (and white) wizards, the
# hooded archers, goblins, raiders and trolls. Each is drawn K times finer than needed
# (HiLayer) and then shrunk, so faces, beards and bows come out sharp.

import math

import numpy as np

from graphics.siege.shapes import K, HiLayer, bigger, cone, ellipsoid, emissive, rgb, rim_light, tex, tube

F = 1.45                  # defenders are drawn this much bigger than the old archers, to be seen
_wiz = {}
_arch = {}


def wizard_sprite(face_left, white):
    # drawn small in its own layer, then made bigger
    key = (face_left, white)
    if key in _wiz:
        return _wiz[key]
    L = HiLayer(64, 92)
    cx, y0 = 32.0, 84.0
    s = -1 if face_left else 1
    robe = rgb(232, 230, 224) if white else rgb(112, 114, 124)

    def folds(X, Y, u, v, alb):
        return alb * (0.80 + 0.28 * np.abs(np.sin(u * 5.5)) + 0.1 * tex(X, Y, 0.4))[..., None]
    bell = lambda a, t, X, Y: (np.broadcast_to(robe, X.shape + (3,)) * (0.74 + 0.32 * np.abs(np.sin(a * 7)))[..., None]
                               * (1 + 0.08 * tex(X, Y, 0.4))[..., None], np.ones_like(X))
    cone(L, cx, y0 - 1, 14, 42, bell, e=0.35)                                  # bell-shaped robe
    ellipsoid(L, cx, y0 - 31, 9, 6.5, robe, rough=0.05, texfn=folds)            # shoulders
    tube(L, cx - 6, y0 - 19, cx + 6, y0 - 19, 1.1, 1.1, rgb(80, 60, 44))        # rope belt
    tube(L, cx - s * 7, y0 - 30, cx - s * 9, y0 - 14, 2.6, 4.4, robe * 0.88)    # the other arm, hanging
    tube(L, cx + s * 5, y0 - 31, cx + s * 9.5, y0 - 29, 2.6, 4.6, robe * 0.96)  # wide sleeve to the staff
    ellipsoid(L, cx + s * 2, y0 - 38, 5.5, 5.5, rgb(222, 176, 146), rough=0.04)
    ellipsoid(L, cx + s * 2.5, y0 - 27, 5, 11, rgb(240, 240, 236), rough=0.15,
              texfn=lambda X, Y, u, v, alb: alb * (0.84 + 0.2 * (np.sin(X * 2.2) > 0))[..., None],
              keep=lambda X, Y, u, v: v > -0.75)
    ellipsoid(L, cx + s * 3.6, y0 - 40, 1.4, 0.85, rgb(240, 236, 230), rough=0, ao_bottom=0)     # eye
    ellipsoid(L, cx + s * 4.1, y0 - 40, 0.65, 0.7, rgb(40, 50, 70), rough=0, ao_bottom=0)
    ellipsoid(L, cx + s * 6.0, y0 - 37.8, 1.5, 1.4, rgb(214, 164, 136), rough=0.03)                 # nose
    ellipsoid(L, cx + s * 4.2, y0 - 35.4, 3.6, 1.3, rgb(236, 236, 232), rough=0.1)                  # moustache
    ellipsoid(L, cx + s * 1.0, y0 - 37, 1.0, 1.8, rgb(200, 150, 124), rough=0)                     # ear
    ellipsoid(L, cx + s * 3, y0 - 42, 3, 1, rgb(220, 220, 216), rough=0)          # bushy eyebrows
    ellipsoid(L, cx, y0 - 45, 15, 4, robe * 0.92, rough=0.05)
    cone(L, cx - s * 1, y0 - 46, 7.5, 22, lambda a, t, X, Y: (
        np.broadcast_to(robe * 0.92, X.shape + (3,)) * (0.88 + 0.15 * tex(X, Y, 0.5))[..., None],
        np.ones_like(X)), e=0.4)
    cone(L, cx - s * 4, y0 - 66, 3.5, 9, lambda a, t, X, Y: (
        np.broadcast_to(robe * 0.92, X.shape + (3,)).copy(), np.ones_like(X)), e=0.4)
    sx = cx + s * 13
    tube(L, sx, y0 + 2, sx + s * 2, y0 - 56, 1.8, 1.6, rgb(104, 72, 44), rough=0.2)
    ellipsoid(L, sx - s * 3, y0 - 30, 3.5, 3.5, rgb(222, 176, 146))
    for k in range(3):
        a = k * 2.1
        tube(L, sx + s * 2, y0 - 56, sx + s * 2 + math.cos(a) * 5, y0 - 62 + math.sin(a) * 2, 1.4, 1.0,
             rgb(104, 72, 44))
    emissive(L, sx + s * 2, y0 - 62, 4, 4, (220, 240, 255))
    _wiz[key] = (bigger(L, F / K), (sx + s * 2, y0 - 62))
    return _wiz[key]


def archer_sprite(face_left, scale=None):
    key = (face_left, scale)
    if key in _arch:
        return _arch[key]
    L = HiLayer(64, 92)
    cx, y0 = 32.0, 84.0
    s = -1 if face_left else 1
    tube(L, cx - s * 9, y0 - 10, cx - s * 4, y0 - 40, 3.2, 3.0, rgb(110, 70, 40))       # quiver on the back
    for k in range(4):
        tube(L, cx - s * (4 + k * 1.4), y0 - 40, cx - s * (2 + k * 1.6), y0 - 48, 0.8, 0.8, rgb(230, 226, 214))
        feather = rgb(200, 50, 40) if k % 2 else rgb(240, 240, 236)
        ellipsoid(L, cx - s * (2 + k * 1.6), y0 - 49, 1.4, 2.2, feather, rough=0)

    def leather(X, Y, u, v, alb):
        return alb * (0.84 + 0.22 * tex(X, Y, 0.35))[..., None]
    cloak = lambda a, t, X, Y: (np.broadcast_to(rgb(70, 92, 56), X.shape + (3,)) *
                                (0.76 + 0.3 * np.abs(np.sin(a * 6)))[..., None]
                                * (1 + 0.1 * tex(X, Y, 0.35))[..., None],
                                np.ones_like(X))
    cone(L, cx, y0 - 1, 12, 38, cloak, e=0.35)                                  # green cloak
    ellipsoid(L, cx, y0 - 29, 8.5, 6, rgb(70, 92, 56), rough=0.08, texfn=leather)
    ellipsoid(L, cx + s * 1, y0 - 20, 7, 12, rgb(120, 86, 56), rough=0.1, texfn=leather)   # leather jerkin
    tube(L, cx - 8, y0 - 18, cx + 8, y0 - 18, 1.3, 1.3, rgb(60, 40, 28))
    ellipsoid(L, cx, y0 - 37, 7.5, 7.5, rgb(64, 86, 52), rough=0.08, texfn=leather)      # hood
    ellipsoid(L, cx + s * 2.5, y0 - 36, 4.2, 4.8, rgb(206, 160, 128), rough=0.05,
              keep=lambda X, Y, u, v: u * s > -0.3)
    ellipsoid(L, cx + s * 4.3, y0 - 37.5, 1.2, 0.8, rgb(240, 236, 230), rough=0, ao_bottom=0)
    ellipsoid(L, cx + s * 4.8, y0 - 37.5, 0.6, 0.65, rgb(50, 40, 30), rough=0, ao_bottom=0)
    ellipsoid(L, cx + s * 6.3, y0 - 35.8, 1.3, 1.2, rgb(196, 150, 118), rough=0.03)
    ellipsoid(L, cx + s * 4.6, y0 - 39, 1.8, 0.5, rgb(90, 60, 40), rough=0)
    ellipsoid(L, cx + s * 2.5, y0 - 33, 3.2, 1.6, rgb(120, 80, 50), rough=0.3)          # short beard
    bx = cx + s * 17                                              # the longbow, drawn
    pts = [(bx + s * 5 * (1 - (2 * t - 1) ** 2), y0 - 62 + 56 * t) for t in np.linspace(0, 1, 24)]   # the bend
    for p, q in zip(pts, pts[1:]):
        tube(L, p[0], p[1], q[0], q[1], 1.4, 1.4, rgb(130, 86, 46))
    tube(L, pts[0][0], pts[0][1], cx + s * 2, y0 - 34, 0.4, 0.4, rgb(230, 226, 214))     # string pulled back
    tube(L, pts[-1][0], pts[-1][1], cx + s * 2, y0 - 34, 0.4, 0.4, rgb(230, 226, 214))
    tube(L, cx + s * 2, y0 - 34, bx + s * 10, y0 - 34, 0.7, 0.7, rgb(170, 130, 80))      # the arrow
    ellipsoid(L, bx + s * 11, y0 - 34, 2.2, 1.2, rgb(200, 206, 214), spec=1.2, rough=0)
    ellipsoid(L, bx + s * 4.5, y0 - 34, 3, 3, rgb(206, 160, 128))                         # bow hand
    tube(L, cx + s * 4, y0 - 28, bx + s * 4, y0 - 34, 2.6, 2.2, rgb(70, 92, 56))          # arm
    _arch[key] = bigger(L, (scale or F) / K)
    return _arch[key]


def goblin2():
    L = HiLayer(64, 76)
    cx, gy = 30.0, 72.0
    skin = rgb(112, 136, 78)
    leather = rgb(96, 70, 48)
    wrinkle = lambda X, Y, u, v, alb: alb * (0.82 + 0.3 * tex(X, Y, 0.3))[..., None]
    for lx, back in ((cx - 5, True), (cx + 5, False)):
        tube(L, lx, gy - 22, lx + (2 if back else -1), gy - 3, 3.2, 2.6, skin * (0.8 if back else 1.0))
        ellipsoid(L, lx + 3, gy - 2, 4.5, 2.2, skin * 0.9, rough=0.2)
    tube(L, cx + 12, gy - 6, cx + 18, gy - 62, 1.3, 1.1, rgb(120, 90, 60))        # spear shaft
    tube(L, cx + 18, gy - 62, cx + 19, gy - 72, 2.4, 0.4, rgb(226, 214, 186))       # bone tip
    for k in range(3):
        ellipsoid(L, cx + 16 - k, gy - 58 + k * 3, 1.4, 3, rgb(150, 40, 40) if k == 1 else rgb(40, 40, 40), rough=0)
    ellipsoid(L, cx - 1, gy - 30, 11, 12, skin, rough=0.1, texfn=wrinkle)          # hunched body
    ellipsoid(L, cx - 1, gy - 26, 11.5, 8, leather, rough=0.2, texfn=wrinkle,
              keep=lambda X, Y, u, v: v > -0.6)                                     # leather tunic
    tube(L, cx - 10, gy - 38, cx + 8, gy - 22, 1.2, 1.2, rgb(60, 44, 30))           # strap
    ellipsoid(L, cx - 1, gy - 20, 10, 4.5, rgb(80, 60, 40), rough=0.3)              # loincloth
    ellipsoid(L, cx - 11, gy - 30, 3.5, 7, skin * 0.85, rough=0.1)
    ellipsoid(L, cx + 10, gy - 33, 3.5, 6, skin, rough=0.1)
    ellipsoid(L, cx + 12, gy - 28, 3, 3, skin)
    hx, hy = cx + 5, gy - 46                                                          # head, pushed forward
    for s, sh in ((-1, 0.85), (1, 1.0)):
        for i in range(6):
            ellipsoid(L, hx + s * (7 + i * 2.2), hy - 1 - i * 1.1, 3.4 - i * 0.45, 2.4 - i * 0.3, skin * sh, rough=0.1)
    ellipsoid(L, hx, hy, 8.5, 8, skin, rough=0.1, texfn=wrinkle)
    ellipsoid(L, hx + 5, hy + 1, 3.6, 2.6, skin * 1.05, rough=0.1)                  # long nose
    for ex in (hx + 1, hx + 6):
        ellipsoid(L, ex, hy - 2, 1.7, 1.4, rgb(255, 220, 60), rough=0, ao_bottom=0)
        ellipsoid(L, ex + 0.4, hy - 2, 0.6, 1.0, rgb(10, 10, 10), rough=0)
    ellipsoid(L, hx + 3, hy + 5, 4, 1.2, rgb(40, 20, 20), rough=0)
    ellipsoid(L, hx + 4, hy + 4.4, 0.8, 1.0, rgb(236, 230, 200), rough=0)
    return rim_light(L)


def raider2():
    L = HiLayer(74, 96)
    cx, gy = 36.0, 92.0
    ellipsoid(L, cx - 4, gy - 40, 15, 30, rgb(120, 30, 34), rough=0.1, ao_bottom=0.4,      # cloak behind
              texfn=lambda X, Y, u, v, alb: alb * (0.8 + 0.25 * np.abs(np.sin(u * 4)))[..., None],
              keep=lambda X, Y, u, v: v > -0.7)
    for lx in (cx - 6, cx + 6):
        tube(L, lx, gy - 30, lx, gy - 6, 4.2, 3.8, rgb(84, 70, 56))
        ellipsoid(L, lx + 2, gy - 3, 5.5, 3.5, rgb(60, 44, 32), spec=0.4, rough=0.1)
    mail = rgb(150, 156, 166)

    def chain(X, Y, u, v, alb):
        ring = ((X.astype(int) + (Y.astype(int) // 2) % 2) % 2 == 0)
        return alb * np.where(ring, 0.74, 1.08)[..., None]
    ellipsoid(L, cx, gy - 44, 13, 17, mail, rough=0.05, spec=0.9, texfn=chain)
    tube(L, cx - 13, gy - 34, cx + 13, gy - 34, 2, 2, rgb(70, 50, 36))                 # belt
    ellipsoid(L, cx, gy - 34, 2.4, 2, rgb(220, 180, 80), spec=1.4, rough=0)
    ellipsoid(L, cx + 9, gy - 31, 3, 3.5, rgb(110, 80, 54), rough=0.2)                  # pouch
    ellipsoid(L, cx, gy - 26, 12, 7, mail, rough=0.05, spec=0.9, texfn=chain, keep=lambda X, Y, u, v: v > -0.2)
    ellipsoid(L, cx, gy - 64, 7, 7.5, rgb(218, 170, 134), rough=0.05)
    ellipsoid(L, cx + 1, gy - 58, 6.5, 5, rgb(140, 90, 52), rough=0.35)                 # beard
    ellipsoid(L, cx + 3, gy - 65, 1.1, 1.0, rgb(30, 30, 30), rough=0)
    cone(L, cx, gy - 66, 8, 13, lambda a, t, X, Y: (np.broadcast_to(rgb(168, 172, 182), X.shape + (3,)).copy(),
                                                  np.ones_like(X)), e=0.45)               # conical helmet
    tube(L, cx - 8, gy - 66, cx + 8, gy - 66, 1.4, 1.4, rgb(130, 134, 144), spec=1.0)
    tube(L, cx + 2.5, gy - 66, cx + 2.5, gy - 59, 1.0, 1.0, rgb(150, 154, 164), spec=1.2)   # nose guard
    tube(L, cx + 12, gy - 54, cx + 18, gy - 44, 3.4, 3, mail, spec=0.8)                 # sword arm
    ellipsoid(L, cx + 19, gy - 43, 3.2, 3.2, rgb(218, 170, 134))
    tube(L, cx + 19, gy - 46, cx + 26, gy - 82, 1.7, 1.0, rgb(214, 220, 230), spec=2.0, rough=0)
    tube(L, cx + 15, gy - 46, cx + 23, gy - 44, 1.2, 1.2, rgb(200, 160, 70), spec=1.2)

    def shield(X, Y, u, v, alb):
        dd = np.sqrt(u * u + v * v)
        alb = np.where((u < 0)[..., None], rgb(200, 190, 170), alb) * (1 + 0.18 * tex(X, Y, 0.3))[..., None]
        alb = np.where((dd > 0.84)[..., None], rgb(110, 112, 120), alb)
        alb = np.where((dd < 0.2)[..., None], rgb(190, 170, 110), alb)
        return alb
    ellipsoid(L, cx - 10, gy - 42, 13, 15, rgb(150, 36, 40), rough=0.08, spec=0.5, texfn=shield)
    return rim_light(L)


def troll2():
    L = HiLayer(124, 128)
    cx, gy = 56.0, 124.0
    skin = rgb(110, 116, 96)
    warts = lambda X, Y, u, v, alb: alb * (0.78 + 0.32 * tex(X, Y, 0.25) + 0.12 * (tex(X, Y, 0.1) > 0.3))[..., None]
    for lx, sh in ((cx - 14, 0.8), (cx + 14, 1.0)):
        tube(L, lx, gy - 40, lx, gy - 8, 9, 8, skin * sh)
        ellipsoid(L, lx + 3, gy - 5, 11, 5, skin * sh * 0.9, rough=0.3)
    ellipsoid(L, cx - 30, gy - 52, 9, 24, skin * 0.82, rough=0.3, texfn=warts)            # back arm, long
    ellipsoid(L, cx, gy - 62, 33, 32, skin, rough=0.25, texfn=warts)                      # huge hunched body
    ellipsoid(L, cx + 4, gy - 50, 20, 15, skin * 1.12, rough=0.2, texfn=warts)            # belly
    ellipsoid(L, cx, gy - 34, 27, 9, rgb(96, 74, 52), rough=0.5,
              texfn=lambda X, Y, u, v, alb: alb * (0.7 + 0.5 * (np.sin(X * 1.5 + Y) > 0))[..., None],
              keep=lambda X, Y, u, v: v > -0.4)                                           # fur loincloth
    hx, hy = cx + 12, gy - 96
    ellipsoid(L, hx, hy, 13, 12, skin, rough=0.25, texfn=warts)
    ellipsoid(L, hx + 2, hy - 5, 12, 4, skin * 0.8, rough=0.3)                            # heavy brow
    for ex in (hx - 2, hx + 7):
        ellipsoid(L, ex, hy - 1, 1.8, 1.6, rgb(255, 120, 40), rough=0, ao_bottom=0)
    ellipsoid(L, hx + 4, hy + 6, 7, 3, rgb(50, 30, 30), rough=0)
    for tx in (hx, hx + 8):
        cone(L, tx, hy + 7, 1.8, 7, lambda a, t, X, Y: (np.broadcast_to(rgb(236, 226, 196), X.shape + (3,)).copy(),
                                                        np.ones_like(X)), e=0.5)        # tusks
    club = rgb(110, 76, 48)
    for i in range(60):                                                                    # spiked club
        t = i / 59
        ellipsoid(L, cx + 30 + t * 18, gy - 52 - t * 62, 4 + t * 8, 4 + t * 8, club, rough=0.35,
                  texfn=lambda X, Y, u, v, alb: alb * (0.8 + 0.3 * tex(X * 3, Y * 0.5, 1))[..., None])
    for k in range(2):
        tube(L, cx + 35 + k * 8, gy - 74 - k * 22, cx + 51 + k * 8, gy - 80 - k * 22, 1.6, 1.6, rgb(80, 82, 90),
             spec=1.0)
    for sx, sy in ((cx + 50, gy - 100), (cx + 58, gy - 108), (cx + 40, gy - 108), (cx + 52, gy - 118)):
        cone(L, sx, sy + 4, 2.2, 7, lambda a, t, X, Y: (np.broadcast_to(rgb(190, 196, 206), X.shape + (3,)).copy(),
                                                       np.ones_like(X)), e=0.5)
    ellipsoid(L, cx + 28, gy - 58, 11, 13, skin, rough=0.25, texfn=warts)                 # fist on the club
    tube(L, cx + 20, gy - 50, cx + 36, gy - 50, 3, 3, rgb(90, 92, 100), spec=1.2)         # broken shackle
    return rim_light(L)
