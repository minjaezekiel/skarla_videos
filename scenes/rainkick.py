# SPDX-License-Identifier: AGPL-3.0-or-later
"""A boy runs onto a loose ball and strikes it, in rain, on a pitch.

Shot the way the subject would actually be photographed: a long lens from
the touchline, the figure backlit against a wet pitch, rain reading as
streaks because the shutter is open long enough to smear it. That is not
a dodge -- a real camera at 1/120 in failing light produces exactly this,
and matching what a camera does is the whole premise of camera.py.

Built in depth order, far to near:

    sky -> far stand -> goal -> pitch -> markings -> wet sheen
    -> far rain -> figure + shadow + ball -> spray -> near rain -> grade

The figure is articulated from a run cycle rather than drawn pose by
pose: hips and shoulders counter-rotate, the plant foot stops dead while
the hips carry over it, the kicking leg whips through after the hips
have already opened. Those are the things that read as *alive* at this
distance, far more than fingers do.
"""
import math

from skarla import Scene, ease

W, H = 960, 540
scene = Scene(W, H, fps=30, duration=4.0, bg="#0a0d10", name="rainkick")

HORIZON = 236.0
KICK_T = 2.45                      # when boot meets ball
GROUND = 398.0                     # hip height; feet reach ~470


# ---------------------------------------------------------------- helpers

def grass_y(x, depth):
    """Perspective: depth 0 at the horizon, 1 at the camera."""
    return HORIZON + (H - HORIZON) * (depth ** 1.6) + 0.0 * x


def lerp(a, b, u):
    return a + (b - a) * max(0.0, min(1.0, u))


def hexa(c, a):
    """#rrggbb plus an alpha byte."""
    return f"{c}{max(0, min(255, int(a))):02x}"


# ------------------------------------------------------------- the figure
#
# A run cycle with a strike at KICK_T. Angles are in degrees from vertical,
# positive swinging the limb forward (screen right, the way he is running).

def gait(t):
    """Everything about the body at time t, as one dictionary."""
    run_to = max(0.0, min(1.0, t / KICK_T))
    stride = 2.35                                   # strides per second
    ph = (t * stride) % 1.0                         # 0..1 through a stride

    # Approach: decelerating slightly as he plants, not linear.
    x = lerp(140.0, 505.0, ease.out_cubic(run_to)) if t < KICK_T else \
        505.0 + (t - KICK_T) * 26.0

    # The body rises and falls twice a stride -- flight, then compression.
    bob = -5.5 * abs(math.sin(ph * math.pi * 2.0)) + 2.0
    lean = 13.0 - 5.0 * run_to                      # upright as he arrives

    if t < KICK_T - 0.42:
        # Ordinary running: legs in antiphase, arms opposing the legs.
        sw = math.sin(ph * math.pi * 2.0)
        r_thigh, l_thigh = 34.0 * sw, -34.0 * sw
        r_shin = -46.0 * max(0.0, sw) - 12.0
        l_shin = -46.0 * max(0.0, -sw) - 12.0
        r_arm, l_arm = -30.0 * sw, 30.0 * sw
        plant = 0.0
    else:
        # The strike. Plant foot lands and stops; hips rotate over it; the
        # kicking leg trails, then whips through *after* the hips open.
        u = (t - (KICK_T - 0.42)) / 0.84
        u = max(0.0, min(1.0, u))
        whip = ease.in_out_cubic(max(0.0, (u - 0.28) / 0.72))
        l_thigh = lerp(-26.0, 8.0, ease.out_cubic(min(u / 0.5, 1.0)))
        l_shin = lerp(-30.0, -6.0, ease.out_cubic(min(u / 0.5, 1.0)))
        r_thigh = lerp(-46.0, 62.0, whip)
        r_shin = lerp(-72.0, -4.0, ease.out_cubic(max(0.0, (u - 0.42) / 0.58)))
        r_arm = lerp(-20.0, -62.0, whip)            # arms counterbalance
        l_arm = lerp(28.0, 74.0, whip)
        bob += lerp(0.0, 5.0, ease.out_cubic(min(u / 0.4, 1.0)))
        plant = whip
        lean -= 7.0 * whip                          # he leans back over it

    return {"x": x, "y": GROUND + bob, "lean": lean, "ph": ph,
            "r_thigh": r_thigh, "l_thigh": l_thigh,
            "r_shin": r_shin, "l_shin": l_shin,
            "r_arm": r_arm, "l_arm": l_arm, "plant": plant}


def limb(c, x, y, ang, length, w0, w1, col):
    """One segment, drawn as a tapered quad. Returns its far end.

    `ang` is degrees from straight down, positive swinging the far end
    toward screen right -- so 0 hangs vertically and the limb always
    descends, which is the thing the first version got wrong.
    """
    a = math.radians(ang)
    ex, ey = x + math.sin(a) * length, y + math.cos(a) * length
    px, py = math.cos(a), -math.sin(a)
    c.polygon([(x + px * w0, y + py * w0), (ex + px * w1, ey + py * w1),
               (ex - px * w1, ey - py * w1), (x - px * w0, y - py * w0)],
              fill=col)
    c.circle(ex, ey, w1, fill=col)
    return ex, ey


def draw_boy(c, g, kit, skin, rim):
    """Hips up, then limbs -- far side first so the near side overlaps."""
    hx, hy = g["x"], g["y"] - 74.0
    lean = g["lean"]
    sx = hx - math.sin(math.radians(lean)) * 46.0
    sy = hy - math.cos(math.radians(lean)) * 46.0

    # Far arm and far leg, darker: they are in the body's own shadow.
    far = "#0d1116"
    limb(c, sx, sy, g["l_arm"], 24.0, 4.2, 3.2, far)
    kx, ky = limb(c, hx, hy, g["l_thigh"], 32.0, 7.0, 5.4, far)
    limb(c, kx, ky, g["l_thigh"] + g["l_shin"], 30.0, 5.2, 3.6, far)

    # Torso: a tapered trunk from hips to shoulders.
    tw0, tw1 = 13.0, 15.5
    a = math.radians(lean)
    px, py = math.cos(a), -math.sin(a)
    c.polygon([(hx + px * tw0, hy + py * tw0), (sx + px * tw1, sy + py * tw1),
               (sx - px * tw1, sy - py * tw1), (hx - px * tw0, hy - py * tw0)],
              fill=kit)
    # Shorts.
    c.polygon([(hx + px * 13.5, hy + py * 13.5), (hx - px * 13.5, hy - py * 13.5),
               (hx - px * 12.0, hy - py * 12.0 + 19.0),
               (hx + px * 12.0, hy + py * 12.0 + 19.0)], fill="#15181d")

    # Head: skull plus jaw, tipped with the lean, looking down at the ball.
    nx = sx - math.sin(a) * 15.0
    ny = sy - math.cos(a) * 15.0
    c.ellipse(nx + 1.5, ny - 1.0, 10.2, 11.4, fill=skin)
    c.ellipse(nx + 4.0, ny + 4.5, 7.2, 6.0, fill=skin)       # jaw forward
    c.ellipse(nx - 1.0, ny - 5.0, 10.0, 8.2, fill="#141015")  # hair mass
    c.circle(nx - 7.0, ny + 1.0, 2.0, fill="#1a1216")         # ear hollow

    # Near arm and near leg, lit.
    limb(c, sx, sy, g["r_arm"], 25.0, 4.6, 3.4, skin)
    kx, ky = limb(c, hx, hy, g["r_thigh"], 33.0, 7.6, 5.8, skin)
    fx, fy = limb(c, kx, ky, g["r_thigh"] + g["r_shin"], 31.0,
                  5.6, 3.8, skin)
    c.ellipse(fx + 3.0, fy + 2.0, 7.5, 4.0, fill="#101317")   # boot

    # Rim light down the back edge, which is what separates him from the
    # pitch when both are dark. One stroke, not a glow.
    c.line([(sx - 14.0, sy), (hx - 12.0, hy), (hx - 11.0, hy + 17.0)],
           stroke=rim, width=2)
    c.line([(nx - 9.0, ny - 6.0), (nx - 10.0, ny + 3.0)], stroke=rim, width=2)
    return fx, fy


def ball_at(t):
    """Loose, then struck: a flat drive that rises and runs away."""
    if t < KICK_T:
        # Rolling gently toward him, slowing on wet grass.
        u = t / KICK_T
        return 596.0 - 32.0 * ease.out_cubic(u), 452.0, 11.0, u * 540.0
    d = t - KICK_T
    x = 564.0 + 760.0 * d
    y = 452.0 - (250.0 * d - 150.0 * d * d)
    return x, max(96.0, y), max(5.0, 11.0 - 2.4 * d), 540.0 + d * 2100.0


# ------------------------------------------------------------------ draw

@scene.draw
def draw(c, t, f):
    g = gait(t)
    bx, by, br, bspin = ball_at(t)

    # --- sky: overcast, brighter at the horizon where the light gets under
    c.gradient("#8e97a2", "#b9c0c7", angle=90, x=0, y=0, w=W, h=int(HORIZON) + 2)
    for i in range(7):                                   # rain haze banding
        yy = 40 + i * 26
        c.rect(0, yy, W, 20, fill=hexa("#c3c9ce", 16 + i * 4))

    # --- far stand, flattened by the long lens and the rain
    c.rect(0, HORIZON - 54, W, 56, fill="#3c444d")
    for i in range(0, W, 9):
        c.rect(i, HORIZON - 52 + (i % 3), 6, 44, fill=hexa("#2c333b", 150))
    c.rect(0, HORIZON - 8, W, 10, fill="#222830")

    # --- goal, off to the right, posts catching the sky
    gx = 742.0
    c.rect(gx, HORIZON - 42, 5, 48, fill="#c9ced3")
    c.rect(gx + 182, HORIZON - 42, 5, 48, fill="#c9ced3")
    c.rect(gx, HORIZON - 45, 187, 5, fill="#d3d8dc")
    for i in range(14):                                   # netting
        u = i / 13.0
        c.line([(gx + 4 + u * 179, HORIZON - 41), (gx + 10 + u * 171, HORIZON + 5)],
               stroke=hexa("#aeb6bd", 70), width=1)
    for i in range(6):
        v = i / 5.0
        c.line([(gx + 3 + v * 7, HORIZON - 40 + v * 44),
                (gx + 186 - v * 9, HORIZON - 40 + v * 44)],
               stroke=hexa("#aeb6bd", 55), width=1)

    # --- pitch: wet grass, darker toward the camera, mown in bands
    c.gradient("#2f4a2c", "#16271a", angle=90, x=0, y=int(HORIZON),
               w=W, h=H - int(HORIZON))
    for i in range(9):
        d0, d1 = i / 9.0, (i + 1) / 9.0
        y0, y1 = grass_y(0, d0), grass_y(0, d1)
        if i % 2 == 0:
            c.rect(0, y0, W, max(1.0, y1 - y0), fill=hexa("#3a5733", 46))

    # --- markings, converging with the perspective
    c.line([(0, grass_y(0, 0.10)), (W, grass_y(0, 0.10))],
           stroke=hexa("#e6ecee", 120), width=2)
    c.line([(286, H), (470, HORIZON + 6)], stroke=hexa("#e6ecee", 95), width=3)

    # --- wet sheen: the pitch is a mirror where the sky lands on it
    sheen = c.layer()
    sheen.rect(0, HORIZON, W, H - HORIZON, fill=hexa("#9fb0bd", 30))
    for i in range(34):                                   # standing water
        px = (i * 211) % W
        d = 0.12 + ((i * 53) % 100) / 118.0
        py, pw = grass_y(px, d), 16 + (i % 5) * 13 * d
        sheen.ellipse(px, py, pw, pw * 0.16, fill=hexa("#b6c6d2", 54))
    sheen.blur(3)
    c.compose(sheen, opacity=0.72)

    # --- rain behind the subject: fine, faint, nearly vertical
    for i in range(300):
        s = (i * 7919 + f * 1301) % 100000
        rx = (s * 37) % W
        ry = (s * 61 + f * 46) % H
        if ry < HORIZON - 40:
            continue
        ln = 9 + (s % 7)
        c.line([(rx, ry), (rx - 2.0, ry + ln)], stroke=hexa("#c3d2dc", 44), width=1)

    # --- contact shadow, then the ball behind the boot before the strike
    c.ellipse(g["x"] + 4.0, GROUND + 74.0, 26.0, 6.0, fill=hexa("#05080a", 150))
    if t >= KICK_T:
        pass
    else:
        c.circle(bx, by, br, fill="#dfe4e7")
        c.circle(bx - br * 0.3, by - br * 0.3, br * 0.42, fill="#f4f7f8")
        c.ellipse(bx, by + br * 0.9, br * 1.2, br * 0.3, fill=hexa("#05080a", 120))

    draw_boy(c, g, kit="#1d2a46", skin="#7a4f36", rim="#aebecb")

    # --- the struck ball, in front, smeared along its own travel
    if t >= KICK_T:
        d = t - KICK_T
        for s in range(6):                                 # shutter smear
            u = s / 5.0
            sx2, sy2, sr2, _ = ball_at(t - u * 0.020)
            c.circle(sx2, sy2, sr2, fill=hexa("#dfe4e7", int(210 - u * 150)))
        c.circle(bx - br * 0.3, by - br * 0.35, br * 0.4, fill="#f4f7f8")

        # --- spray thrown off the boot at the moment of contact
        if d < 0.5:
            k = 1.0 - d / 0.5
            for i in range(44):
                a = math.radians(188 + (i * 269) % 150)
                v = 40 + (i * 97) % 130
                dx = math.cos(a) * v * d
                dy = math.sin(a) * v * d + 150 * d * d
                c.circle(564 + dx, 452 + dy, max(0.7, 2.1 * k),
                         fill=hexa("#d7e4ec", int(190 * k)))

    # --- rain in front: longer, brighter, out of focus
    near = c.layer()
    for i in range(140):
        s = (i * 5417 + f * 2267) % 100000
        rx = (s * 29) % W
        ry = (s * 83 + f * 118) % (H + 120) - 60
        ln = 20 + (s % 16)
        near.line([(rx, ry), (rx - 5.0, ry + ln)],
                  stroke=hexa("#dbe7ef", 120), width=2)
    near.blur(2)
    c.compose(near, opacity=0.8)

    # --- grade: lift the blacks the way a wet overcast scene actually sits,
    # and take a little saturation out of the whole frame.
    c.rect(0, 0, W, H, fill=hexa("#223040", 26))
    c.rect(0, 0, W, 60, fill=hexa("#0a0e13", 40))
    c.rect(0, H - 60, W, 60, fill=hexa("#0a0e13", 52))
