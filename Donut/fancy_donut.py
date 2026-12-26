import math
import numpy as np
import pygame

# Window & grid (same cell-atlas setup as the tree renderer)
CW, CH, FONT_PX = 9, 14, 15
COLS, ROWS = 84, 48
FOOTER_H = 30
W, H = COLS * CW, ROWS * CH
BG = (10, 12, 18)

# Donut geometry & projection
R1, R2 = 1.0, 2.0
K2 = 6.5
K1 = 60.0
K1_Y = K1 * (CW / CH)  # compensate for tall monospace cells
CHARS = ".,-~:;=!*#$@"

FLAVORS = [
    ("Strawberry", np.array([255, 95, 160], dtype=np.float32)),
    ("Chocolate",  np.array([128, 68, 42],  dtype=np.float32)),
    ("Matcha",     np.array([115, 188, 88], dtype=np.float32)),
    ("Blueberry",  np.array([102, 134, 245], dtype=np.float32)),
    ("Vanilla",    np.array([245, 236, 218], dtype=np.float32)),
]

SPRINKLE_COLORS = np.array([
    [70, 225, 255],   # cyan
    [255, 225, 65],   # yellow
    [95, 245, 150],   # mint
    [255, 250, 245],  # white
    [255, 145, 55],   # orange
    [255, 75, 95],    # cherry
], dtype=np.float32)

# Lighting (light from top-right-front, camera at -Z)
LIGHT = np.array([0.45, 0.65, -0.75], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)
VIEW = np.array([0.0, 0.0, -1.0], dtype=np.float32)
HALF = LIGHT + VIEW
HALF /= np.linalg.norm(HALF)


def drip_height(phi):
    return 0.06 + 0.24 * np.sin(7.0 * phi) + 0.12 * np.cos(13.0 * phi)


def build_donut(icing_rgb, seed=42):
    rng = np.random.default_rng(seed)

    # 1. Dense torus surface points
    theta = np.linspace(0, 2 * np.pi, 180, endpoint=False, dtype=np.float32)
    phi = np.linspace(0, 2 * np.pi, 380, endpoint=False, dtype=np.float32)
    T, P = np.meshgrid(theta, phi, indexing="ij")
    t, p = T.ravel(), P.ravel()

    cos_t, sin_t = np.cos(t), np.sin(t)
    cos_p, sin_p = np.cos(p), np.sin(p)

    # Raised frosting layer over a wavy drip line
    is_icing = sin_t > drip_height(p)
    r_tube = np.where(is_icing, R1 + 0.035, R1).astype(np.float32)

    rad = R2 + r_tube * cos_t
    pts = np.stack([rad * cos_p, r_tube * sin_t, -rad * sin_p], axis=1)
    norms = np.stack([cos_t * cos_p, sin_t, -cos_t * sin_p], axis=1)

    # Dough color + pale golden "fry ring" near equator + baked texture noise
    dough = np.array([212, 144, 78], dtype=np.float32)
    fry_col = np.array([242, 204, 146], dtype=np.float32)
    fry_band = np.exp(-((sin_t + 0.14) / 0.16) ** 2)[:, None]
    dough_rgb = dough * (1.0 - 0.65 * fry_band) + fry_col * (0.65 * fry_band)
    grain = rng.uniform(-12.0, 12.0, size=(len(t), 1)).astype(np.float32)
    dough_rgb += grain

    icing_rgb_arr = icing_rgb + rng.uniform(-6.0, 6.0, size=(len(t), 1)).astype(np.float32)
    colors = np.where(is_icing[:, None], icing_rgb_arr, dough_rgb).astype(np.float32)
    mat = np.where(is_icing, 1, 0).astype(np.uint8)  # 0=dough, 1=icing, 2=sprinkle
    ao = (0.62 + 0.38 * (0.5 * (cos_t + 1.0))).astype(np.float32)  # darker inside hole

    # 2. 3D sprinkles scattered evenly on top of the frosting
    t_cand = rng.uniform(0.1, np.pi - 0.1, 800).astype(np.float32)
    p_cand = rng.uniform(0.0, 2 * np.pi, 800).astype(np.float32)
    area_w = (R2 + R1 * np.cos(t_cand)) / (R2 + R1)
    keep = (np.sin(t_cand) > drip_height(p_cand) + 0.16) & (rng.random(800) < area_w)
    t_s = t_cand[keep][:140]
    p_s = p_cand[keep][:140]

    ct, st = np.cos(t_s), np.sin(t_s)
    cp, sp = np.cos(p_s), np.sin(p_s)
    rs = R2 + (R1 + 0.085) * ct

    centers = np.stack([rs * cp, (R1 + 0.085) * st, -rs * sp], axis=1)
    s_n = np.stack([ct * cp, st, -ct * sp], axis=1)
    u = np.stack([-st * cp, ct, st * sp], axis=1)   # tangent along theta
    v = np.stack([-sp, np.zeros_like(p_s), -cp], axis=1)  # tangent along phi

    ang = rng.uniform(0.0, np.pi, len(t_s)).astype(np.float32)[:, None]
    d1 = np.cos(ang) * u + np.sin(ang) * v
    d2 = -np.sin(ang) * u + np.cos(ang) * v

    ls = np.linspace(-0.14, 0.14, 11, dtype=np.float32)
    ws = np.array([-0.03, 0.0, 0.03], dtype=np.float32)
    LL, WW = np.meshgrid(ls, ws, indexing="ij")
    n_per = LL.size

    s_pts = (
        centers[:, None, :]
        + LL.ravel()[None, :, None] * d1[:, None, :]
        + WW.ravel()[None, :, None] * d2[:, None, :]
    ).reshape(-1, 3)
    s_norms = np.repeat(s_n, n_per, axis=0)
    picked = SPRINKLE_COLORS[rng.integers(0, len(SPRINKLE_COLORS), size=len(t_s))]
    s_cols = np.repeat(picked, n_per, axis=0)
    s_mat = np.full(len(s_pts), 2, dtype=np.uint8)
    s_ao = np.ones(len(s_pts), dtype=np.float32)

    return (
        np.concatenate([pts, s_pts], axis=0),
        np.concatenate([norms, s_norms], axis=0),
        np.concatenate([colors, s_cols], axis=0),
        np.concatenate([mat, s_mat], axis=0),
        np.concatenate([ao, s_ao], axis=0),
    )


class GlyphAtlas:
    """Caches pre-rendered colored ASCII glyphs (quantized RGB) for fast blitting."""

    def __init__(self, font):
        self.font = font
        self.cache = {}

    def get(self, ch, r, g, b):
        qr, qg, qb = r >> 4, g >> 4, b >> 4
        key = (ch, qr, qg, qb)
        surf = self.cache.get(key)
        if surf is None:
            rgb = (qr * 17, qg * 17, qb * 17)
            surf = self.font.render(ch, True, rgb).convert_alpha()
            self.cache[key] = surf
        return surf


def make_stars(count=75, seed=7):
    rng = np.random.default_rng(seed)
    stars = []
    for _ in range(count):
        c = int(rng.integers(0, COLS))
        r = int(rng.integers(0, ROWS))
        phase = float(rng.uniform(0, 2 * math.pi))
        speed = float(rng.uniform(1.0, 2.8))
        ch = ".,+*"[int(rng.integers(0, 4))]
        stars.append((c, r, phase, speed, ch))
    return stars


def render_grid(pts, norms, colors, mat, ao, A, B):
    ca, sa = math.cos(A), math.sin(A)
    cb, sb = math.cos(B), math.sin(B)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], dtype=np.float32)
    rz = np.array([[cb, -sb, 0], [sb, cb, 0], [0, 0, 1]], dtype=np.float32)
    rot_t = (rz @ rx).T

    rp = pts @ rot_t
    rn = norms @ rot_t

    ooz = 1.0 / (K2 + rp[:, 2])
    px = (COLS * 0.5 + K1 * ooz * rp[:, 0]).astype(np.int32)
    py = (ROWS * 0.5 - K1_Y * ooz * rp[:, 1]).astype(np.int32)

    valid = (px >= 0) & (px < COLS) & (py >= 0) & (py < ROWS) & (ooz > 0)
    px, py, ooz = px[valid], py[valid], ooz[valid]
    rn, col, m, ao_v = rn[valid], colors[valid], mat[valid], ao[valid]

    # Blinn-Phong shading: matte dough, glossy icing, bright sprinkles
    diff = np.clip(rn @ LIGHT, 0.0, 1.0)
    spec_dot = np.clip(rn @ HALF, 0.0, 1.0)
    spec = np.where(
        m == 1,
        (spec_dot ** 24) * 0.95,
        np.where(m == 2, (spec_dot ** 14) * 0.40, (spec_dot ** 8) * 0.08),
    ) * (diff > 0.0)

    lum = np.clip((0.18 + 0.72 * diff) * ao_v + spec, 0.0, 1.0)
    c_idx = np.clip((lum * len(CHARS)).astype(np.int32), 0, len(CHARS) - 1)
    c_idx = np.where(m == 2, np.maximum(c_idx, 6), c_idx)  # keep sprinkles chunky

    shade = ((0.22 + 0.85 * diff) * ao_v)[:, None]
    rgb = np.clip(col * shade + (spec * 255.0)[:, None], 0, 255).astype(np.uint8)

    # Back-to-front painter's sort (closest point overwrites last)
    order = np.argsort(ooz)
    px, py, c_idx, rgb = px[order], py[order], c_idx[order], rgb[order]

    char_grid = np.full((ROWS, COLS), -1, dtype=np.int16)
    col_grid = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
    char_grid[py, px] = c_idx
    col_grid[py, px] = rgb
    return char_grid, col_grid


def main():
    pygame.init()
    window = pygame.display.set_mode((W, H + FOOTER_H), pygame.RESIZABLE)
    screen = pygame.Surface((W, H + FOOTER_H))
    pygame.display.set_caption("Fancy ASCII Donut")
    clock = pygame.time.Clock()

    mono = "consolas,menlo,dejavusansmono,couriernew,monospace"
    font = pygame.font.SysFont(mono, FONT_PX, bold=True)
    hud_font = pygame.font.SysFont(mono, 13)
    atlas = GlyphAtlas(font)
    stars = make_stars()

    flavor_idx = 0
    flavor_name, flavor_rgb = FLAVORS[flavor_idx]
    pts, norms, colors, mat, ao = build_donut(flavor_rgb)

    A, B = -0.85, 0.25  # tilt frosted top toward camera right away
    t_sec = 0.0
    paused = False
    running = True

    while running:
        dt = clock.tick(30) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    A, B = -0.85, 0.25
                elif ev.key == pygame.K_c:
                    flavor_idx = (flavor_idx + 1) % len(FLAVORS)
                    flavor_name, flavor_rgb = FLAVORS[flavor_idx]
                    pts, norms, colors, mat, ao = build_donut(flavor_rgb)

        if not paused:
            A += 0.75 * dt
            B += 0.42 * dt
            t_sec += dt

        char_grid, col_grid = render_grid(pts, norms, colors, mat, ao, A, B)

        screen.fill(BG)
        blits = []

        # Draw twinkling background stars where donut isn't covering
        for sc, sr, phase, speed, ch in stars:
            if char_grid[sr, sc] < 0:
                b = int(45 + 55 * (0.5 + 0.5 * math.sin(t_sec * speed + phase)))
                blits.append((atlas.get(ch, b, b + 12, b + 28), (sc * CW, sr * CH)))

        # Draw donut characters
        rows, cols = np.nonzero(char_grid >= 0)
        idxs = char_grid[rows, cols].tolist()
        rgbs = col_grid[rows, cols].tolist()
        for r, c, ci, (cr, cg, cb) in zip(rows.tolist(), cols.tolist(), idxs, rgbs):
            blits.append((atlas.get(CHARS[ci], cr, cg, cb), (c * CW, r * CH)))

        if blits:
            screen.blits(blits)

        # HUD bar
        fps = clock.get_fps()
        deg_a = math.degrees(A) % 360
        deg_b = math.degrees(B) % 360
        left = f"{flavor_name}  ·  rot ({deg_a:5.1f}°, {deg_b:5.1f}°)  ·  {len(pts):,} pts  ·  {fps:4.1f} fps"
        right = "C flavor · Space pause · R reset · Esc quit"
        screen.blit(hud_font.render(left, True, (255, 196, 90)), (10, H + 7))
        r_surf = hud_font.render(right, True, (112, 122, 142))
        screen.blit(r_surf, (W - r_surf.get_width() - 10, H + 7))

        win_w, win_h = window.get_size()
        scaled = pygame.transform.smoothscale(screen, (win_w, win_h))
        window.blit(scaled, (0, 0))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
