"""Dish Brain Pong.

A one-paddle pong game controlled by a single leaky neuron living in a dish.

How it learns
-------------
The neuron has five synapses: ball offset, ball vertical speed, distance, an
anticipation term (vy * dx), and a bias. Learning is a quiet kind of evolution
inside the cell: it keeps a little cloud of candidate wirings and tests them.

  * HIT  -> a calm beat. The wiring that caught the ball is kept; the cell calms.
  * MISS -> noise. Failed wirings are dropped and a fresh noisy variant is tried.

Every few candidates the best wirings are averaged into the cell (consolidation),
so the mean brain keeps improving. The best rally ever seen is never lost.

A rally of MAX_HITS (16) is a perfect rally: the trial ends there, so "best
rally" can never go above 16. That number is the game's ceiling, not a learning
plateau. Real progress shows up in the average rally and the perfect rate.
Exploration also cools down once the cell starts mastering the game, so it
stops re-testing noisy wirings and settles on its best one instead of hovering
around 12 hits.

Run:
    python dish_pong.py               play the game (learning on screen)
    python dish_pong.py --train 600   headless training curve in the console

Controls:
    Space  pause        R  new brain (reset)     M  mute        Esc  quit
    1 2 3 4 5 6  speed 1x / 2x / 4x / 8x / 16x / 32x   (starts at 8x)
"""

import math
import os
import random
import struct
import sys
import tempfile
import time
import wave

GAME_W, GAME_H = 680, 600
PANEL_W = 320
WIN_W, WIN_H = GAME_W + PANEL_W, GAME_H

PADDLE_X = 40
PADDLE_W = 14
PADDLE_H = 84
PADDLE_SPEED = 430.0

BALL_R = 9
BALL_SPEED = 500.0
BALL_SPEED_CAP = 1000.0
BALL_RAMP = 1.06

MAX_HITS = 16
EXPLORE_FLOOR = 0.03
MASTERY_FROM = 14.0
TRAIN_LAUNCHES = [
    (-0.55, 0.32),
    (0.55, 0.68),
    (0.00, 0.50),
    (0.30, 0.35),
]

STD_MIN = 0.04
STD_LOOSE = 0.60
STD_MAX = 1.20
SHAPE_W = 0.7
MAX_SCORE = MAX_HITS + SHAPE_W
SIM_DT = 1.0 / 120.0

BG = "#070a12"
GAME_BG = "#0b1120"
PANEL_BG = "#080b13"
DISH = "#12203a"
GRID = "#182642"
BALL = "#e9f6ff"
PADDLE = "#39d0c8"
HIT = "#5ef0b0"
MISS = "#ff5d6c"
CAP = "#ffd76a"
TEXT = "#c7d5f0"
DIM = "#56688c"
ACCENT = "#8b7bff"
SOMA_CALM = "#153344"
SOMA_HOT = "#7df9ff"


def _rgb(c):
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def blend(c1, c2, t):
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _rgb(c1)
    r2, g2, b2 = _rgb(c2)
    return "#%02x%02x%02x" % (
        int(r1 + (r2 - r1) * t),
        int(g1 + (g2 - g1) * t),
        int(b1 + (b2 - b1) * t),
    )


class Brain:
    N_IN = 5
    POP = 8
    ELITE = 3
    BALLS_PER_CAND = len(TRAIN_LAUNCHES)

    def __init__(self, rng):
        self.rng = rng
        self.mu = [rng.gauss(0.6, 0.4)] + [rng.gauss(0.0, 0.3) for _ in range(4)]
        self.std = [0.7] * self.N_IN
        self.explore = 1.0
        self.best_w = list(self.mu)
        self.best_score = -1.0
        self.best_hits = 0
        self.last_hits = 0
        self.trials = 0
        self.avg_hits = 0.0
        self.avg_alpha = 0.06
        self.history = []
        self.best_history = []
        self.v = 0.0
        self.tau = 0.06
        self.population = []
        self.cand_fit = []
        self.cand_ball = 0
        self.cand_index = 0
        self.generation = 0
        self.w = list(self.mu)
        self.start_w = list(self.mu)
        self.disp_w = list(self.mu)
        self._sample()

    def _sample(self):
        if self.cand_index == 0:
            self.start_w = list(self.best_w)
        else:
            self.start_w = [
                self.mu[j]
                + self.std[j] * self.explore * self.rng.gauss(0.0, 1.0)
                for j in range(self.N_IN)
            ]
        self.w = list(self.start_w)
        self.disp_w = list(self.start_w)
        self.cand_fit = []
        self.cand_ball = 0
        self.v = 0.0

    def launch_spec(self):
        return TRAIN_LAUNCHES[self.cand_ball % len(TRAIN_LAUNCHES)]

    def launch_angle(self):
        return self.launch_spec()[0]

    def launch_y(self):
        return self.launch_spec()[1]

    def reset_state(self):
        self.v = 0.0

    def act(self, feats, dt):
        z = sum(w * f for w, f in zip(self.w, feats))
        decay = math.exp(-dt / self.tau)
        self.v = self.v * decay + (1.0 - decay) * z
        return math.tanh(self.v), self.v

    def perfect_rate(self, window=120):
        recent = self.history[-window:]
        if not recent:
            return 0.0
        return sum(1 for h in recent if h >= MAX_HITS) / len(recent)

    def on_hit(self):
        self.disp_w = [
            0.86 * d + 0.14 * s for d, s in zip(self.disp_w, self.start_w)
        ]

    def on_ball(self, hits, missed, miss_gap=GAME_H):
        if missed:
            self.disp_w = [
                d + 0.09 * random.gauss(0.0, 1.0) for d in self.disp_w
            ]
        self.trials += 1
        self.last_hits = hits
        self.avg_hits += self.avg_alpha * (hits - self.avg_hits)
        if hits > self.best_hits:
            self.best_hits = hits
        self.history.append(hits)
        self.best_history.append(self.best_hits)
        if len(self.history) > 240:
            self.history.pop(0)
            self.best_history.pop(0)

        shape = max(0.0, 1.0 - miss_gap / GAME_H)
        self.cand_fit.append(hits + SHAPE_W * shape)
        self.cand_ball += 1
        if len(self.cand_fit) < self.BALLS_PER_CAND:
            return None

        score = sum(self.cand_fit) / len(self.cand_fit)
        self.population.append((score, list(self.start_w)))
        self.cand_index += 1
        if self.cand_index < self.POP:
            self._sample()
            return ("cand", None)
        return self._consolidate()

    def _consolidate(self):
        self.generation += 1
        self.population.sort(key=lambda t: t[0], reverse=True)
        improved = self.population[0][0] > self.best_score
        if improved:
            self.best_score = self.population[0][0]
            self.best_w = list(self.population[0][1])

        # Only a genuine generalist can score near the maximum, so how close
        # the best-ever wiring is to MAX_SCORE tells us whether it is safe to
        # stop exploring. A one-launch specialist scores about 4 and must not
        # be allowed to lock the cell in.
        mastery = max(
            0.0,
            min(1.0, (self.best_score - MASTERY_FROM) / (MAX_SCORE - MASTERY_FROM)),
        )

        elites = [ww for _, ww in self.population[: self.ELITE]]
        self.mu = [sum(col) / len(elites) for col in zip(*elites)]
        new_std = []
        floor = STD_MIN + (STD_LOOSE - STD_MIN) * (1.0 - mastery)
        for j in range(self.N_IN):
            vals = [ww[j] for ww in elites]
            m = self.mu[j]
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            s = 0.80 * self.std[j] + 0.20 * sd + 0.02
            new_std.append(max(floor, min(STD_MAX, s)))
        self.std = new_std
        # Cool the exploration down as the cell masters the game: early
        # generations try wild wirings, late ones play the consolidated brain.
        self.explore = 1.0 - (1.0 - EXPLORE_FLOOR) * mastery
        self.population = []
        self.cand_index = 0
        self._sample()
        return ("gen", improved)


class Sim:
    def __init__(self, brain, rng):
        self.brain = brain
        self.rng = rng
        self.paddle_y = (GAME_H - PADDLE_H) / 2.0
        self.ball_x = GAME_W * 0.62
        self.ball_y = GAME_H / 2.0
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.hits = 0
        self.cross_gap = None
        self.state = "serve"
        self.serve_timer = 0.25
        self.events = []
        self.spawn()

    def spawn(self):
        ang = self.brain.launch_angle()
        self.ball_x = GAME_W * 0.62
        self.ball_y = GAME_H * self.brain.launch_y()
        self.ball_vx = -BALL_SPEED * math.cos(ang)
        self.ball_vy = BALL_SPEED * math.sin(ang)
        self.paddle_y = (GAME_H - PADDLE_H) / 2.0
        self.hits = 0
        self.cross_gap = None
        self.brain.reset_state()
        self.state = "play"

    def features(self):
        px = PADDLE_X + PADDLE_W / 2.0
        py = self.paddle_y + PADDLE_H / 2.0
        dy = (self.ball_y - py) / (GAME_H / 2.0)
        vy = self.ball_vy / BALL_SPEED
        dx = (self.ball_x - px) / GAME_W
        lead = vy * dx
        return [
            max(-1.0, min(1.0, dy)),
            max(-1.0, min(1.0, vy)),
            max(0.0, min(1.0, dx)),
            max(-1.0, min(1.0, lead)),
            1.0,
        ]

    def _end_trial(self, missed):
        hits = self.hits
        gap = self.cross_gap if self.cross_gap is not None else GAME_H
        result = self.brain.on_ball(hits, missed, gap)
        kind = "miss" if missed else "cap"
        self.events.append((kind, self.ball_x, self.ball_y, hits, False))
        if result is not None and result[0] == "gen":
            self.events.append(
                ("gen", self.ball_x, self.ball_y, hits, bool(result[1]))
            )
        self.state = "serve"
        self.serve_timer = 0.45
        self.hits = 0

    def step(self, dt):
        if self.state == "serve":
            self.serve_timer -= dt
            if self.serve_timer <= 0:
                self.spawn()
            return

        feats = self.features()
        a, _ = self.brain.act(feats, dt)
        self.paddle_y += a * PADDLE_SPEED * dt
        self.paddle_y = max(0.0, min(GAME_H - PADDLE_H, self.paddle_y))

        speed = max(abs(self.ball_vx), abs(self.ball_vy))
        n = max(1, int(math.ceil(speed * dt / 5.0)))
        h = dt / n
        for _ in range(n):
            if self.state != "play":
                break
            self._move_ball(h)

    def _move_ball(self, dt):
        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt

        if self.ball_y - BALL_R < 0:
            self.ball_y = BALL_R
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y + BALL_R > GAME_H:
            self.ball_y = GAME_H - BALL_R
            self.ball_vy = -abs(self.ball_vy)

        if self.ball_x + BALL_R > GAME_W:
            self.ball_x = GAME_W - BALL_R
            self.ball_vx = -abs(self.ball_vx)

        front = PADDLE_X + PADDLE_W
        if self.ball_vx > 0:
            self.cross_gap = None
        elif self.cross_gap is None and self.ball_x - BALL_R <= front:
            self.cross_gap = abs(
                self.ball_y - (self.paddle_y + PADDLE_H / 2.0)
            )

        if (
            self.ball_vx < 0
            and self.ball_x - BALL_R <= front
            and self.ball_x + BALL_R >= PADDLE_X
            and self.ball_y + BALL_R >= self.paddle_y
            and self.ball_y - BALL_R <= self.paddle_y + PADDLE_H
        ):
            self.ball_x = front + BALL_R
            offset = (self.ball_y - (self.paddle_y + PADDLE_H / 2.0)) / (
                PADDLE_H / 2.0
            )
            offset = max(-1.0, min(1.0, offset))
            speed = min(BALL_SPEED_CAP, math.hypot(self.ball_vx, self.ball_vy) * BALL_RAMP)
            ang = offset * 0.85
            self.ball_vx = abs(speed * math.cos(ang))
            self.ball_vy = speed * math.sin(ang)
            self.hits += 1
            self.brain.on_hit()
            self.events.append(("hit", self.ball_x, self.ball_y, self.hits, False))
            if self.hits >= MAX_HITS:
                self._end_trial(False)
            return

        if self.ball_vx < 0 and self.ball_x + BALL_R < PADDLE_X - 4:
            self._end_trial(True)


def run_headless(n, seed=1234):
    rng = random.Random(seed)
    brain = Brain(rng)
    sim = Sim(brain, rng)
    dt = 1.0 / 120.0
    last_trials = 0
    t0 = time.time()
    while brain.trials < n:
        sim.step(dt)
        sim.events.clear()
        if brain.trials != last_trials and brain.trials % 50 == 0:
            last_trials = brain.trials
            print(
                "trial %4d | avg %5.2f | best %2d/%d | perfect %3d%% | gen %3d"
                % (
                    brain.trials,
                    brain.avg_hits,
                    brain.best_hits,
                    MAX_HITS,
                    round(100 * brain.perfect_rate()),
                    brain.generation,
                )
            )
    print(
        "done %d trials in %.1fs | avg %.2f | best %d/%d | perfect %d%% | weights %s"
        % (
            brain.trials,
            time.time() - t0,
            brain.avg_hits,
            brain.best_hits,
            MAX_HITS,
            round(100 * brain.perfect_rate()),
            ", ".join("%+.2f" % w for w in brain.best_w),
        )
    )


def make_sounds():
    sounds = {"hit": None, "miss": None, "cap": None}
    try:
        rate = 22050
        specs = {
            "hit": (0.14, 392.0, "tone"),
            "miss": (0.20, 0.0, "noise"),
            "cap": (0.22, 523.0, "tone"),
        }
        for name, (dur, freq, kind) in specs.items():
            path = os.path.join(tempfile.gettempdir(), "dishbrain_%s.wav" % name)
            n = int(rate * dur)
            frames = bytearray()
            for i in range(n):
                t = i / rate
                env = math.sin(math.pi * i / n)
                if kind == "tone":
                    s = 0.45 * math.sin(2 * math.pi * freq * t)
                    s += 0.18 * math.sin(2 * math.pi * freq * 2 * t)
                    v = int(32767 * 0.35 * env * s)
                else:
                    s = random.uniform(-1.0, 1.0)
                    v = int(32767 * 0.28 * (env ** 0.5) * s)
                v = max(-32768, min(32767, v))
                frames += struct.pack("<h", v)
            with wave.open(path, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(rate)
                f.writeframes(bytes(frames))
            sounds[name] = path
    except Exception:
        pass
    return sounds


def play_sound(path):
    if not path:
        return
    try:
        import winsound

        winsound.PlaySound(
            path,
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
        )
    except Exception:
        pass


class GameApp:
    def __init__(self, root):
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.rng = random.Random()
        self.brain = Brain(self.rng)
        self.sim = Sim(self.brain, self.rng)
        self.sounds = make_sounds()
        self.muted = False
        self.paused = False
        self.time_scale = 8.0
        self.acc = 0.0
        self.running = True
        self.effects = []
        self.flash_life = 0.0
        self.flash_color = MISS
        self.graph_dirty = True
        self.last_trials = 0
        self.status = "waking up"
        self.status_life = 0.0

        root.title("Dish Brain Pong")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.canvas = tk.Canvas(
            root,
            width=WIN_W,
            height=WIN_H,
            bg=BG,
            highlightthickness=0,
        )
        self.canvas.pack()

        self.build_static()
        self.build_dynamic()
        self.bind()

        self.last = time.perf_counter()
        self._after_id = None
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._after_id = root.after(16, self.tick)

    def build_static(self):
        c = self.canvas
        c.create_rectangle(0, 0, GAME_W, GAME_H, fill=GAME_BG, outline="")
        c.create_rectangle(GAME_W, 0, WIN_W, WIN_H, fill=PANEL_BG, outline="")
        c.create_line(GAME_W, 0, GAME_W, GAME_H, fill=GRID, width=2)
        c.create_line(GAME_W - 2, 0, GAME_W - 2, GAME_H, fill=GRID)
        for y in range(0, GAME_H, 40):
            c.create_line(GAME_W - 1, y, GAME_W - 1, y + 18, fill="#24365a")

        cx = GAME_W + PANEL_W / 2.0
        self.dish_c = (cx, 300.0)
        c.create_oval(
            cx - 92, 300 - 92, cx + 92, 300 + 92, outline=DISH, width=2
        )
        c.create_oval(
            cx - 80, 300 - 80, cx + 80, 300 + 80, outline="#0e1a2e", width=1
        )

        c.create_text(
            GAME_W + 22,
            26,
            text="DISH BRAIN",
            anchor="w",
            fill=TEXT,
            font=("Consolas", 18, "bold"),
        )
        c.create_text(
            GAME_W + 22,
            50,
            text="one neuron, learning pong",
            anchor="w",
            fill=DIM,
            font=("Consolas", 9),
        )
        self.speed_item = c.create_text(
            WIN_W - 22,
            50,
            text="%dx" % int(self.time_scale),
            anchor="e",
            fill=ACCENT,
            font=("Consolas", 10, "bold"),
        )

        gx0, gy0 = GAME_W + 22, 452
        gx1, gy1 = WIN_W - 22, WIN_H - 22
        c.create_rectangle(gx0, gy0, gx1, gy1, outline=GRID, fill="#060910")
        c.create_text(
            gx0 + 4,
            gy0 - 10,
            text="rally length over trials",
            anchor="w",
            fill=DIM,
            font=("Consolas", 8),
        )
        self.graph_box = (gx0 + 6, gy0 + 6, gx1 - 6, gy1 - 6)

    def build_dynamic(self):
        c = self.canvas
        cx, cy = self.dish_c
        self.paddle = c.create_rectangle(
            PADDLE_X, self.sim.paddle_y, PADDLE_X + PADDLE_W,
            self.sim.paddle_y + PADDLE_H, fill=PADDLE, outline="",
        )
        self.ball = c.create_oval(0, 0, 0, 0, fill=BALL, outline="")

        self.flash = c.create_rectangle(
            3, 3, GAME_W - 3, GAME_H - 3, outline=MISS, width=6, state="hidden"
        )

        self.stat_items = []
        labels = ["trial", "hits / ball", "best rally", "perfect %", "avg rally",
                  "noise"]
        for i, lab in enumerate(labels):
            y = 84 + i * 20
            c.create_text(
                GAME_W + 22, y, text=lab, anchor="w", fill=DIM,
                font=("Consolas", 10),
            )
            item = c.create_text(
                WIN_W - 22, y, text="", anchor="e", fill=TEXT,
                font=("Consolas", 11, "bold"),
            )
            self.stat_items.append(item)

        self.status_item = c.create_text(
            GAME_W + 22, 206, text="", anchor="w", fill=ACCENT,
            font=("Consolas", 10, "italic"),
        )

        self.syn_labels = ["dy", "vy", "dx", "v.dx", "1"]
        self.syn_lines = []
        self.syn_texts = []
        ys = [235, 267, 300, 333, 365]
        for lab, y in zip(self.syn_labels, ys):
            line = c.create_line(cx - 72, y, cx, cy, fill=DIM, width=1)
            txt = c.create_text(
                GAME_W + 20, y, text=lab, anchor="w", fill=DIM,
                font=("Consolas", 9),
            )
            self.syn_lines.append(line)
            self.syn_texts.append(txt)
        self.syn_y = ys

        self.soma = c.create_oval(
            cx - 30, cy - 30, cx + 30, cy + 30,
            fill=SOMA_CALM, outline=SOMA_HOT, width=2,
        )
        self.soma_glow = c.create_oval(
            cx - 40, cy - 40, cx + 40, cy + 40, outline="", width=1
        )
        self.soma_text = c.create_text(
            cx, cy, text="", fill="#bfeefe", font=("Consolas", 9, "bold")
        )

        self.graph_raw = c.create_line(0, 0, 1, 1, fill="#2b3a5c", width=1)
        self.graph_ma = c.create_line(0, 0, 1, 1, fill=HIT, width=2, smooth=True)
        self.graph_best = c.create_line(0, 0, 1, 1, fill=ACCENT, width=1)

    def bind(self):
        self.root.bind("<Escape>", lambda e: self.close())
        self.root.bind("<space>", lambda e: self.toggle_pause())
        self.root.bind("<KeyPress-r>", lambda e: self.reset_brain())
        self.root.bind("<KeyPress-R>", lambda e: self.reset_brain())
        self.root.bind("<KeyPress-m>", lambda e: self.toggle_mute())
        self.root.bind("<KeyPress-M>", lambda e: self.toggle_mute())
        for key, scale in (
            ("1", 1.0), ("2", 2.0), ("3", 4.0),
            ("4", 8.0), ("5", 16.0), ("6", 32.0),
        ):
            self.root.bind(
                "<KeyPress-%s>" % key,
                lambda e, s=scale: self.set_scale(s),
            )

    def set_scale(self, scale):
        self.time_scale = scale
        self.canvas.itemconfig(self.speed_item, text="%dx" % int(scale))
        self.status = "speed %dx" % int(scale)
        self.status_life = 1.2

    def toggle_pause(self):
        self.paused = not self.paused
        self.status = "paused" if self.paused else "running"
        self.status_life = 2.0

    def toggle_mute(self):
        self.muted = not self.muted
        self.status = "muted" if self.muted else "sound on"
        self.status_life = 2.0

    def reset_brain(self):
        self.brain = Brain(self.rng)
        self.sim = Sim(self.brain, self.rng)
        self.effects = [e for e in self.effects]
        self.status = "new brain in the dish"
        self.status_life = 2.5
        self.graph_dirty = True
        self.last_trials = 0

    def close(self):
        self.running = False
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            self.root.destroy()
        except Exception:
            pass

    def spawn_ring(self, x, y, color):
        item = self.canvas.create_oval(x, y, x, y, outline=color, width=3)
        self.effects.append(
            {"type": "ring", "x": x, "y": y, "r": 2.0, "life": 1.0,
             "item": item, "color": color}
        )

    def spawn_text(self, x, y, text, color, size=11):
        item = self.canvas.create_text(
            x, y, text=text, fill=color, font=("Consolas", size, "bold")
        )
        self.effects.append(
            {"type": "text", "x": x, "y": y, "life": 1.1,
             "item": item, "color": color}
        )

    def spawn_particles(self, x, y, color, n=16, speed=190.0):
        for _ in range(n):
            ang = random.uniform(0, 2 * math.pi)
            sp = random.uniform(speed * 0.3, speed)
            item = self.canvas.create_oval(
                x - 2, y - 2, x + 2, y + 2, fill=color, outline=""
            )
            self.effects.append(
                {"type": "particle", "x": x, "y": y,
                 "vx": math.cos(ang) * sp, "vy": math.sin(ang) * sp,
                 "life": random.uniform(0.4, 0.9), "item": item, "color": color}
            )

    def handle_events(self):
        if self.brain.trials != self.last_trials:
            self.last_trials = self.brain.trials
            self.graph_dirty = True
        for kind, x, y, hits, improved in self.sim.events:
            if kind == "hit":
                self.spawn_ring(x, y, HIT)
                self.spawn_text(x, y - 24, "calm beat", HIT, 10)
                self.spawn_particles(x, y, HIT, n=6, speed=90)
                self.status = "hit -> calm, consolidate"
                self.status_life = 1.4
                if not self.muted:
                    play_sound(self.sounds["hit"])
            elif kind == "cap":
                self.spawn_ring(x, y, CAP)
                self.spawn_ring(x, y, HIT)
                self.spawn_text(GAME_W / 2, 90, "perfect rally!", CAP, 16)
                self.spawn_particles(x, y, CAP, n=26, speed=260)
                self.status = "perfect rally -> settle"
                self.status_life = 2.0
                if not self.muted:
                    play_sound(self.sounds["cap"])
            elif kind == "miss":
                self.spawn_particles(x, y, MISS, n=22, speed=300)
                self.spawn_text(max(90, x), y - 20, "MISS -> noise", MISS, 12)
                self.flash_life = 1.0
                self.flash_color = MISS
                self.status = "miss -> inject noise, rewire"
                self.status_life = 1.6
                if not self.muted:
                    play_sound(self.sounds["miss"])
            elif kind == "gen":
                if improved:
                    self.spawn_text(self.dish_c[0], self.dish_c[1] - 108,
                                    "consolidate", HIT, 10)
                    self.status = "generation improved -> calm beat"
                else:
                    self.spawn_text(self.dish_c[0], self.dish_c[1] - 108,
                                    "rewire", MISS, 10)
                    self.status = "generation failed -> noise"
                self.status_life = 1.8
        self.sim.events = []

    def update_effects(self, dt):
        alive = []
        for e in self.effects:
            e["life"] -= dt
            if e["life"] <= 0:
                self.canvas.delete(e["item"])
                continue
            if e["type"] == "ring":
                e["r"] += 150 * dt
                self.canvas.coords(
                    e["item"], e["x"] - e["r"], e["y"] - e["r"],
                    e["x"] + e["r"], e["y"] + e["r"],
                )
                self.canvas.itemconfig(
                    e["item"],
                    width=max(1, int(1 + 3 * e["life"])),
                    outline=blend(e["color"], GAME_BG, 1 - e["life"]),
                )
            elif e["type"] == "text":
                e["y"] -= 38 * dt
                self.canvas.coords(e["item"], e["x"], e["y"])
                self.canvas.itemconfig(
                    e["item"], fill=blend(e["color"], GAME_BG, 1 - e["life"])
                )
            else:
                e["x"] += e["vx"] * dt
                e["y"] += e["vy"] * dt
                e["vy"] += 380 * dt
                self.canvas.coords(
                    e["item"], e["x"] - 2, e["y"] - 2, e["x"] + 2, e["y"] + 2
                )
                self.canvas.itemconfig(
                    e["item"], fill=blend(e["color"], GAME_BG, 1 - e["life"])
                )
            alive.append(e)
        if len(alive) > 320:
            for e in alive[: len(alive) - 320]:
                self.canvas.delete(e["item"])
            alive = alive[-320:]
        self.effects = alive

        if self.flash_life > 0:
            self.flash_life = max(0.0, self.flash_life - dt * 2.2)
            if self.flash_life > 0:
                self.canvas.itemconfig(
                    self.flash,
                    state="normal",
                    outline=blend(self.flash_color, GAME_BG, 1 - self.flash_life),
                    width=max(1, int(6 * self.flash_life)),
                )
            else:
                self.canvas.itemconfig(self.flash, state="hidden")

    def draw(self):
        c = self.canvas
        s = self.sim
        b = self.brain

        c.coords(
            self.paddle, PADDLE_X, s.paddle_y,
            PADDLE_X + PADDLE_W, s.paddle_y + PADDLE_H,
        )
        c.coords(
            self.ball, s.ball_x - BALL_R, s.ball_y - BALL_R,
            s.ball_x + BALL_R, s.ball_y + BALL_R,
        )

        _, membrane = b.act(s.features(), 0.0)
        act = math.tanh(membrane)

        c.itemconfig(
            self.stat_items[0], text="%d" % b.trials
        )
        c.itemconfig(
            self.stat_items[1], text="%d" % s.hits
        )
        c.itemconfig(
            self.stat_items[2], text="%d / %d" % (b.best_hits, MAX_HITS)
        )
        c.itemconfig(
            self.stat_items[3], text="%d%%" % round(100 * b.perfect_rate())
        )
        c.itemconfig(
            self.stat_items[4], text="%.1f" % b.avg_hits
        )
        c.itemconfig(
            self.stat_items[5],
            text="%.2f" % (sum(b.std) / len(b.std) * b.explore),
        )

        if self.status_life > 0:
            self.status_life -= 1.0 / 60.0
            c.itemconfig(
                self.status_item,
                text=self.status,
                fill=blend(ACCENT, PANEL_BG, 0.55),
            )
        else:
            c.itemconfig(
                self.status_item,
                text="hits calm  |  misses mutate",
                fill=DIM,
            )

        cx, cy = self.dish_c
        for i, (line, txt) in enumerate(zip(self.syn_lines, self.syn_texts)):
            w = b.disp_w[i]
            width = 1 + min(7, int(abs(w) * 2.4))
            color = HIT if w > 0.05 else (MISS if w < -0.05 else DIM)
            c.itemconfig(line, width=width, fill=blend(color, DISH, 0.25))
            c.itemconfig(
                txt,
                text="%s %+.2f" % (self.syn_labels[i], w),
                fill=color,
            )

        t = min(1.0, abs(act) * 1.25)
        hot = blend(SOMA_CALM, SOMA_HOT, t)
        c.itemconfig(self.soma, fill=hot)
        c.itemconfig(
            self.soma_glow,
            outline=blend(SOMA_HOT, DISH, 1 - t),
            width=max(1, int(1 + 5 * t)),
        )
        c.itemconfig(
            self.soma_text,
            text="%+.2f" % act,
            fill=blend("#8fa6c8", "#eaffff", t),
        )

        if self.graph_dirty:
            self.draw_graph()
            self.graph_dirty = False

    def draw_graph(self):
        c = self.canvas
        b = self.brain
        x0, y0, x1, y1 = self.graph_box
        w = x1 - x0
        h = y1 - y0
        hist = b.history[-120:]
        best = b.best_history[-120:]
        n = len(hist)
        if n < 2:
            for item in (self.graph_raw, self.graph_ma, self.graph_best):
                c.itemconfig(item, state="hidden")
            return
        for item in (self.graph_raw, self.graph_ma, self.graph_best):
            c.itemconfig(item, state="normal")
        maxy = max(8, max(hist), max(best) if best else 0)

        def pt(i, v):
            x = x0 + (i / (n - 1)) * w
            y = y1 - (v / maxy) * h
            return x, y

        raw = []
        for i, v in enumerate(hist):
            raw.extend(pt(i, v))
        c.coords(self.graph_raw, *raw)

        ma = []
        k = 8
        for i in range(n):
            seg = hist[max(0, i - k + 1): i + 1]
            ma.extend(pt(i, sum(seg) / len(seg)))
        c.coords(self.graph_ma, *ma)

        bl = []
        for i, v in enumerate(best):
            bl.extend(pt(i, v))
        c.coords(self.graph_best, *bl)

    def tick(self):
        if not self.running:
            return
        now = time.perf_counter()
        frame = min(0.05, now - self.last)
        self.last = now
        if not self.paused:
            self.acc += frame * self.time_scale
            max_steps = max(1, int(self.time_scale * 8))
            steps = 0
            while self.acc >= SIM_DT and steps < max_steps:
                self.sim.step(SIM_DT)
                self.acc -= SIM_DT
                steps += 1
            self.handle_events()
            self.update_effects(frame)
        self.draw()
        self._after_id = self.root.after(16, self.tick)


def main():
    args = sys.argv[1:]
    if "--train" in args:
        n = 600
        try:
            n = int(args[args.index("--train") + 1])
        except Exception:
            pass
        seed = 1234
        if "--seed" in args:
            try:
                seed = int(args[args.index("--seed") + 1])
            except Exception:
                pass
        run_headless(n, seed)
        return

    import tkinter as tk

    root = tk.Tk()
    app = GameApp(root)
    if "--selftest" in args:
        root.after(2200, app.close)
    root.mainloop()


if __name__ == "__main__":
    main()
