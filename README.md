# Dish Brain Pong

A tiny Pong game where **nobody controls the paddle** — a single
learning neuron in a virtual petri dish teaches itself to play.

You don't write any strategy. You just watch: at first it misses almost
everything, then after a few hundred tries it starts returning the ball,
and eventually it plays *perfect rallies* over and over.

Everything lives in **one Python file** (`dish_pong.py`) and uses only
Python's built-in libraries — there is nothing extra to install.

---

## Quick start

### What you need

- **Python 3.10 or newer** — that's it. No `pip install`, no accounts.
- A keyboard (for pause / speed / quit).

Check your version by opening a terminal (PowerShell on Windows,
Terminal on Mac/Linux) and typing:

```powershell
python --version
```

### Run the game

```powershell
git clone https://github.com/DarkLight01/dish-brain-pong.git
cd dish-brain-pong
python dish_pong.py
```

A window opens and the brain starts learning immediately.
Press **5** or **6** to speed time up. Give it a minute at high speed and
watch the numbers on the right-hand panel climb.

> **No Git?** On the GitHub page, click the green **Code** button →
> **Download ZIP**, unzip it, open a terminal in the unzipped folder, and
> run `python dish_pong.py`.

> **Windows tip:** if `python` doesn't work, try the `py` launcher instead:
> `py dish_pong.py`

---

## How to play (watch, mostly)

You don't control the paddle — that's the point. Your keys control *time*:

| Key | What it does |
| --- | --- |
| `1` `2` `3` `4` `5` `6` | Speed: 1x, 2x, 4x, 8x, 16x, 32x (starts at 8x) |
| `Space` | Pause / resume |
| `R` | Throw this brain away and grow a fresh one |
| `M` | Mute / unmute |
| `Esc` | Quit |

**Try this:** press `6` (32x) and wait about 30 seconds. The `avg rally`
number will climb from near 0 to almost 16, and `perfect %` will shoot up.

---

## Reading the panel

| Stat | Meaning |
| --- | --- |
| `trial` | How many balls have been served so far |
| `hits / ball` | Hits in the rally happening right now |
| `best rally` | Best rally ever. It shows `x / 16` because **16 is the max** — reaching 16 hits ends the rally as a *perfect rally*, so it can never display more than 16 |
| `perfect %` | Share of recent rallies that hit the perfect 16. **This is the real progress bar** — it climbs from 0% to 80–98% |
| `avg rally` | Running average rally length. Headed for 16.0 when the brain has mastered the game |
| `noise` | How much the brain is still experimenting. High while learning, drops close to 0 once it settles on a solution |

So if `best rally` sits at `16 / 16` forever, that's not a bug — it's the
ceiling. Watch `perfect %` and `avg rally`: those keep improving.

---

## Train without the window

Prefer numbers over animation? Run headless in the console:

```powershell
python dish_pong.py --train 600
```

Example output:

```text
trial   50 | avg  1.38 | best  6/16 | perfect   0% | gen   3
trial  400 | avg 15.54 | best 16/16 | perfect  64% | gen  12
done 400 trials in 2.2s | avg 15.54 | best 16/16 | perfect 64% | weights ...
```

Options:

| Command | Meaning |
| --- | --- |
| `--train 600` | Run 600 trials, print progress every 50 |
| `--seed 42` | Pick a different starting brain (same seed = same run, handy for experiments) |

---

## How does it learn? (the simple version)

Think of it like evolution in a dish:

1. **The brain has 5 senses** ("synapses"): where the ball is relative to
   the paddle, how fast the ball moves vertically, how far away it is,
   an anticipation term, and a constant bias. It turns those into one
   number: move up or down, and how hard.

2. **It guesses.** Every so often the dish tries a small group
   (*population*) of candidate wirings — 8 guesses, each played for
   4 balls. Candidate #1 is always the best wiring found so far.

3. **Good guesses calm the cell; bad ones add noise.** Hits keep the
   wiring that made them. Misses mean "that guess was bad", so the dish
   mixes up something new to try next.

4. **The best guesses get mixed together.** The top 3 wirings are averaged
   into one improved brain ("consolidation"). Repeat.

5. **It calms down when it gets good.** Once a wiring is nearly perfect
   across *all* kinds of serves, the dish stops experimenting wildly and
   plays close to its best solution. That's why the average rally settles
   near 16 instead of bouncing around 12 forever.

That's the whole trick — no neural-network libraries, no datasets, just
try → measure → keep the good parts → repeat. This style of learning is
called **evolutionary / neuroevolution**: instead of teaching the brain
with calculus, you breed better brains over generations.

### A note on "stuck at 16"

A rally ends at 16 hits (a perfect rally), and the ball is already at its
top speed well before that — so 16 is effectively a solved game. If you'd
rather have endless rallies, raise `MAX_HITS` near the top of
`dish_pong.py` (try `40`).

---

## Things to try changing

Open `dish_pong.py` in any text editor. These knobs are near the top:

| Setting | Try this | Effect |
| --- | --- | --- |
| `MAX_HITS = 16` | `40` | Longer rallies before a "perfect" |
| `BALL_SPEED = 500.0` | `350` / `650` | Slower / faster ball overall |
| `PADDLE_H = 84` | `60` / `110` | Smaller / bigger paddle (harder / easier) |
| `TRAIN_LAUNCHES = [...]` | Add more angles/heights | Brain must handle more serve types |
| `BALL_RAMP = 1.06` | `1.01` / `1.12` | Ball speeds up slower / faster after each hit |

Press `R` in the game after changing anything to start a fresh brain
with the new settings.

---

## Project structure

```text
dish-brain-pong/
├── dish_pong.py   <- the entire game + brain (one file, stdlib only)
├── README.md      <- you are here
└── LICENSE        <- MIT
```

Inside `dish_pong.py`:

- `Brain` — the neuron: its 5 weights, the candidate guesses, and the
  "keep the best, mix the top 3, calm down over time" learning loop.
- `Sim` — the physics: ball movement, wall bounces, paddle hits, misses.
- `GameApp` — the window, panel, graph, sounds, and keyboard controls.

---

## Troubleshooting

**`python` is not recognized / opens the Microsoft Store**
Install Python from [python.org](https://www.python.org/downloads/) and
tick **"Add python.exe to PATH"** during setup. On Windows you can also
use `py dish_pong.py`.

**The window flashes and closes immediately**
You are probably running an old Python. `python --version` and upgrade
to 3.10+. Running from a terminal (instead of double-clicking) will also
show you the error message.

**It's learning too slowly / too fast**
Press `1`–`6` in the game. `6` is 32x speed. `Space` pauses.

**No sound**
Sound is a small extra: it uses Windows' built-in sound player, so on
Mac/Linux the game simply plays silently. Press `M` if it's too noisy.

**`ModuleNotFoundError: tkinter` (Linux)**
Tkinter ships with Python on Windows/Mac, but some Linux installs need it
separately, e.g. `sudo apt install python3-tk`, then run it again.

**The brain seems "stuck"**
Two things to check: `best rally` is *supposed* to max out at 16 — watch
`perfect %` instead. And every brain is born random, so press `R` for a
fresh start; most brains master the game within ~400 trials.

---

## License

MIT — see [LICENSE](LICENSE). Use it, remix it, learn from it.

Made with plain Python. Happy experimenting!
