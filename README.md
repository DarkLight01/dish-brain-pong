# Dish Brain Pong

A Pong game where a single learning neuron controls the paddle. You do not
play it. You run it and watch the paddle get better: it misses almost
everything at first, returns most balls after a few hundred trials, and
eventually reaches the 16 hit cap in most rallies.

The whole project is one file, `dish_pong.py`, using only the Python
standard library.

## Run it

You need Python 3.10 or newer. There is nothing to install with pip.

```powershell
git clone https://github.com/DarkLight01/dish-brain-pong.git
cd dish-brain-pong
python dish_pong.py
```

No Git? Use the green Code button on GitHub and pick Download ZIP, unzip
the folder, then run `python dish_pong.py` from a terminal in that folder.
On Windows, `py dish_pong.py` also works if `python` does not.

The window opens with the brain already learning. Press `6` to run at
32x speed and watch the panel on the right.

## Controls

You control time, not the paddle.

| Key | Effect |
| --- | --- |
| `1` to `6` | Speed: 1x, 2x, 4x, 8x, 16x, 32x |
| `Space` | Pause or resume |
| `R` | New random brain |
| `M` | Mute or unmute |
| `Esc` | Quit |

Panel stats:

- `trial`: balls served so far.
- `hits / ball`: hits in the current rally.
- `best rally`: best rally ever, shown as `x / 16`. A rally ends at
  16 hits, so this number cannot go higher. It is a cap, not a measure
  of progress.
- `perfect %`: share of the last 120 rallies that reached 16 hits.
  This is the number to watch. It normally climbs from 0% to somewhere
  in the 80 to 98% range.
- `avg rally`: running average rally length. It approaches 16 once the
  brain has solved the game.
- `noise`: average spread of the candidate wirings, multiplied by the
  current exploration amount. It starts high and drops near zero.

## Training in the console

```powershell
python dish_pong.py --train 600
python dish_pong.py --train 600 --seed 42
```

`--train N` runs N trials without a window and prints progress every
50 trials. `--seed` sets the random starting brain, which makes runs
repeatable.

## How learning works

The neuron has 5 inputs and 5 weights. Each round of testing
(a "generation") tries 8 candidate wirings. Each candidate plays
4 balls, one for each of the 4 fixed serve types in `TRAIN_LAUNCHES`.
Candidate 1 is always the best wiring found so far; the other 7 are
random variations around the current average wiring.

After each generation the top 3 candidates are averaged together to
form the new average wiring. Bad candidates are dropped. This repeats
for as long as the game runs.

One detail matters: exploration shrinks only when the best wiring is
already close to a perfect score across all 4 serve types. A wiring
that handles just one serve type scores around 4, so it does not
trigger the shrink. It keeps searching instead of locking onto a
specialist solution early.

## The math

`clip(u, a, b)` below means: clamp `u` so it stays between `a` and `b`.

### What the neuron sees

Let $y_p$ be the paddle centre height, $x_p$ the paddle centre x
position, and $(x_b, y_b)$, $(v_x, v_y)$ the ball position and velocity.
The inputs are:

$$
d_y = \frac{y_b - y_p}{300}, \qquad
\hat{v}_y = \frac{v_y}{500}, \qquad
d_x = \frac{x_b - x_p}{680}
$$

$$
\mathbf{x} =
\big[
\operatorname{clip}(d_y, -1, 1),\
\operatorname{clip}(\hat{v}_y, -1, 1),\
\operatorname{clip}(d_x, 0, 1),\
\operatorname{clip}(\hat{v}_y d_x, -1, 1),\
1
\big]
$$

The fourth term, $\hat{v}_y d_x$, is an anticipation term: vertical speed
scaled by distance. The constant 1 is the bias input.

### How the neuron moves the paddle

The neuron is leaky, meaning its internal state $v$ fades over time
instead of remembering forever:

$$
z = \mathbf{w} \cdot \mathbf{x} = \sum_{j=1}^{5} w_j x_j
$$

$$
v_t = \lambda v_{t-1} + (1 - \lambda) z,
\qquad
\lambda = e^{-dt/\tau}, \quad \tau = 0.06\text{ s}, \quad dt = \tfrac{1}{120}\text{ s}
$$

$$
a_t = \tanh(v_t) \in (-1, 1)
$$

At the default step, $\lambda = e^{-1/7.2} \approx 0.87$, so about 87% of
the previous state carries into each step. The paddle then moves by

$$
y_{\text{top}} \leftarrow y_{\text{top}} + a_t \cdot 430 \cdot dt
$$

and is clamped so it stays on screen.

### How the ball bounces

Serve speed is 500. On each paddle hit the speed grows by 6%, capped
at 1000. Where the ball hits the paddle sets the bounce angle. With
$o$ the hit offset from the paddle centre, normalised by the half
paddle height of 42:

$$
o = \operatorname{clip}\left(\frac{y_b - y_p}{42}, -1, 1\right),
\qquad
\phi = 0.85\,o
$$

$$
s' = \min\left(1000,\ 1.06 \sqrt{v_x^2 + v_y^2}\right),
\qquad
v_x' = s' \cos\phi, \qquad
v_y' = s' \sin\phi
$$

A centre hit ($o = 0$) sends the ball straight back. An edge hit
($o = \pm 1$) sends it off at about $0.85$ radians, roughly 49 degrees.

Speed after $n$ hits in a rally is $s_n = \min(1000, 500 \cdot 1.06^n)$,
which reaches the 1000 cap at around hit 12.

### Scoring a candidate

Each ball scores its hit count, plus a small bonus for a close miss.
If $g$ is the vertical distance between ball and paddle centre when
the ball reaches the paddle plane:

$$
f = \text{hits} + 0.7 \max\left(0,\ 1 - \frac{g}{600}\right)
$$

A candidate's score $S$ is the mean of $f$ over its 4 serves. The best
possible score is $16 + 0.7 = 16.7$.

New candidates are sampled from the current mean wiring $\mu$ with
spread $\sigma_j$ per weight, scaled by the exploration amount:

$$
w_j = \mu_j + \sigma_j \cdot \text{explore} \cdot \varepsilon_j,
\qquad \varepsilon_j \sim \mathcal{N}(0, 1)
$$

After scoring, the new mean wiring is the average of the top 3
candidates, and the spread is updated from how much those top 3
disagree with each other:

$$
\mu_j^{\text{new}} = \frac{1}{3} \sum_{k=1}^{3} w_j^{(k)},
\qquad
\sigma_j \leftarrow \operatorname{clip}\left(
0.8\,\sigma_j + 0.2\,\operatorname{sd}_j + 0.02,\ \text{floor},\ 1.2
\right)
$$

### Cooling down exploration

Let $S_{\text{best}}$ be the best candidate score seen so far. Mastery
$m$ measures how close it is to perfect:

$$
m = \operatorname{clip}\left(\frac{S_{\text{best}} - 14}{16.7 - 14},\ 0,\ 1\right)
$$

$$
\text{explore} = 1 - 0.97m,
\qquad
\text{floor} = 0.04 + 0.56(1 - m)
$$

So at $m = 0$ exploration stays at 1.0 with a wide spread floor of
0.60, and at $m = 1$ it drops to 0.03 with a floor of 0.04. The brain
only starts settling down once it can already play nearly every serve.

### The two averages on the panel

The average rally is an exponential moving average with factor 0.06:

$$
A_t = A_{t-1} + 0.06\,(\text{hits}_t - A_{t-1})
$$

And the perfect rate over the last 120 trials is:

$$
\text{perfect \%} = 100 \cdot \frac{\#\{\text{hits} \ge 16\}}{\min(\text{trials}, 120)}
$$

## Settings worth changing

These constants sit near the top of `dish_pong.py`. Press `R` in the
game after editing so the brain restarts with the new values.

- `MAX_HITS = 16`: raise it (try 40) if you want longer rallies instead
  of a perfect rally ending the trial.
- `BALL_SPEED = 500.0`: lower for a slower game, raise for a faster one.
- `PADDLE_H = 84`: smaller is harder, larger is easier.
- `TRAIN_LAUNCHES`: add entries to make the brain handle more serve
  angles and heights.
- `BALL_RAMP = 1.06`: how much the ball speeds up after each hit.

## License

MIT. See [LICENSE](LICENSE).
