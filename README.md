# Can a small JEPA work out a hidden rule? A tiny test, and a mistake I made first

I built a small game to check one thing: when a model predicts what happens next, did it work out the hidden rule, or would a simple shortcut do just as well?

**Short answer.** A small JEPA with one extra loss predicted the landing spot correctly in 96 to 100% of cases for the wind strengths it was trained on, also with doors in new positions. It failed on stronger wind. The same network trained directly on ball positions failed there too. When I then trained the JEPA on weak and very strong wind, it handled the wind in between, which it had never seen, in 87 to 92% of cases. A model that already knew only weak wind needed about a thousand games with stronger wind to catch up. Ten barely changed anything.

## Why I started

[ContextWorld](https://github.com/Anguo-star/ContextWorld) shows a model a short history with a hidden property and asks what happens next. On two of its tasks, returning an old frame from the history already scores 100% (Portal exit) and 99.6% (Gripper carry). I [reported it to the authors](https://github.com/Anguo-star/ContextWorld/issues/1). Then I tried to build a small game where shortcuts like that fail.

## My first game had a shortcut too

A ball goes through a doorway, invisible wind pushes it sideways, and on the way back it gets pushed the opposite way. I trained models on it, and only then asked two other AI models to review the design. Both found the same problem: the two pushes cancel out, so the answer is always the start position plus the known move between the crossings. You never need to know the wind. I threw those conclusions away.

## The second game

![The five frames of the game](game.png)

1. The ball stands next to a door.
2. It goes through, and the wind pushes it along the wall.
3. It is placed somewhere else in the same room.
4. It moves to the door.
5. It goes back through. Where does it land?

Comparing frames 1 and 2 gives the wind's strength and direction. With stronger wind, frame 2 alone already gives away the direction, but not the exact strength. Every test game comes as a pair: opposite wind, everything else identical except frame 2 and the answer. This time the review and the rules for reading the result came before the training.

## Results

Share of answers within 3 pixels of the true position (images are 224 pixels wide, the model sees them at 56). 256 pairs per column. Every full run is shown.

| | Same as training | New door positions | Stronger wind |
|---|---|---|---|
| Nearest training example, by image | 41.6 | 45.3 | 0.4 |
| Nearest training example, given exact positions | 59.6 | 61.3 | 0.8 |
| Best shortcut I know without frame 1, tuned on the test | 56.8 | 52.7 | 53.9 |
| Plain JEPA, 1 run | 0.2 | 0.4 | 0.2 |
| JEPA + frame-difference loss, 3 runs | 98.4 / 96.5 / 98.4 | 99.6 / 96.9 / 99.2 | 31.6 / 25.6 / 22.5 |
| Same network trained on ball positions, 2 runs | 100 / 100 | 100 / 100 | 41.6 / 36.9 |

Training wind moves the ball 6 to 18 pixels, "stronger wind" 20 to 34.

## What I take from it

- **The model with the extra loss did far better than the plain JEPA,** which got close to 0%. I don't know for sure why the plain one failed. My guess is that the scene never changes within a game, so predicting it is easy and the ball doesn't matter much for the loss. The extra loss asks the model to describe what changed between neighbouring frames. The idea comes from [MotionJEPA](https://arxiv.org/html/2609.23881), but this is my own simplified version. In a short trial, another extra loss (guess the action) reached 45% on validation games and this one 99.8%.
- **Inside the training range the model does use the history.** When the true push grows by 1 pixel, its guess grows by 0.99 to 1.00. None of the shortcuts I tested scored above 62%. That shows the behaviour, not how the network does it inside. It may simply be doing the right arithmetic for the range it knows.
- **Outside the range it stalls.** On stronger wind it guesses about 20 to 21 pixels on average when the truth is about 27, and the guess barely grows with the real wind. The network that was told ball positions has the same problem, so in this game it isn't specific to JEPA. Part of the drop comes from the ball landing further from the door than in training, but not all of it: when both landing spots were in the familiar range, the three JEPA runs still got only 39 to 52%.
- **Easy scoring hides this.** If the model only has to pick the right future out of two, the JEPA with the extra loss scores 95 to 98% on stronger wind.

The model never gets absolute ball positions, but it does get the size and direction of the move in frame 4 as an input.

A JEPA predicts features, not positions. To read its answer I draw the ball at many points of the scene, encode each picture, and take the point whose features are closest to the prediction. On real final frames this finds the ball 97 to 100% of the time.

## A follow-up: can it fill a gap?

In the game above the model knew only weak wind and stalled on anything stronger. So I trained it on both ends, weak wind (6 to 18 pixels) and very strong wind (36 to 48), and tested it on the wind in between (20 to 34), which it never saw.

![Guessed wind strength against the true one](gap.png)

Everything except the wind strength is identical between the training sets. The doors sit closer to the middle here so that the strongest wind keeps the ball on the board, and I retrained the weak-wind model on the same doors. The rules for reading the result were again written before the training.

| Trained on | Weak, 6 to 18 | **In between, 20 to 34** | Very strong, 36 to 48 |
|---|---|---|---|
| JEPA + frame-difference loss, weak only, 3 runs | 98.6 / 97.5 / 98.6 | 24.2 / 25.8 / 24.8 | 0 / 0 / 0 |
| **JEPA + frame-difference loss, both ends, 3 runs** | 99.0 / 98.8 / 99.4 | **91.2 / 87.3 / 92.4** | 99.6 / 99.4 / 99.2 |
| JEPA + frame-difference loss, all strengths, 1 run | 99.2 | 99.6 | 98.6 |
| Network trained on ball positions, weak only, 1 run | 100 | 44.0 | 0 |
| Network trained on ball positions, both ends, 1 run | 100 | 100 | 100 |

- **It fills the gap.** It doesn't jump to the nearest strength it knows, which would score 17%. The best shortcut I know without frame 1, tuned on the test, gets 61%. In every 2-pixel band its median guess stays within half a pixel of the true strength.
- **The gap still costs something.** In the middle of it (24 to 30 pixels) the JEPA scores 81 to 86%. The one run trained on all strengths gets 100% there.
- **This isn't special to JEPA.** The network trained on ball positions fills the same gap with no errors at all.
- **It isn't surprising either.** Networks are usually better between their training examples than outside them, and in exact coordinates this rule is linear. For me it mostly explains the earlier failure: the model could use the wind, it just hadn't seen enough of its range.

I tried one gap of one width. I didn't test wind above 48 pixels.

## How many examples does it need, and which ones?

In practice you usually have a trained model and a few examples of the rare case. So I took one JEPA that knew only weak wind (6 to 18) and trained copies of it a little longer (1,500 steps on top of its 8,000). A quarter of every batch was new games with stronger wind, repeated many times, and the rest was weak wind so it wouldn't forget. The forecast and the rules for reading the result were written before each run.

**How many.** The new games are spread evenly over 20 to 34 pixels.

![Share of correct answers against the number of new games](count.png)

| New games | Correct on 20 to 34, 3 repeats | Best shortcut without frame 1 that uses only these games |
|---|---|---|
| 0 | 19.7 (1 run) | |
| 10 | 23.1 / 25.0 / 23.1 | 41 |
| 30 | 33.4 / 32.4 / 27.7 | 46 |
| 100 | 49.2 / 54.5 / 49.8 | 51 |
| 300 | 74.0 / 79.1 / 76.2 | 51 |
| **1,000** | **93.0 / 94.1 / 94.0** | 52 |
| 16,384 | 98.4 (1 run) | |

- **A thousand games were enough, 300 were not** (my bar was 80%). The forecast said 300.
- **Up to 100 games the model doesn't beat a simple shortcut.** The games do contain something useful, but this way of training doesn't get it out.
- **It didn't forget weak wind.** That stayed at 99 to 100% everywhere.
- **The mistakes sit at the top of the range.** With 300 games the guesses are right up to about 27 pixels, and 31 to 33 gets guessed as about 29.
- **It still doesn't go past what it was shown.** On 36 to 48 pixels it scores 5 to 7% after a thousand games.

**Which ones.** The mistakes at the top made me wonder if the same 300 games would be better spent there. Between the four sets below only the wind strength differs. This was a separate session with a newly trained starting model, which scored 23.8% on 20 to 34.

![Share of correct answers by wind strength for three ways to choose 300 games](which.png)

| 300 new games with strength | Correct on 20 to 34, 3 repeats | Jumping to the nearest strength it knows |
|---|---|---|
| Spread, 20 to 34 | 75.4 / 80.3 / 78.1 | 100 |
| Upper half, 27 to 34 | 81.8 / 87.3 / 86.7 | 78 |
| Edge only, 30 to 34 | 82.6 / 87.3 / 86.9 | 60 |
| Beyond the edge, 36 to 48 | 45.9 / 42.4 / 44.1 | 17 |

- **The edge looks a bit better, but it missed my bar.** Repeat by repeat it gained 7.2, 7.0 and 8.8 points. I had asked for a median of at least 8, so by my own rule this counts as no clear difference. The upper half gives almost the same gain.
- **The gain is all at the top.** On 30 to 34 the edge set gets 81% against 47% for the spread one (medians), and it loses a few points below that.
- **It fills the gap again.** The edge set has nothing between 18 and 30, and on 24 to 30 the model still gets 78 to 86%.
- **Going past the range is worse.** Games with 36 to 48 pixels help much less than games from the range I test on, and the model starts to overshoot.

I can't say why the edge helps. Stronger wind also puts the ball in new places, and almost the whole gain is in those places, so it may be learning the places and not the strength. A thousand is an upper limit for this one way of training: I didn't try anything between 300 and 1,000, or other recipes. All repeats within each experiment start from the same base model.

## Limits

One toy game, small networks, one set of hyperparameters, a free Colab GPU. Only one run of the plain JEPA. In the first experiment a last run, a plain JEPA with the same colours in every game, was cut off before the test. On 24 validation pairs it was at 0% too, but there my way of reading the answer found the ball in only 79% of real final frames, so I don't count that run. None of this says anything about large JEPA models.

## Run it

```
pip install torch numpy
python wind.py --baselines   # simple baselines and shortcut formulas, no training
python wind.py --quick       # checks that the script runs, about a minute on a CPU
python wind.py               # full run, 2 to 3 hours on a free Colab T4
python gap.py                # the follow-up, about 3 hours; also takes --baselines and --quick
python examples.py count     # how many examples, about 2 hours; also takes --baselines and --quick
python examples.py which     # which examples, about 1.5 hours; same options
```

If a full run is interrupted, start it again in the same folder and it skips the models it has finished. `examples.py` needs `gap.py` next to it. All numbers from my run are in `results/`. The code counts frames from 0, the text above from 1.

I built this with AI assistants, which wrote the code and reviewed the design.
