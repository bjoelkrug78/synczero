# How many islands help, and how long may they work alone? (measured, v0.9)

`tests/islands_scale.cpp` (build target `islands_scale`): a small float32 model (d 64, 2 layers, 182,720 weights), text cut into disjoint slices (one per island), rounds of "pull the shared weights, train H local steps, send the change"; the K changes are averaged and applied by the outer step (Nesterov, lr 1.0, momentum 0.5). K islands working at once take the time of ONE island, so the table compares the loss (held-out, nats per byte) after the same wall-clock time. "ideal" = one island with a K times larger batch (the same tokens, no averaging of separately trained copies). One seed, one small model: a direction, not a law.

**More islands (H = 20 local steps per round, 20 rounds):** 1 island 2.860; 4 islands 2.631; 16 islands 2.403; 64 islands 2.369 (ideal: 2.685 / 2.283 / 2.054 for batch 16 / 64 / 256). Up to about 16 islands every doubling helps; from 16 to 64 almost nothing at these settings. A larger outer learning rate does not fix it (lr 3 diverges, momentum 0.9 is slightly worse).

**Longer blocks (16 islands, 400 local steps each in all):**

| local steps per round | rounds | 16 islands | ideal (batch 64) |
|---|---|---|---|
| 5 | 80 | 2.349 | 2.371 |
| 20 | 20 | 2.403 | 2.283 |
| 60 | 7 | 2.514 | 2.219 |
| 100 | 4 | 2.499 | 2.155 |
| 200 | 2 | 2.564 | 2.266 |

Merging often (every 5 steps) is as good as one machine with a 16x batch; the price of working alone for longer grows up to about 60 to 100 steps and then levels off. Every setting is far better than one island (2.860). So blocks of minutes to hours still merge usefully; they are less efficient per token than frequent merging.
