# Report updates (paste into the LaTeX source)

Each block names the section it replaces and gives LaTeX ready to paste. New numbers
come from `results/runs/main_ppo_fair2_s*.json` (5 seeds) and
`results/runs/big_ppo_mask_s*.json` (3 seeds), all 600k steps, same 100 test days.

---

## Part 1: new results

### Abstract — replace the sentences from "Scaling to a twenty-by-twenty city..." to the GitHub link

```latex
Scaling to a twenty-by-twenty city with 20 stations is harder: plain PPO is
$1.55 \pm 0.11$ minutes behind max coverage even after 1.5 million training steps.
Ruling out stations that another free ambulance already holds (an action mask)
brings PPO to $10.48 \pm 0.04$ minutes after only 600k steps, within
$0.29 \pm 0.10$ minutes of max coverage and level with return home
($-0.04 \pm 0.14$ minutes). A fairness
reward that weights each zone equally speeds up the quietest zone by 2.6 minutes
but does not shrink the gap between the slowest and fastest zones.
```

### Section I-C, Contributions — replace items 4 and 5, add item 6

```latex
\item \textbf{Reward shaping analysis (RQ3, RQ4).} The coverage bonus brings PPO
level with max coverage. A zone-weighted fairness reward moves service toward
low-demand zones (zone 15: $10.63 \rightarrow 7.99$~min) but leaves the zone gap
unchanged, because the agent protects one quiet corner and gives up the other.
\item \textbf{Demand-shift analysis.} Under unexpected surges in the quietest zone,
return home and the fairness-weighted PPO protect that zone best; max coverage
and the other learned policies leave it uncovered.
\item \textbf{Action masking for scale (RQ5).} On the $20\times20$ city, masking
stations already held by another free ambulance turns PPO from worse than every
baseline into a policy within $0.29$~min of max coverage, using fewer than half
the training steps.
```

### Section III-C, add a new subsection after C.4

```latex
\subsubsection{Action Masking}
With 20 stations, many actions are clearly useless: sending an ambulance to a
station another free ambulance already holds or is driving to adds no coverage.
Max coverage never picks such a station (0\% of 1,099 decisions on validation
days). With the \texttt{--mask-occupied} option, these stations are removed from
the choice: their logits are set to $-10^{9}$ while acting, during the PPO update,
and at evaluation. On the big city this removes about 7 of 20 stations per
decision. We did not mask by distance: max coverage sends the ambulance to one of
its 5 nearest stations only 36\% of the time, so a distance mask would block the
moves that make max coverage strong. Masking is implemented for PPO only.
```

### Section III-D, Coverage and Fairness Rewards — replace the fairness formula and the sentence after it

```latex
The fairness-weighted reward multiplies each call's cost by a zone weight:
\[
r_{\text{fair}} = -\sum_i \bigl((1-w) + w\,\phi_{z_i}\bigr)
\bigl(t_i + 10\cdot\mathbb{1}[t_i > 8]\bigr),
\]
where $\phi_z = 1/(N_z \cdot \text{share}_z)$ is the inverse of zone $z$'s call
share. At $w = 1$, every zone counts the same regardless of call volume, so the
agent minimizes the \emph{average of zone means}. This is not the same as
minimizing the zone gap. Our first version (v1) weighted only $t_i$ and left the
late penalty, about a third of the cost, unweighted; version 2 weights both. We
try $w \in \{0.3, 0.5, 1.0\}$ with v1 and $w = 1$ with v2.
```

### Table 2 (main city) — add this row after "PPO fair w=0.5"

```latex
PPO fair v2 ($w=1$) & $8.60 \pm 0.05$ & 15.71 & 57.8 & 5.78 & $+0.38 \pm 0.10$ \\
```

Rename the existing "PPO + fairness" row to "PPO fair v1 ($w=1$)".

**Layout:** the "vs. max" column runs past the column edge in the current PDF (it shows
"+1.04 ± 0."). Use `\begin{table*}` so the table spans both columns, or wrap the
`tabular` in `\resizebox{\columnwidth}{!}{...}`.

### Table 3 (big city) — add a row and update the caption

```latex
PPO, masked (600k) & $10.48 \pm 0.04$ & 19.00 & 43.8 & 8.55 & $+0.29 \pm 0.10$ \\
```

Caption: `PPO (600k): 3 seeds. PPO (1.5M): 5 seeds. PPO, masked: occupied stations
ruled out, 3 seeds, 600k steps.`

### Table 4 (shifted conditions) — rename the old fairness row and add the new one

```latex
PPO+fairness v1 & 8.39 / 10.12 & 8.70 / 10.57 & 8.55 / 10.69 \\
PPO+fairness v2 & 8.60 / \textbf{7.99} & 8.77 / 8.33 & 8.71 / \textbf{8.69} \\
```

Move the bold from return home's "Normal" (8.59) and "5× evening" (9.00) cells to the
v2 cells above; return home stays bold for "2× all day" (7.98).

### Section V-C, Big City — replace the paragraph

```latex
Table~3 and Fig.~4 show the big-city results. Plain PPO is worse than every
baseline. After 600k steps it reaches $12.35 \pm 0.26$~min, barely better than
choosing a station at random (12.72~min) and worse than choosing at random among
unoccupied stations (11.40~min). Training to 1.5M steps improves this to
$11.74 \pm 0.06$~min, still $1.55 \pm 0.11$~min behind max coverage. The problem
is the 20-way choice, not the training length. With occupied stations masked
(Section~III-C), PPO reaches $10.48 \pm 0.04$~min after 600k steps: tied with
return home (paired difference $-0.04 \pm 0.14$~min), faster than nearest
station (11.42), and $0.29 \pm 0.10$~min behind
max coverage. It is also fairer than max coverage (zone gap 8.55 vs.\ 9.95~min;
slowest zone 16.90 vs.\ 17.39~min). The 1.5M-step run was not masked, so its
figures (Fig.~5) show the unmasked policy.
```

### Section V-D, Shifted Conditions — add after "...about 1 minute worse than the learned methods under normal conditions."

```latex
The fairness-weighted PPO (v2) is the exception among learned methods. Because it
values the quietest zone highly, it keeps zone~15 covered: 7.99~min under normal
demand, 8.33~min during the all-day doubling and 8.69~min during the evening
surge, beating return home in the evening scenario (9.00~min) while being
0.7~min faster city-wide (8.71 vs.\ 9.39~min).
```

### Section V-E, Fairness Ablation — add at the end

```latex
Fairness v1 weighted only response time, leaving the unweighted late penalty, about
a third of the cost. Fairness v2 weights both terms. It cuts the
quietest zone's mean from 10.63 (plain PPO) to 7.99~min and improves the other
low-demand zones (zone 11: 9.39 $\rightarrow$ 8.45; zone 14: 7.63 $\rightarrow$
6.82, both vs.\ max coverage), at a city-wide cost of $+0.23$~min over plain PPO.
The zone gap is unchanged (5.78~min) because the slowest zone is zone~0, the
opposite corner, at 12.53~min, the same as max coverage (12.54). With five
ambulances, the policy protects one quiet corner and gives up the other. Return
home shows that both corners can be served well (zone~0: 6.99, zone~15:
8.59~min) because two home stations sit inside them. On the measure the reward
targets, the average of zone means, max coverage (8.55~min) still beats fairness
v2 (8.73~min), so PPO did not find the best policy for its own objective.
```

### Section VI-A — replace Finding 1's last sentence, Finding 4, Finding 5 and the structural finding

Finding 1, last sentence:

```latex
On the big city, plain PPO stays $1.55 \pm 0.11$~min behind max coverage even at
1.5M steps, but with occupied stations masked it comes within $0.29 \pm 0.10$~min
after 600k steps.
```

Finding 4:

```latex
\textbf{Finding 4 (RQ4): The fairness reward helps quiet zones but does not
shrink the zone gap.} On validation days the zone gap is noisy: the 10 days hold
508 calls, and zones 0, 11, 14 and 15 receive only 17--19 each, so neither
$w = 0.3$ nor $w = 0.5$ passed our pre-registered selection rule. On the 100 test
days (at least 145 calls per zone) the picture is clearer. Fairness v2 makes the
quietest zone 2.6~min faster but leaves the slowest zone (zone~0) unchanged,
because the policy covers one quiet corner instead of both. The zone gap
measures the two extreme zones, and the reward targets the average over zones,
so the two can disagree. The speed--fairness tradeoff in Fig.~6 is real, and our
reward moved along it without reaching a policy that serves every zone well.
```

Finding 5:

```latex
\textbf{Finding 5 (RQ5): PPO scales once the action space is pruned.} Without
help, PPO on the $20\times20$ city is worse than every baseline, even at 1.5M
steps, and its 600k-step result is barely better than random choice. Masking
stations that another free ambulance already holds removes about a third of the
actions without blocking any move max coverage would make, and brings PPO within
$0.29 \pm 0.10$~min of max coverage in 600k steps. As with the station features,
what the agent sees and can choose mattered more than the amount of training.
```

Structural finding:

```latex
\textbf{Structural finding: Keeping a unit in quiet zones protects against
surges.} Return home handles the all-day surge in zone~15 best (7.98~min) because
station~7 sits inside that zone and one ambulance always returns there. Max
coverage and plain PPO learn to ignore station~7 under normal conditions and pay
for it when demand spikes. The fairness-weighted PPO (v2) learns to cover zone~15
on its own: it beats return home there during the evening surge (8.69 vs.\
9.00~min) and is 0.7~min faster city-wide.
```

### Section VI-B, Limitations — replace "Big city training budget" and add one sentence to "Fairness metric"

```latex
\emph{Big city.} The masked policy is still $0.29 \pm 0.10$~min behind max
coverage and was trained with 3 seeds for 600k steps; we did not combine masking
with longer training or the coverage bonus. Masking is implemented for PPO only.
```

Add to "Fairness metric":

```latex
Our fairness reward targets the average of zone means, not the gap; a reward that
penalizes the slowest zone directly (or a constraint on it) would match the
metric better.
```

### Section VIII, Conclusion — replace the last two sentences

```latex
Per-station features from Maxwell et al.~[1] are the most important component
on the main city, and on the larger city masking occupied stations turns PPO from
worse than every baseline into a policy within 0.3~minutes of max coverage. A
zone-weighted fairness reward protects quiet zones, including under unexpected
surges, but does not reduce the gap between the slowest and fastest zones.
```

### Table 6 (hyperparameters) — add rows

```latex
Fairness reward version & v2 (late penalty weighted) & v1 weighted time only; v2 added so the whole cost is zone-weighted \\
Big-city action mask & occupied stations & Max coverage never picks one; distance-based mask rejected (max coverage picks within 5 nearest only 36\%) \\
```

---

## Part 2: errors in the current draft, unrelated to the new runs

These don't match the code or the data.

1. **Calls per day (III-A.7):** "≈115 calls on the main city" should be **≈48 calls**
   (2.0 calls/h × 24; the 100 test days hold 4,762 calls).
2. **Network size (III-C.2, III-C.3):** the code uses **128** hidden units, not 256
   (`hidden=128` in `dqn.py`, `ppo.py`, `deep_common.mlp`).
3. **Tabular state (III-C.1):** it does not use statuses or time-until-free. Replace with:
   "The state is the station nearest to the ambulance being moved, plus, for every other
   ambulance, the station it holds or is driving to, or `busy`. Time of day is left out
   because the tiny city's rates are constant."
4. **Observation (III-A.3):** each ambulance contributes its current position **and**
   its destination, not "position or destination".
5. **Low-call zones (Finding 4):** the zones with only 17–19 validation calls are
   **0, 11, 14 and 15**. Zone 10 has 23. Part 1's Finding 4 already uses the right zones.
6. **Fig. 1 caption:** the bands are **min–max over seeds** (see the plot title and
   `analyze.py`), not ±1 standard error.
7. **Fig. 3b caption:** it shows the **share of freed ambulances sent to each station**,
   by hour, not "fraction of time each station holds an idle ambulance".
8. **Fig. 4 caption:** the colours are swapped. In the legend, 600k is blue and 1.5M is orange.
9. **Figs. 7 and 8:** the images don't match their captions. Fig. 7 shows the tiny-city
   DQN/PPO validation curves, not tabular Q. Fig. 8 shows the tabular Q learning curve on
   **training** days with exploration, not a step-size comparison. The text in V-A that cites
   "Fig. 7" for tabular Q should cite the tabular curve and say it is on training days.
10. **Main city, V-B:** "All learned methods beat return-home and nearest-station by
    roughly 1 minute" overstates it. DQN without coverage is only 0.57 / 0.70 min faster.
    Suggested wording: "All learned methods beat return home and nearest station, by
    0.6–1.1 min."
11. **Finding 3:** "closes the gap" is stronger than the data supports. PPO (+0.15 ± 0.10)
    and PPO + coverage (+0.07 ± 0.10) have overlapping intervals. Suggested wording:
    "With the coverage bonus, PPO's interval includes zero; without it, it does not. The
    difference between the two is within noise."
12. **Libraries (AI and Code Attribution):** the code does not use SciPy. It uses pandas
    (in `process_nyc.py`) and Stable-Baselines3 (only for the check).
13. **Section II numbering:** the subsections show as ".1, .2, .3". Use `\subsection`
    inside a numbered `\section`, or `\subsection*` if you want no numbers.
14. **Placeholders:** names, UINs, emails and the video link are still "TO BE FILLED IN".

## Figures to regenerate

Copy `results/runs/` from Colab into the local `results/runs/` (the new runs are already
there), then run `python scripts/analyze.py` and `python scripts/eval_shift.py`. This
updates Fig. 2 and Fig. 6 with the fairness-v2 point, adds the masked run to the big-city
learning curves, and rebuilds `summary.md` and `shift.md` with every row above.
