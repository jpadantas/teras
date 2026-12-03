# Study: human control window in terminal encounters

When a run-time monitor on an uncrewed aircraft alerts its remote pilot and
proposes a recovery, does the pilot have enough time to approve or refuse it?
This study measures, over random encounters in the traffic pattern of an
uncontrolled airport, the time between the alert and the last command that
still keeps well clear, compares it with the time a pilot needs, and shows how
that time depends on the design of the alert, including a learned prediction
of the crewed traffic, and what each design costs in nuisance alerts.

## Reproduce

From the repository root:

```bash
python studies/human-control-window/train_predictor.py           # learned intruder predictor (~30 min)
python studies/human-control-window/run_study.py                 # full study, N = 1000 (~30 min on 20 cores)
python studies/human-control-window/run_study.py --n 50          # quick check, prints only
python studies/human-control-window/run_study.py --figure-only   # redraw the figures from results/
python studies/human-control-window/run_study.py --nuisance-only # recompute only the nuisance alerts
python -m pytest studies/human-control-window                    # checks the committed numbers (~30 s)
```

Robustness checks (after the main run):

```bash
python studies/human-control-window/train_predictor.py --replica 1   # predictor with other seeds
python studies/human-control-window/train_predictor.py --replica 2
python studies/human-control-window/robustness.py                    # seeds, known intent, gains, proposed maneuver, largest W_req
HCW_SEED=3026 HCW_PATTERN_WIDTH_NM=1.0 HCW_DESIGNS=H45,I45,L45,O45 \
  python studies/human-control-window/run_study.py --n 500 --tag shift_w1.0 --tag-nuisance 1000   # wider pattern, new encounters
HCW_SEED=2026 HCW_PATTERN_WIDTH_NM=1.0 HCW_DESIGNS=H45,I45,L45,O45 \
  python studies/human-control-window/run_study.py --n 500 --tag shift_w1.0_s2026                  # wider pattern, first sample
python studies/human-control-window/shift_summary.py                 # both samples and pooled
# real crewed traffic at KBTP (see "Real traffic" below)
HCW_TRACKS=kbtp2022_tracks HCW_WEATHER=<TartanAviation>/weather/BTP.csv \
  python studies/human-control-window/trajair_tracks.py <kbtp/raw/2022 folder>   # about 1 h
HCW_INTRUDER=trajair HCW_TRACKS=kbtp2022_tracks HCW_TRAJAIR_SMOOTH_S=5 HCW_DESIGNS=H45,I45,L45,O45 \
  python studies/human-control-window/run_study.py --n 1000 --tag tartan2022 --tag-nuisance 1000
HCW_TRACKS=kbtp2022_tracks HCW_TRAJAIR_SMOOTH_S=5 python studies/human-control-window/trajair_tracks.py --errors
# predictor trained on the 2022 tracks and tested on TrajAir (design R45), then the TrajAir encounters
HCW_TRAJAIR_SMOOTH_S=5 python studies/human-control-window/train_predictor.py --real
HCW_INTRUDER=trajair HCW_TRAJAIR_SMOOTH_S=5 HCW_DESIGNS=H45,I45,L45,R45,O45   python studies/human-control-window/run_study.py --n 1000 --tag trajair --tag-nuisance 1000
python studies/human-control-window/eq1_full.py                      # criterion with a spread of response times
python studies/human-control-window/trajair_tracks.py --summary       # hours, turned tracks, where pattern traffic flies
python studies/human-control-window/queue_window.py                  # review queue for agents (Sec. 3 of the paper)
python studies/human-control-window/long_lead_in.py                  # rejected encounters measured with a lead-in of up to 300 s
```

### Real traffic

`HCW_INTRUDER=trajair` replaces the synthetic intruder by a real crewed
track, taken from a random second; the ownship stays simulated.
`trajair_tracks.py` builds the tracks from the raw ADS-B reports of
TartanAviation (Patrikar et al., Scientific Data 2025; KBTP 2022 with
`adsb/download.py --option Sample`) or TrajAir (Patrikar et al., ICRA 2022;
the 7days1 to 7days4 blocks, whose rows carry their own METAR), both CC BY
4.0. KBTP, a non-towered field with runway 08/26, is laid out like the study's
airfield: after turning the runway 26 tracks (below), the traffic at pattern height
beside the runway flies 4477 ft from it at 1022 ft (median, 2022), against
4557 ft and 1000 ft here. The track files
(`results/*_tracks.npz`) are not committed. `HCW_TRAJAIR_SMOOTH_S=5`
averages the velocity over 5 s, in place of a tracker. KBTP also uses
runway 26, whose pattern lies south of the runway: a track that fits that
pattern better is turned by 180 degrees about the runway so that it flies the
ownship's pattern (`HCW_TRAJAIR_ROTATE_26=0` keeps the tracks as recorded),
and a track with at least 20 s on the pattern or its final is reported as
`real pattern`, the rest as `real other`. `results/real_traffic_tracks.txt`
(`trajair_tracks.py --summary`) counts tracks, hours and turned tracks and
says where the traffic at pattern height beside the runway flies. The TrajAir run uses
the default `HCW_TRACKS` (`trajair_tracks`) and tag `trajair`.

`HCW_DESIGNS` selects the alert designs (default `H45,H30,I45,L45`),
`HCW_PATTERN_WIDTH_NM` the distance of the downwind leg from the runway
(default 0.75 NM) and `HCW_SEED` the random seed (default 2026, nuisance
sample seed + 1). With `--tag`, the run writes `results/<tag>_results.txt`
and `results/<tag>_encounters.csv` and leaves the main results and figures
untouched; `--tag-nuisance N` adds a nuisance-alert sample of N encounters.
Other seeds are meant only for tagged runs, since the tests replay the main
sample from seed 2026.

| Output | Content |
|---|---|
| `results/control_window_results.txt` | every number quoted from this study |
| `results/encounters.csv` | one row per accepted encounter |
| `results/nuisance.csv` | one row per encounter that keeps well clear (nuisance alerts) |
| `results/intruder_mlp.npz` | weights of the learned intruder predictor |
| `results/predictor_results.txt` | training set and prediction errors of the predictor |
| `results/intruder_mlp_s{1,2}.npz`, `results/predictor_results_s{1,2}.txt` | the same predictor trained with other seeds |
| `results/robustness_results.txt`, `robustness.csv`, `robustness_nuisance.csv` | robustness checks on the same encounters |
| `results/shift_w1.0_results.txt`, `shift_w1.0_encounters.csv` | 500 new encounters (seed 3026) and 1000 nuisance encounters at an airfield with a 1.0 NM pattern |
| `results/shift_w1.0_s2026_results.txt`, `shift_w1.0_s2026_encounters.csv` | 500 encounters at the same airfield from seed 2026 |
| `results/shift_summary.txt` | both shifted samples and their pool: shares, largest passing `W_req`, mean window differences |
| `results/tartan2022_results.txt`, `tartan2022_encounters.csv` | 1000 encounters and 1000 nuisance encounters with real KBTP traffic from 2022 (TartanAviation) |
| `results/trajair_results.txt`, `trajair_encounters.csv` | the same with the 28 days of TrajAir |
| `results/kbtp2022_prediction.txt`, `trajair_prediction.txt` | prediction errors of the straight line and the learned predictor on 3000 real tracks |
| `results/intruder_mlp_real.npz`, `predictor_real_results.txt` | the predictor trained on the 2022 KBTP tracks (design R45) and its errors on TrajAir |
| `results/eq1_results.txt` | the criterion evaluated with lognormal response times instead of one `W_req` |
| `results/real_traffic_tracks.txt` | tracks, hours, turned and pattern tracks, side, direction, height and distance of the pattern traffic |
| `results/long_lead_in_results.txt`, `long_lead_in.csv` | the encounters rejected because no onset was observed, measured again with a lead-in of up to 300 s, and the shares with them added |
| `results/queue_results.txt` | share of agent requests reviewed before their deadline, M/M/1 with and without requests leaving at the deadline, and an idle reviewer with lognormal review times |
| `figures/fig_control_window.pdf` | (a) one encounter under two alert designs; (b) share of encounters with `W_avail >= W_req`; (c) the same at 10.5 s by closing speed, with 95% intervals |
| `figures/fig_control_map.pdf` | where control is real or nominal: ownship position at the loss of well clear, for the straight-line, flight-plan and learned alerts |

`results/` is committed, so the numbers can be checked without running anything.
Figure text is set by LaTeX (`text.usetex`), so drawing the figures needs a
LaTeX installation; the PDFs then embed only Type-1 fonts.

## Quantities

| Symbol | Meaning |
|---|---|
| `t_alert` | onset of the alert that stays on until the loss of well clear |
| `t_wc` | loss of well clear if nothing is done |
| `t_last` | latest command time such that every command from `t_alert` to `t_last` keeps well clear |
| `T_rec = t_wc - t_last` | time the recovery needs, aircraft response included |
| `W_avail = t_last - t_alert = (t_wc - T_rec) - t_alert` | available control window |
| `W_req` | time the pilot needs; reference 10.5 s, sensitivity 5-25 s |

## Alert designs (same encounters)

| Design | Horizon | Ownship projected along | Intruder projected along |
|---|---|---|---|
| `H45` (main) | 45 s | current velocity | current velocity |
| `H30` | 30 s | current velocity | current velocity |
| `I45` | 45 s | its own planned trajectory (`MonitorConfig.own_intent`) | current velocity |
| `L45` | 45 s | its own planned trajectory | learned model from its last 10 s of track (`MonitorConfig.intr_predictor`) |
| `L45b`, `L45c` | 45 s | its own planned trajectory | the learned model trained with other seeds |
| `O45` | 45 s | its own planned trajectory | its true future track (`KnownIntentPredictor`), an upper bound no real system reaches |

45 s is the minimum average time of the DO-365A terminal warning alert and
30 s its late threshold (Jack and Kc, DASC 2020, Table 2). The ownship knows
its own plan; the crewed intruder's intent is unknown to it, so L45 learns to
predict it. The predictor (`teras.predictors.MLPTrajectoryPredictor`, numpy
only) is trained by `train_predictor.py` on intruder tracks from the same
traffic model with other seeds (7 for training, 8 for testing), so it is a
best case for a learned predictor.

## Nuisance alerts

A second sample (seed 2027) keeps encounters that do not lose well clear
without action and in which the intruder is detected at some point. An alert
in such an encounter is a nuisance alert; the results give its rate for each
design, overall, by closest approach (below 3000 ft, 3000 ft to 1 NM, beyond
1 NM) and for alerts lasting at least 3 s, with exact McNemar tests between
designs. The monitor is sampled every 0.5 s while the intruder is detected,
and only at steps whose whole 45 s alert horizon lies inside the encounter,
since an alert closer to the end may point to a loss of well clear that
happens after it.

## Sampling

- Seed 2026; geometries are drawn until 1000 encounters lose well clear without action.
- Uncrewed ownship: downwind start, 70-90 kt, then base and final.
- Crewed intruder, one of three kinds with equal probability: other pattern
  traffic (downwind or final start, 70-105 kt), a straight-in approach from
  1.5-4.0 NM (70-125 kt), or a level transient crossing the pattern area
  (500-1500 ft, any heading, 70-125 kt).
- Both aircraft start on straight segments. If an encounter starts inside well
  clear or with any alert already on, the same encounter is started up to 90 s
  earlier, so that every alert onset is observed. Encounters still censored,
  and those where either aircraft is below 100 ft at the loss of well clear,
  are rejected and counted in the results. `long_lead_in.py` measures the
  rejected encounters again with a lead-in of up to 300 s and reports the
  shares with them added.

## Assumptions

- Well clear: DO-365 terminal-area volume (1500 ft, 450 ft, no time threshold).
- Detection range 3 NM, perfect tracking.
- Recovery: climbing turn (25 deg bank, ~700 ft/min), the best of the breakout
  to heading 060 and turns of 45 deg left or right, chosen per alert design.
- `W_req = 10.5 s` is the human share of the FAA AC 90-48E identification and
  reaction chart (12.5 s minus 2 s of aircraft lag, which `T_rec` already
  includes). Command-link latency adds to `W_req`; the results give the effect
  of +1 s and +2 s and the sensitivity range covers more.
- No pilot model: the study measures the time the situation allows, not how
  people use it.
