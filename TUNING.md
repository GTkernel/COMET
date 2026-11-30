# Tuning the detector for your data

For anyone adapting the LSTM detector to a new dataset. It works in two stages: first find out which settings matter,
then tune those under a time budget. This page covers the ideas; `screen.py` and `tune.py` implement them.

## Stage 1: Screen (which settings matter?)

Not every setting is worth tuning, and which ones matter depends on your data.

1. Pick a baseline config and train it a few times. The spread in F1 between these runs is the **noise**.
2. Move one setting at a time (window, stride, model size, layers, epochs, learning rate) up or down, keep the rest fixed, and train again.
3. A setting **matters** if F1 changes by more than the noise (we use twice the noise). Otherwise leave it at its default.

On CATS, only the window clearly mattered. The model settings did not.

Limits: with one run per level, only large effects show up. Moving one setting at a time misses interactions:
stride looked minor at window 60 but mattered at larger windows (see Stage 2). Re-screen at the best window if you can.

## Stage 2: Tune (pick values for the settings that matter)

1. **Hill climb.** Start small and step a setting up while F1 keeps improving, then do the next setting (window first, then stride).
   The tune script can read Stage 1's results, so it only climbs the settings the screen flagged and starts at the screen's best values.
2. **The threshold is free.** After training once, try several percentiles of the training errors without retraining.
   Always sweep it: the best percentile depends on how clean the training data is (99.9 on clean data, about 99.0 when incidents are in it).
3. **Time budget.** Stop when the next step would exceed the budget. Cost is estimated from window and stride and corrected after the first real run.
4. **Pick with the noise in mind.** Runs of the same config differ by about 0.02 F1, so choose the cheapest config within noise of the best.
   Then repeat the top two and compare averages.

Training data: use the stretch before the first known incident. More clean data helps with diminishing returns
(5% was too little, 10-20% was fine on CATS).

On CATS, F1 rises with window until about 120 and then plateaus. Stride 20 was clearly worse (0.80 vs 0.84 at window 150).
Stride 5 and 10 were close at window 120, but at windows 150 and 180 stride 5 scored about 0.02 higher.
The final run (screen into tune, about 4.5 hours on a shared 20-core server) picked window 180, stride 5, percentile 99.9:
mean F1 0.858 over 3 runs, against 0.838 for window 120, stride 10.

## Practical notes

- **Cap the CPU threads per job** (we used 2). On our shared 20-core server this made training about 7x faster for the same F1
  (5 minutes instead of 35 for one config). Then run a few jobs side by side.
- **If parallel jobs fail with "database is locked"**, raise the SQLite timeout in `src/db.py` (`get_connection`). We used 600 seconds.
- **Scoring is now the main cost** (about 20 of 30 minutes per config), and its memory grows with the number of windows times the window length
  (about 94 GB for window 150 at stride 5). Don't score several models at once, and be careful with small strides and large windows.
- **Time one run before you set a budget.** Costs depend on your machine and load, so don't trust our numbers.
- **Treat the recommendation as a region, not a single answer.** Independent runs landed on different configs
  (window 90 to 180, stride 5 or 10) with mean F1 between 0.82 and 0.86, and bigger windows with smaller strides cost more.

## Known limits

- Tested on one dataset (CATS). Whether the same settings matter elsewhere is what Stage 1 is for.
- Needs labeled incidents to score results and choose the threshold.
- Stage 2 only searches window, stride and threshold. Other settings the screen flags stay at their baseline values.
- The confirm step repeats only the top two candidates, so a cheaper config that was never repeated can be missed.

## References

- Malhotra, Ramakrishnan, Anand, Vig, Agarwal, Shroff (2016). LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection. arXiv:1607.00148. Trains on normal data and uses reconstruction error to detect anomalies.
- Beggel, Pfeiffer, Bischl (2019). Robust Anomaly Detection in Images using Adversarial Autoencoders. arXiv:1901.06355. Shows that contamination in training data hurts autoencoder-based detection (on images, not time series).
- Fleith (2023). Controlled Anomalies Time Series (CATS) Dataset, version 2. doi:10.5281/zenodo.8338435.
