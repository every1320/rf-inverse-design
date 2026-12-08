# RF Inverse Design Lab

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rf-inverse-design.streamlit.app)

**Live demo:** <https://rf-inverse-design.streamlit.app>. Enter a load impedance or a band-pass spec, and get verified
matching networks or filters (component values or microstrip dimensions) with |S11|/|S21| plots, a Smith chart,
Monte-Carlo yield, a .s2p download and a side-by-side comparison with conventional optimisers. No install needed.
A sleeping app takes about 30 s to wake up.

**Full write-up:** [RF Inverse Design Lab report (PDF, 9 pages)](docs/RF_Inverse_Design_Lab_Report.pdf).

**Target in, circuit out.** A generative AI model turns an RF requirement (a load to match, or a band-pass
specification) directly into component values or microstrip dimensions, from 1 to 40 GHz. Every design it proposes
is verified by exact circuit simulation, and the AI is benchmarked against the conventional optimisers an RF
engineer would otherwise use.

![benchmark](figures/benchmark.png)

## Headline results

120 targets per topology, identical objective for every method, each method stops at its first passing design
(budget 4,000 simulations).

| Topology | AI success | Nelder-Mead | Diff. evolution | Simulations (median): AI / NM / DE |
|---|---|---|---|---|
| Matching, lumped low-pass Pi (1-6 GHz) | 100 % | 100 % | 100 % | **8** / 48 / 180 |
| Matching, lumped high-pass Pi (1-6 GHz) | 100 % | 100 % | 100 % | **8** / 45 / 180 |
| Matching, microstrip stub (4-40 GHz) | 100 % | 99 % | 98 % | **8** / 64 / 180 |
| Filter, lumped 3rd-order band-pass (1-6 GHz) | **98 %** | 50 % | 62 % | **8** / 1,533 / 1,890 |
| Filter, microstrip 3-stub band-pass (4-40 GHz) | 48 % | 48 % | 46 % | **75** / 409 / 1,800 |

1. **Fewer simulations.** The AI needs 6-22x fewer simulations for matching networks and ~190x fewer for the
   lumped filter. With an EM solver, where one evaluation takes minutes, this is the cost that matters.
2. **Better success where optimisers get stuck.** On the 3rd-order lumped filter, local and global optimisers
   failed on 38-50 % of the targets within 4,000 simulations; the AI met 98 %.
3. **One round instead of a loop.** The AI's candidates are independent, so they run as one parallel batch.
   Nelder-Mead needs 45-1,533 sequential steps.
4. **Several solutions at once.** For the microstrip stub match the AI returns 3.6 distinct passing designs on
   average from one batch; an optimiser run returns one.
5. **More robust designs on request.** Asking the AI for a harder target (1.3x / 1.6x the bandwidth) and keeping
   the passing design from the hardest request raised Monte-Carlo yield of the 28 GHz-class microstrip matches
   to **92 %** (DE 78 %, NM 64 %), at no extra simulation cost.

## Where the AI does not help (read this too)

* **Easy problems.** A 3-element matching network is easy for any optimiser (all methods reach ~100 %). The AI
  only saves simulations there.
* **Specs at the edge of the topology.** The microstrip 3-stub filter targets were placed at the edge of what this
  topology can realise; only 47.5 % were solvable by *any* method. The AI solved all of those, but its first 8
  guesses succeeded on only 37 % of them, so it needed a median of 75 simulations (still 5x fewer than NM).
* **Training cost.** Each model was trained on 0.3-0.7 M circuit simulations (10 s to 7 min on a laptop). Against
  Nelder-Mead the AI saves 40-1,500 simulations per design, so it pays back after ~260 lumped-filter designs or
  ~17,000 matching designs *if the training data had to come from the same simulator*. This works here because
  circuit models are cheap; with EM-level data a cheaper data source (circuit model + EM correction, or active
  learning) would be needed.
* **Margin trick is not universal.** "Ask for a harder target" improved matching yield but lowered filter yield;
  the dashboard uses it for matching only.
* **Lumped filters and E24 parts.** All methods give < 11 % yield for the 3rd-order lumped filter once parts are
  snapped to E24 values with +-2-3 % tolerance. Such filters need tighter parts or tuning - a real-world finding,
  not an AI limitation.

## How it works

```
target spec ──► generative model (mixture density network, 8 components)
                │  8 most likely designs + 56 random draws = 64 candidates (unit-box design vectors)
                ▼
         exact circuit simulation (ABCD, Q-limited parts, dispersive lossy microstrip)
                ▼
         pass/fail mask ─► distinct passing designs ─► (optional) Monte-Carlo yield ─► .s2p / BOM
```

* **Matching (load → network).** Training data come from random networks: the load each network matches perfectly
  is the conjugate of its output impedance, and its matched bandwidth at 10/15/20 dB return loss is measured. Loads
  are re-sampled to cover the Smith chart evenly. Inputs: Gamma_L, load model (series RL/RC or parallel RC/RL),
  f0, return-loss goal, bandwidth. A measured .s1p load can be used in the dashboard.
* **Filters (spec → filter).** Random and synthesis-based (Chebyshev / Hong & Lancaster) designs are simulated
  *without loss*, and their spec is measured: centre frequency, bandwidth at a return-loss goal (10-20 dB) and
  skirt steepness. The AI learns the inverse of the lossless circuit; losses are applied only when the candidates
  are verified. A reference filter's .s2p can be turned into the same spec in the dashboard.
* **Staged AI** (used in the benchmark): simulate the 8 mixture means first; if none passes, the 56 draws; if still
  none, a short Nelder-Mead polish from the 3 best candidates.
* **Baselines:** multi-start Nelder-Mead (400 simulations per start) and differential evolution (scipy, population
  15 x d), on the same goal-based least-squares error that ADS / AWR optimisers use.

### Simulator check (E01)

The vectorised in-house simulator (Hammerstad-Jensen microstrip with Kirschning-Jansen dispersion, Pozar loss
formulas, open-end extension) matches scikit-rf's `MLine` to < 1e-7 % in Z0 and eps_eff, and complete networks
of all five topologies to 1e-6 dB (lossless) / 0.13 dB (with dielectric loss).

![examples](figures/examples.png)

![yield](figures/yield.png)

Yield means are paired: only targets where every method produced a passing design (n shown under each group;
13-60 targets, so the filter numbers are indicative).

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, streamlit, plotly - no PyTorch needed
streamlit run dashboard/app.py
```

The dashboard is deployed at <https://rf-inverse-design.streamlit.app> (Streamlit Community Cloud, main file
`dashboard/app.py`, Python 3.12, no secrets).

Windows: unzip to `C:\rfml\rf-inverse-design`, then run the two lines above in that folder.

Dashboard pages: **Matching network** (R+jX or .s1p load, Smith chart, BOM, yield, .s2p export, optimiser
comparison), **Band-pass filter** (spec or reference .s2p, mask plot, dimensions, yield, .s2p export),
**Benchmark results**, **About**.

Tests (27 checks: physics, scikit-rf cross-check, Touchstone I/O, extreme inputs, benchmark reproducibility):

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

Full reproduction (training + all experiments, ~40 min on a 2-core CPU):

```bash
pip install -r requirements-dev.txt
./run_all.sh
```

## Project structure

```
rfinv/            simulator, topologies, specs/masks, numpy MDN inference, AI designer, baselines, tolerance, Touchstone
training/         dataset generation and MDN training (PyTorch, CPU)
experiments/      e01_validate, e02_benchmark, e03_tolerance, make_figures
models/           trained weights (.npz, ~3 MB) + training logs
results/          JSON results and summary tables
figures/          benchmark.png, examples.png, yield.png
dashboard/        Streamlit app
tests/            pytest suite
docs/             PDF report and its build script
```

## Assumptions and limits

* Circuit-level models only: no T-junction, via, pad or package parasitics, no EM verification yet.
* Lumped parts: Q_L = 50, Q_C = 150, L 0.2-40 nH, C 0.1-40 pF. Microstrip: 0.254 mm laminate, er 3.66,
  tan d 0.0037 (RO4350B-like), widths 0.10-2.50 mm, smooth copper.
* Tolerances (yield): L +-max(3 %, 0.1 nH), C +-max(2 %, 0.05 pF) after E24 snapping; microstrip W/L +-15 um,
  er +-0.05, h +-0.018 mm. Typical values, not vendor data.
* Fixed topologies and orders. Narrow-band microstrip filters (< ~20 %) would need coupled-line topologies; the
  short-stub filter also has a spurious response near 2-3 f0.

## Next steps

1. Verify AI designs in an EM solver (CST) and use the differences to fine-tune the model (sim-to-EM transfer).
2. Add coupled-line and hairpin filters for narrow-band mmWave bands (e.g. n257/n258).
3. Let the AI also choose the topology and order.

## License

MIT (see LICENSE).
