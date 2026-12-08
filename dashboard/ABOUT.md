## What this app does

You give a **target** - a load impedance to match, or a band-pass specification (or a reference filter's .s2p) -
and a **generative AI model** proposes circuit designs directly: component values for lumped networks, or line
widths and lengths for microstrip. No optimisation loop is needed in the common case.

1. **Generate.** A mixture density network (8 Gaussian components) maps the target to a probability distribution
   over designs. It returns the 8 most likely designs plus 56 random draws: 64 candidates in one shot.
2. **Verify.** Each candidate is simulated exactly (ABCD-matrix circuit model with component Q, microstrip
   dispersion and loss), and checked against the pass/fail mask.
3. **Choose.** Passing candidates are grouped into distinct design families. You can pick a design by margin or by
   Monte-Carlo manufacturing yield, then download it as a Touchstone file.

## Topologies

| Kind | Technology | Range | Design variables |
|---|---|---|---|
| Matching | Lumped low-pass Pi (C-L-C) | 1-6 GHz | C1, L, C2 |
| Matching | Lumped high-pass Pi (L-C-L) | 1-6 GHz | L1, C, L2 |
| Matching | Microstrip open stub + series line | 4-40 GHz | 2 widths, 2 lengths |
| Filter | Lumped 3rd-order band-pass ladder | 1-6 GHz | L1, C1, L2, C2 |
| Filter | Microstrip 3 short-circuited stubs | 4-40 GHz | 3 widths, 2 lengths |

Lumped parts: Q_L = 50, Q_C = 150, L 0.2-40 nH, C 0.1-40 pF.
Microstrip: 0.254 mm laminate, er 3.66, tan d 0.0037 (RO4350B-like), copper; widths 0.10-2.50 mm.
Hammerstad-Jensen line model with Kirschning-Jansen dispersion, cross-checked against scikit-rf.

## How the AI was trained

* Training data are exact circuit simulations of random designs (no EM solver, no measured data).
* Matching: for each random network, the load it matches perfectly is its conjugate output impedance; the
  matched bandwidth at 10/15/20 dB return loss is then measured. Loads are re-sampled to cover the Smith chart
  evenly. About 120-140 k designs per topology.
* Filters: random and synthesis-based designs are simulated **without loss**, and their spec is measured
  (passband at a return-loss goal between 10 and 20 dB, and the skirt). The AI learns the inverse of the lossless
  circuit; losses are added only when the candidates are verified. About 140-250 k rows per topology.
* The model runs in plain numpy in this app; training used PyTorch on a laptop CPU (a few minutes per model).

## Honest limits

* Circuit-level models only: no T-junction, via or pad parasitics, no EM verification. The next step would be to
  check the chosen design in an EM solver (e.g. CST) and feed the results back.
* Fixed topologies and orders. Narrow-band microstrip filters (< ~20 %) would need coupled-line topologies.
* "Simulations" are cheap here (milliseconds). The AI's value is that it needs far fewer of them, which matters
  when each evaluation is an EM run, and that it returns several distinct solutions at once.
* Tolerances in the yield analysis are typical assumptions, not vendor data.
