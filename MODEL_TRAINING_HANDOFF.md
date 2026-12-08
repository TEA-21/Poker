# Poker Arena — Model Training Handoff & Roadmap

This document is the engineering handoff for continuing offline model training (locally or on Google Colab / cloud GPUs) and promoting new checkpoints into **Poker Arena** (`server/bot/`).

---

## 1. Current Baseline (Phase 4 — Production State)

All Phase-4 checkpoints are checked into `checkpoints/` and loaded automatically by `NeuralBot` (`server/bot/neuralBot.ts`) and `solveHeadsUpSubgame` (`server/bot/subgameSolver.ts`).

### Checkpoint Inventory

| File | Role | Architecture & Shape | Current Training Scale & Metrics |
| --- | --- | --- | --- |
| `checkpoints/neural_policy.json` | PSRO Nash minimax blueprint portfolio (`v4`) | `K=3` Twin-Q ensembles (`64->64->36->6`, `64->96->48->6`, `64->96->48->6`), `tanh` hidden, linear Q output; meta-weights `[0.7221, 0.1272, 0.1507]` | 7 generations, 76,000 states; raw-blueprint worst-opp minimax `-31.29 bb/100`, val `+58.78 bb/100` |
| `checkpoints/river_value_net.json` | ReBeL River leaf value residual net (`v1`) | `16 -> 32 -> 20 -> 1` MLP (`tanh` hidden, linear output clamped `[-0.85, 0.85]`) | 2,400 native C++ river subgames (`247,085` samples); val MAE **`0.0348` pot** vs `0.1224` showdown baseline (`3.52×` better) |
| `checkpoints/turn_value_net.json` | ReBeL Turn leaf value residual net (`v1`) | `16 -> 32 -> 20 -> 1` MLP (identical schema to `RiverValueNet`) | 550 recursive Turn subgames × 48 rivers (`82,741` samples); val MAE **`0.1556` pot** vs `0.2144` baseline (`27.4%` error reduction) |
| `checkpoints/range_model.json` | Bayes action-likelihood model (`v1`) | `18 -> 32 -> 24 -> 5` MLP (`tanh` hidden, softmax over 5 action buckets) | `33,007` samples; val CE `0.7225`, val acc `70.64%` |
| `checkpoints/preflop_mccfr.json` | Exact 169-class HU + 6-Max preflop GTO table (`v1`) | 65 spots × 169 canonical hands | 800 DCFR+ iterations, 80 rollouts/pair; used directly inside `buildPublicBeliefRanges()` |
| `checkpoints/cfr_policy.json` | Standalone tabular `CFRBot` checkpoint (`v4`) | Bucketed tabular MCCFR strategy table | Legacy/opponent baseline (not used by `NeuralBot`) |

### Verified Phase-4 Performance & Latency Baseline

- **Out-of-Sample Duplicate H2H (4,000 hands):** Phase-4 beats Phase-3 by **`+12.64 ± 24.77 bb/100`**.
- **Seat-Rotated 6-Max Arena (2,400 hands):** **#1 Place — Phase-4 `+66.62 bb/100`** vs `TAG +35.01`, `Polar +20.24`, `Phase-3 +1.71`, `LAG -42.94`, `CFR -80.63`.
- **12-Adversary Red-Team Gauntlet (1,000–2,000 duplicate hands each):** **11 wins, 1 statistical tie** (`4BetFlopSpam -4.5 bb/100` over 2,000 hands), overall average **`+70.5 bb/100`**.
- **Live Single-CPU Latency (with `server/bot/native/dcfr_addon.node`):**
  - Preflop: `0.05 ms` avg (`0.12 ms` p95)
  - Flop: `0.11 ms` avg (`0.27 ms` p95)
  - Turn (12 iters × 14 runouts + Safe Gadget): `13.13 ms` avg (`44.00 ms` p95)
  - River (52 iters + Safe Gadget + Multi-Continuation): `20.93 ms` avg (`34.52 ms` p95)

### Key Empirical Findings From Phase-4 Ablations (Do Not Re-Break)

1. **Flop subgame solving is currently disabled (`flopFacingBlend = 0.0`, `flopLeadBlend = 0.0` in `server/bot/neuralBot.ts`)**: Because `TurnValueNet` was trained on only 550 CPU subgames (`0.1556` pot MAE), blending Flop solver output hurt H2H by `-13.75 bb/100`. Unlocking Flop solving requires a much stronger `TurnValueNet` (see Priority 1 below).
2. **Post-hoc preflop table Q-shaping is disabled (`usePreflopTable = false`, `preflopTableBlend = 0.0`)**: Adding log-odds shifts from `preflop_mccfr.json` on top of the PSRO Twin-Q outputs distorted preflop Q-calibration (`-42 to -56 bb/100`). However, `preflop_mccfr.json` **is actively used** inside `buildPublicBeliefRanges()` (`server/bot/subgameSolver.ts`) for exact 169-class Bayes belief updates on postflop streets.
3. **Safe Gadget (`useSafeGadget = true`) + Multi-Continuation Leaf Portfolios (`multiContWeight = 0.10`)** are enabled by default in `NeuralBot`, while direct `solveHeadsUpSubgame()` calls default `useSafeGadget` to `false` unless explicitly passed.

---

## 2. Prioritized Model Training Roadmap (What To Do Next)

Ordered by expected strength gain per unit of compute, assuming access to **Google Colab GPU (T4 / L4 / A100)** or a multi-core workstation.

### Priority 1 — Retrain `TurnValueNet` at Scale & Unlock Live Flop Subgame Solving (Highest ROI)
- **Why:** Turn and River are already solved online via native C++ DCFR, whereas Flop currently falls back purely to the 64-feature blueprint MLP. Closing the Flop gap is the single largest remaining weakness against strong human/solver opponents.
- **What to do:**
  1. Generate **`10,000–30,000` recursive 4-card Turn subgames** (instead of 550) across diverse SPRs (`0.5–12.0`), board textures (monotone, paired, connected, dry), IP/OOP roles, and polarized/merged/capped PBS range pairs.
  2. Solve each Turn subgame using `RiverValueNet` (upgraded first in Priority 2) over all 48 river runouts via the C++ kernel (parallelized across CPU cores or ported to CUDA/C++ batch workers on Colab).
  3. Train a wider `TurnValueNet` (`16 -> 64 -> 32 -> 1`, fits inside `dcfr_addon.cc` stack buffers without changing C++ code) with Huber / smooth-L1 loss, cosine LR decay, and input normalization.
  4. **Target validation metric:** Val MAE **`< 0.070` pot** (down from `0.1556` pot).
  5. Once MAE `< 0.070`, sweep `flopFacingBlend` (`0.15–0.45`), `flopLeadBlend` (`0.0–0.25`), `flopIterations` (`10–16`), and `flopRunoutSamples` (`8–12`) in `server/bot/neuralBot.ts` against the Phase-4 baseline and keep only if it beats Phase-4 out-of-sample AND keeps Flop p95 latency `< 45 ms`.

### Priority 2 — Upgrade `RiverValueNet` (`checkpoints/river_value_net.json`)
- **Why:** `RiverValueNet` is the leaf evaluator for both live Turn solving and offline Turn dataset generation (Priority 1). Every error reduction here compounds recursively into Turn and Flop play.
- **What to do:**
  1. Generate **`25,000–100,000` native C++ river subgames** (`>= 2.5M` combo-value samples) with deeper DCFR convergence (`80–120` iterations per solve) and broader range distributions (including asymmetric 3-bet/4-bet pots, limped pots, and short-stack SPRs `< 1.5`).
  2. Train **`16 -> 64 -> 32 -> 1`** (or `16 -> 64 -> 48 -> 1`) on PyTorch GPU with sample weights proportional to combo reach probability (`reachSelf * reachOpp`) and Huber loss.
  3. **Target validation metric:** Val MAE **`< 0.020` pot** (down from `0.0348` pot).
  4. Export to `checkpoints/river_value_net.json` and run Priority 1 using this improved river oracle.

### Priority 3 — Scale the PSRO Blueprint (`checkpoints/neural_policy.json`) on GPU
- **Why:** Currently trained on only 76,000 states on a single CPU (`worstOppBbPer100 = -31.29` raw blueprint without online solver). This blueprint drives **all preflop decisions, all multiway pots (3–6 players), and all flop decisions**, plus initializes postflop action priors.
- **What to do (two paths — Path B is strictly stronger if you have Colab GPU):**
  - **Path A (Direct PSRO / Twin-Q Upgrade — Drop-in Compatible):**
    - Generate `2M–10M` self-play + exploit-response transitions across both **Heads-Up and 6-Max** tables using multi-process workers (or batched GPU inference).
    - Add **preflop GTO KL/behavior-cloning regularization** toward `checkpoints/preflop_mccfr.json` directly inside the training loss (so preflop calibration is learned end-to-end instead of applying post-hoc Q shifts).
    - Expand portfolio from `K=3` to `K=4..6` policies (e.g., `64 -> 128 -> 64 -> 6` — fully supported by `NeuralQNetwork.fromSingleWeights` with zero code changes, still `< 0.2 ms` CPU inference).
    - Re-solve the exact Nash minimax meta-game (`solveMinimaxPortfolio`) over an expanded adversary matrix (including `4BetFlopSpam`, `PolarizedPressure`, `IsoLimpOversize`, `EquityStationTrap`, `TAG`, `LAG`, `CFR`, and previous PSRO snapshots).
  - **Path B (Deep CFR / Single Deep CFR — Stronger Game-Theoretic Foundation):**
    - Train a Deep CFR / SD-CFR advantage + average-strategy network on Colab GPU over `5M–20M` MCCFR traversals, then distill the converged average strategy into the `NeuralPolicyPortfolio` (`64 -> 128 -> 64 -> 6`) checkpoint format (or add a dedicated `PolicyNet` inference path in `neuralBot.ts`).
    - Eliminates Twin-Q off-policy bootstrapping drift and yields a much lower-exploitability 6-max blueprint.

### Priority 4 — Retrain `ActionLikelihoodNet` (`checkpoints/range_model.json`)
- **Why:** `buildPublicBeliefRanges()` relies on `range_model.json` to update the 1,326-combo opponent range after every preflop/flop/turn/river action. Better belief accuracy directly improves River and Turn DCFR solving without adding any latency.
- **What to do:**
  1. Log **`500,000–2,000,000` labeled `(state_features_18, action_bucket_0..4)` transitions** from self-play + mixed-archetype games (Phase-4 vs Phase-4, TAG, LAG, Polar, Maniac, Nit, Trapper).
  2. Train **`18 -> 64 -> 32 -> 5`** on Colab GPU with class-balanced cross-entropy + temperature calibration (to avoid overconfident zeroing-out of slow-played monsters in Bayes updates).
  3. **Target validation metric:** Val cross-entropy **`< 0.62`** (down from `0.7225`) with well-calibrated probability reliability (`ECE < 0.02`).

### Priority 5 — Upgrade `PreflopTable` (`checkpoints/preflop_mccfr.json`)
- **Why:** Currently 65 spots solved with 800 DCFR+ iterations and 80 Monte Carlo equity rollouts per hand pair using a simplified equity-realization abstraction.
- **What to do:**
  1. Increase equity matrix precision (`buildPreflopEquityMatrix169`: exact enumeration or `2,000+` rollouts/pair) and run **`5,000–20,000` DCFR+ iterations** per spot.
  2. Replace crude realization multipliers with realization factors empirically measured from `NeuralBot` self-play (IP vs OOP, suited vs offsuit, connected vs disconnected).
  3. Add missing high-leverage 6-max spots: **squeeze spots** (open + 1–2 callers), **BB vs SB limp-raise**, and **multi-sizing 4-bet / 5-bet trees** across `short (<35 BB)`, `mid (35–75 BB)`, and `deep (>75 BB)`.

### Priority 6 — Next-Gen Architecture (Beyond Current Feature Bottlenecks)
Once Priorities 1–5 saturate, the remaining gap to superhuman bots (Pluribus / ReBeL / Rebel-6Max) is architectural, not just training volume:
1. **Range-Conditioned Value Network (True ReBeL PBS Input):** Replace the 16 hand-crafted summary features in `RiverValueNet`/`TurnValueNet` with a compact range-distribution representation (e.g., 169-class hero/villain belief vectors or equity-quantile histograms + pot/SPR/board embedding). Requires updating `FlatValueNet` in `server/bot/native/dcfr_addon.cc` and `riverValueNet.ts`.
2. **3-Way Postflop Subgame Solver:** Currently `solveHeadsUpSubgame()` only triggers when `activeNonFolded === 2`. Adding a lightweight 3-way river/turn DCFR solver (even with coarser bet sizes) closes the main multiway postflop exploit surface.
3. **Full-Game Depth-Limited Search on Flop + Turn:** Coupling a stronger `TurnValueNet` (Priority 1) with a `FlopValueNet` would allow depth-limited solving starting from Flop with consistent belief tracking from Preflop.

---

## 3. Exact Serialization & Runtime Contracts (For Colab Export)

Any PyTorch / JAX model trained externally **must match these exact weight layouts and activations** to drop cleanly into `checkpoints/`.

### Weight Memory Layout Convention (CRITICAL)
All linear layers in this codebase store weight matrices in **row-major `[outDim, inDim]` order** flattened into a 1D JSON array:
```text
w[j * inDim + i]  <=>  PyTorch nn.Linear(inDim, outDim).weight[j, i]
```
In PyTorch, `layer.weight.detach().cpu().numpy().reshape(-1).tolist()` matches this layout **without transposing**.

### 1. `checkpoints/neural_policy.json` (`NeuralPortfolioWeights`, `version: 4`)
- **Loader:** `loadPortfolioCached()` in `server/bot/neuralBot.ts`
- **Features:** `inDim = 64` (defined by `extractNeuralFeatures()` in `server/bot/neuralBot.ts`)
- **Actions:** `actDim = 6` (`0=fold, 1=check/call, 2=small bet/raise, 3=med bet/raise, 4=large/pot bet/raise, 5=all-in`)
- **Activations:** `h1 = tanh(W1 x + b1)`, `h2 = tanh(W2 h1 + b2)`, `Q = Wq h2 + bQ` (linear). Each portfolio member is a Twin-Q ensemble (`netA`, `netB`), combined via risk-averse `mean(QA, QB) - riskPenalty * |QA - QB| / 2`.
- **Supported hidden sizes:** Arbitrary `h1Dim`, `h2Dim` per policy (no hardcoded cap in TS), keep `<= 128` for `<0.3 ms` CPU inference.
- **Schema:**
  ```json
  {
    "version": 4,
    "inDim": 64,
    "actDim": 6,
    "metaWeights": [0.7, 0.2, 0.1],
    "policies": [
      {
        "version": 3,
        "inDim": 64,
        "h1Dim": 96,
        "h2Dim": 48,
        "actDim": 6,
        "netA": { "w1": [], "b1": [], "w2": [], "b2": [], "wQ": [], "bQ": [] },
        "netB": { "w1": [], "b1": [], "w2": [], "b2": [], "wQ": [], "bQ": [] }
      }
    ],
    "meta": { "algorithm": "...", "generations": 0, "trainingStates": 0 }
  }
  ```

### 2. `checkpoints/river_value_net.json` & `checkpoints/turn_value_net.json` (`version: 1`)
- **Loaders:** `server/bot/riverValueNet.ts`, `server/bot/turnValueNet.ts`, and `server/bot/native/dcfr_addon.cc` (`FlatValueNet`).
- **Features (`inDim = 16`):**
  - Per-combo (`0..5`): `[eq, eq*eq, win, tie, selfRankPct, oppNutBlocked]`
  - Board/range context (`6..15`): `[sprNorm, isInPosition, rangeAdv, nutAdv, selfTop15Mass, oppTop15Mass, flush3, flush4, paired, straight4]`
- **Target:** Counterfactual value **residual** over raw showdown equity, in pot units, clamped to `[-0.85, 0.85]`:
  `delta = (cfv_solver / pot) - (equity - 0.5)` (verify exact scaling in `server/bot/subgameSolver.ts` dataset builder before generating labels).
- **Activations:** `h1 = tanh(W1 x + b1)`, `h2 = tanh(W2 h1 + b2)`, `out = clamp(W3 · h2 + b3, -0.85, 0.85)`.
- **C++ Buffer Constraint (`IMPORTANT`):** `FlatValueNet` in `server/bot/native/dcfr_addon.cc` uses fixed stack arrays:
  ```cpp
  double h1Base[64];
  double h1Buf[64];
  double h2Buf[64];
  ```
  - **Keep `h1Dim <= 64` and `h2Dim <= 64`** for zero-code drop-in compatibility.
  - If you need wider layers (e.g., `128`), increase those array sizes in `server/bot/native/dcfr_addon.cc` and recompile:
    ```bash
    NODE_INC=$(node -e "console.log(require('path').join(process.execPath, '../../include/node'))")
    g++ -O3 -march=native -fno-math-errno -funroll-loops -shared -fPIC -std=c++17 \
      -I"$NODE_INC" server/bot/native/dcfr_addon.cc -o server/bot/native/dcfr_addon.node
    ```

### 3. `checkpoints/range_model.json` (`RangeModelWeights`, `version: 1`)
- **Loader:** `ActionLikelihoodNet` in `server/bot/rangeModel.ts`
- **Features (`inDim = 18`):** Defined exactly in `fillRangeFeatures()` (`server/bot/rangeModel.ts`, lines 60–98).
- **Outputs (`outDim = 5`):** Softmax probabilities over buckets `[0=fold, 1=check/call, 2=small bet, 3=med bet/3bet, 4=large/overbet/4bet+]` (`classifyActionBucket()`).
- **Activations:** `h1 = tanh(...)`, `h2 = tanh(...)`, `probs = softmax(W3 h2 + b3)`.

### 4. `checkpoints/preflop_mccfr.json` (`PreflopTableData`, `version: 1`)
- **Loader:** `loadPreflopTableCached()` in `server/bot/preflopTable.ts`
- **Layout:** Canonical 169 index `row * 13 + col` (`0..12` = `2..A`): pairs on diagonal (`r*13+r`), suited lower triangle (`hi*13+lo`), offsuit upper triangle (`lo*13+hi`). Each spot stores `actions: PreflopActionKind[]` and flattened `probs` of length `169 * actions.length`.

---

## 4. Recommended Google Colab GPU Workflow

1. **Mount Drive & Clone Repo:** Pull the repo into Colab (`T4` free tier is plenty for Priorities 1, 2, 4; `L4/A100` speeds up Priority 3).
2. **Build Native C++ Solver on Colab Linux VM:**
   Colab runs Linux x86_64 with `g++` preinstalled—compile `dcfr_addon.node` (or extract the pure C++ solver loop into a standalone OpenMP multi-threaded binary) to generate `10k–100k` subgames in minutes rather than hours.
   - *Tip:* Python loops cannot saturate a GPU for poker tree traversal. Use C++/OpenMP (or CUDA/JAX vectorized trees) for data generation, then PyTorch GPU for neural network training.
3. **Train in PyTorch with Exact Parity:**
   - Use `nn.Tanh()` for hidden layers (matches TS `Math.tanh` and C++ Padé `[7/6]` `fastTanh`).
   - Match feature extraction **bit-for-bit** against `server/bot/neuralBot.ts`, `server/bot/riverValueNet.ts`, and `server/bot/rangeModel.ts` (best practice: export datasets directly from the TypeScript engine to binary `.bin`/`.npy` files, train in PyTorch, export JSON back).
   - Round exported weights to 5 decimal places (`round(v, 5)`) to keep checkpoint JSON files compact.
4. **Drop Exported Checkpoints into `checkpoints/`** and run the mandatory verification gates below before committing.

---

## 5. Mandatory Promotion & Verification Gates

Never overwrite production checkpoints in `checkpoints/` without passing **all five gates**:

1. **Unit & Engine Parity Tests (31/31 must pass):**
   ```bash
   npm test
   ```
   Verifies chip conservation, native C++ bit-exact 7-card evaluator parity, checkpoint deserialization, range/solver invariants, and hand rankings.
2. **Type Check & Production Build:**
   ```bash
   npm run lint && npm run build
   ```
3. **Live Latency Budget Check (Single CPU):**
   - Preflop p95 `< 2 ms`
   - Flop p95 `< 45 ms` (if Flop solver enabled; `< 2 ms` otherwise)
   - Turn p95 `< 50 ms`
   - River p95 `< 45 ms`
4. **Out-of-Sample Duplicate Benchmark vs Current Phase-4:**
   - **Heads-Up Duplicate (`>= 2,000` hands, swapped seats/cards):** Candidate must be **net positive** (ideally `>= +10 bb/100`) vs previous checkpoint.
   - **6-Max Seat-Rotated Arena (`npm run arena` / `>= 2,400` hands):** Candidate must finish **#1** and outperform previous checkpoint.
5. **12-Adversary Red-Team Exploitation Check (`>= 1,000` duplicate hands per adversary):**
   - Must not introduce any severe exploit (`< -15 bb/100` against any specialized adversary such as `4BetFlopSpam`, `PolarizedPressure`, `4BetBluffManiac`, `Small4BetBait`, `IsoLimpOversize`, `StatPoisonOversize`, `EquityStationTrap`, or `DisciplinedTrapStab`).
   - Keep backup copies of the previous `checkpoints/*.json` until all 5 gates pass.

---

## 6. Key Codebase Files Reference

- `server/bot/neuralBot.ts` — `NeuralBot`, 64-dim feature extractor, `NeuralPolicyPortfolio`, live solver blending & default hyperparameters.
- `server/bot/neuralTrainer.ts` — Twin-Q FQI trainer, PSRO counter-policy trainer, `solveMinimaxPortfolio` exact Nash solver.
- `server/bot/subgameSolver.ts` — 1,326-combo PBS belief tracker (`buildPublicBeliefRanges`), River/Turn/Flop DCFR+ solver, Safe Gadget, Multi-Continuation leaf portfolios, dataset generators.
- `server/bot/native/dcfr_addon.cc` — Native C++ N-API bitmask 7-card evaluator + DCFR+ solver + `FlatValueNet` (`fastTanh` + 16×2 LUT).
- `server/bot/nativeKernel.ts` — Safe TS wrapper around `dcfr_addon.node` with automatic JS fallback.
- `server/bot/riverValueNet.ts` & `server/bot/turnValueNet.ts` — ReBeL residual value networks (`16 -> H1 -> H2 -> 1`).
- `server/bot/rangeModel.ts` — `ActionLikelihoodNet` (`18 -> H1 -> H2 -> 5`) for Bayes belief updates.
- `server/bot/preflopTable.ts` — 169-class HU + 6-Max preflop DCFR+ solver & lookup table.
- `server/bot/arena.ts` — Headless 6-max cash benchmarker.
- `server/engine/game.test.ts` — Full automated test suite (31 tests).
