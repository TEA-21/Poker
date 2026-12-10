# projectmem - Poker

_Last updated: 2026-12-10_

## Project purpose
Mobile-first 6-max No-Limit Texas Hold'em private room web app with optional local-CPU AI bots (`CFRBot`, `TAGBot`, `LAGBot`) and a headless self-play MCCFR training and benchmarking harness sharing the exact same Python poker engine.

## Recent issues
- No issues logged yet.

## Decisions
- No decisions logged yet.

## Notes
- New feature: feat(training): add modular Google Colab GPU training and gate pipeline [scripts/colab_train.py]
- New feature: feat(bot): add HU/6-max policy router, path-keyed caches, and Stage 1 & 4 checkpoints [scripts/colab_train.py]
- New feature: feat(training): promote overnight checkpoints, sync pipeline, and update Colab notebook for --scale max [scripts/build_native.ps1]

## Key files
- `scripts/colab_train.py`
- `scripts/poker_arena_colab.ipynb`
- `server/bot/colabDataGen.ts`
- `server/bot/colabGates.ts`
- `server/bot/neuralBot.ts`
- `server/bot/neuralTrainer.ts`
- `server/bot/subgameSolver.ts`
- `checkpoints/neural_policy_hu.json`
- `checkpoints/preflop_mccfr.json`
- `checkpoints/range_model.json`
- `server/bot/preflopTable.ts`
- `server/bot/rangeModel.ts`
- `server/bot/riverValueNet.ts`
- `server/bot/turnValueNet.ts`
- `server/engine/game.test.ts`
- `scripts/build_native.ps1`
- `.gitignore`
- `checkpoints/river_value_net.json`
- `checkpoints/turn_value_net.json`
- `scripts/local_overnight.ps1`

## Open questions
- None logged yet.
