# Poker Arena — Complete Project Context (For Google AI Studio)

Use this document as the single source of truth when continuing development in **Google AI Studio** or any local coding IDE.

---

## 1. Product Vision & Locked-In v1 Specification

### Core Product
One unified **mobile-first responsive web application** for playing private No-Limit Texas Hold'em with friends (humans + optional AI bots filling open seats, similar to Ludo King), paired with a **headless local-CPU simulator & self-play RL/MCCFR trainer** running on the exact same Python poker engine.

### Locked-In v1 Requirements
- **Game Variant:** Standard **No-Limit Texas Hold'em** cash game with **static blinds**, capped at **6-max (2–6 seats)**.
- **Room Access:** Shareable 6-character room codes with **guest nicknames** (no accounts, passwords, or OAuth).
- **Host Controls:**
  - Configure static `small_blind`, `big_blind`, and `starting_stack`.
  - Add/remove AI bots (`cfr`, `tag`, `lag`) into open seats.
  - Start dealing hands (`auto_deal` automatically advances hands after showdown).
- **Session Mechanics:**
  - Friends with the room code can join **mid-game** (automatically marked `waiting_for_next_hand` and dealt in on the next hand).
  - Busted players (`stack == 0`) can **rebuy / top up** back to `starting_stack` between hands.
  - **30-second turn timer** for human players (auto-checks if free, otherwise auto-folds on expiration).
  - **Automatic browser-refresh reconnection** via a seat token stored in `localStorage`.
- **State Persistence (v1):** In-memory only on the FastAPI server (rooms are cleaned up once all human players leave or the server restarts).
- **Bot Target (v1):** Strongest possible **6-max cash-game bot** trainable purely on a **local CPU** (no GPU required).

### Explicit Non-Goals (v1)
- **Sequoia *No Limit* tournament rules are paused for v1** (no Sit-and-Go escalating blinds, no `<1 ms` / `100 MB` competition packaging, no live surprise-variant adapter).
- No public lobbies or skill-based matchmaking.
- No user accounts, persistent bankrolls, or database.
- No native iOS/Android App Store builds (mobile-first responsive web app only).
- No real-money gambling or payment rails.

---

## 2. Tech Stack & Constraints

- **Backend / Engine / Bot / Trainer:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, NumPy, Pytest.
  - Pure-Python fast bitmask 7-card evaluator (`app/engine/cards.py`) so `pip install -r requirements.txt` works cleanly on Windows 10 without requiring MSVC C++ build tools.
  - Optional future speedup: swap `evaluate_hand` to `phevaluator` / Cython / Rust (`PyO3`) for 20x–50x faster self-play training.
- **Frontend:** React 18, TypeScript, Vite, plain modular CSS (zero heavy UI frameworks, fast bundle).
- **Target Dev Hardware:** Local CPU (Intel Core i7, 16 GB RAM, no dedicated GPU, Windows 10 + PowerShell).
- **Deployment Target:** Local-first; structured with `Dockerfile` and `docker-compose.yml` for later zero-cost/low-cost cloud hosting (e.g., Render/Railway for FastAPI WebSockets + Vercel for React frontend using `VITE_API_URL` and `VITE_WS_URL`).
- **UI Aesthetic Rules:**
  - Matte charcoal canvas (`#0f1215`), deep forest felt (`#0f3d2e`), ivory cards (`#f8f5ec`), warm brass/gold accents (`#d49a2a`), tactile borders.
  - **Avoid** purple/indigo gradients and floating glassmorphism effects.
- **Coding Style Preference:** Keep source code files clean and comment-free; place documentation and rationale in Markdown docs (`PROJECT_CONTEXT.md`, `README.md`).

---

## 3. Repository Map

```text
poker-arena-v1/
├── PROJECT_CONTEXT.md              # This context file (architecture, contracts, roadmap)
├── README.md                       # Local setup & CLI commands
├── docker-compose.yml              # Multi-container deployment template
├── backend/
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── checkpoints/
│   │   └── cfr_policy.json         # Starter pre-warmed MCCFR policy checkpoint
│   ├── app/
│   │   ├── config.py               # GameConfig defaults (6 seats, 30s timeout, delays)
│   │   ├── models.py               # Pydantic request/response & WS payload models
│   │   ├── main.py                 # FastAPI REST endpoints + /ws/{room_code}
│   │   ├── engine/
│   │   │   ├── cards.py            # Card int encoding (0..51), Deck, bitmask 7-card evaluator
│   │   │   └── game.py             # PokerTable 6-max cash-game state machine & side pots
│   │   └── rooms/
│   │       └── manager.py          # In-memory RoomManager, timers, bot runner, reconnect tokens
│   ├── bot/
│   │   ├── interface.py            # BaseBot abstract interface
│   │   ├── abstraction.py          # Preflop strength, MC equity, infoset keys, action mapping
│   │   ├── heuristic_bot.py        # TAGBot, LAGBot, RandomBot baselines
│   │   ├── cfr_bot.py              # Policy-backed CFRBot with TAGBot fallback
│   │   ├── trainer.py              # Local-CPU External-Sampling MCCFR trainer CLI
│   │   └── arena.py                # Headless 6-max cash benchmarker (bb/100, VPIP, PFR)
│   └── tests/
│       └── test_engine.py          # Hand rankings, side pots, mid-game join, rebuy, trainer smoke
└── frontend/
    ├── package.json
    ├── vite.config.ts              # Proxies /api and /ws to localhost:8000 in dev
    ├── Dockerfile
    └── src/
        ├── types.ts                # Mirrors backend RoomStateMessage & TableState
        ├── hooks/usePokerSocket.ts # WebSocket lifecycle, auto-reconnect, localStorage session
        ├── components/
        │   ├── LobbyScreen.tsx     # Create/Join room + Rejoin banner
        │   ├── TableScreen.tsx     # 6-seat rotated table (viewer anchored at bottom seat 0)
        │   ├── SeatNode.tsx        # Player plate, cards, dealer puck, bet pill, turn timer
        │   ├── ActionBar.tsx       # Thumb-zone Fold/Check/Call/Raise slider + presets + Rebuy
        │   └── PlayingCard.tsx     # Ivory playing card + striped card back
        ├── App.tsx
        └── index.css               # Mobile-first tactile casino styling
```

---

## 4. Core Engine Invariants (`backend/app/engine/game.py`)

1. **Card Encoding:** Integer `0..51` where `rank = (c // 4) + 2` (`2..14`) and `suit = c % 4` (`0=c, 1=d, 2=h, 3=s`). Serialized over JSON as 2-char strings (`"As"`, `"Td"`, `"7c"`).
2. **Raise Semantics:** The `amount` parameter for `"raise"` / `"bet"` is always the **total bet on the current street (`raise_to`)**, NOT the delta added.
   - `min_raise_to = current_bet + min_raise` (or `big_blind` when opening a street).
   - `max_raise_to = seat.bet_this_street + seat.stack` (all-in).
   - Short all-ins (less than a full `min_raise`) do **not** reopen betting for players who have already acted (`has_acted` is only reset on full raises).
3. **Heads-Up vs. Multiway Blinds:**
   - Exactly 2 active players: `dealer_seat == sb_seat` (acts first preflop, second postflop).
   - 3–6 active players: `sb_seat` is left of `dealer_seat`, `bb_seat` is left of `sb_seat`, UTG acts first preflop, first active seat left of `dealer_seat` acts first postflop.
4. **Side Pots & Odd Chips:**
   - Computed from `total_contributed` across all seats (including folded dead money).
   - Split pots divide evenly; odd chips are awarded clockwise starting left of `dealer_seat`.
   - Strict invariant: sum of all stacks is conserved across every hand.
5. **Hidden Information Security:**
   - `PokerTable.get_observation(viewer_seat)` is generated **per connected WebSocket client**.
   - Opponents' `hole_cards` are strictly `[]` until `showdown_revealed == True` (when 2+ players reach showdown; uncontested folds never leak cards).

---

## 5. REST & WebSocket API Contract

### REST Endpoints
- `GET /health` -> `{"status": "ok", "active_rooms": int}`
- `POST /api/rooms`
  - Body: `{ "nickname": str, "small_blind": int, "big_blind": int, "starting_stack": int }`
  - Returns: `{ "room_code": str, "player_id": str, "token": str, "seat_idx": int, "is_host": true }`
- `POST /api/rooms/{room_code}/join`
  - Body: `{ "nickname": str }`
  - Returns: `{ "room_code": str, "player_id": str, "token": str, "seat_idx": int, "is_host": false }`

### WebSocket Endpoint
- `WS /ws/{room_code}?token={token}`
- Close codes: `4404` (room not found), `4401` (invalid token), `4000` (superseded by newer tab/session).

### Client -> Server Messages
- `{ "type": "action", "action": "fold" | "check" | "call" | "raise", "amount": int }`
- `{ "type": "start_game" }` (host only)
- `{ "type": "add_bot", "bot_type": "cfr" | "tag" | "lag", "bot_name"?: str }` (host only)
- `{ "type": "remove_bot", "player_id": str }` (host only)
- `{ "type": "update_settings", "small_blind": int, "big_blind": int, "starting_stack": int }` (host only, between hands)
- `{ "type": "rebuy" }` (when busted / not active in hand)
- `{ "type": "sit_out" }` (toggles sitting out)
- `{ "type": "leave" }`
- `{ "type": "ping" }` -> server responds `{ "type": "pong" }`

### Server -> Client Messages
- `{ "type": "state", "room_code": str, "host_player_id": str, "you_player_id": str, "is_host": bool, "turn_timeout_seconds": 30, "turn_remaining_seconds": float, "auto_deal": bool, "can_start": bool, "notice"?: str, "table": TableState }`
- `{ "type": "error", "message": str }`

---

## 6. AI Bot & Local-CPU Training Architecture

### Current Starter Implementation
- **`abstraction.py`**:
  - Abstract actions (`5`): `fold`, `call/check`, `bet_half` (2.5bb open / 55% pot), `bet_pot` (3.5bb open / 100% pot), `all_in`.
  - Infoset key format: `"{street}|{strength_bucket 0..6}|{pos_bucket 0..2}|{facing_bet 0..2}|{spr_bucket 0..1}|{raises_cap 0..2}"`.
  - Preflop uses calibrated intrinsic hand strength buckets; postflop uses Monte Carlo rollout equity.
- **`trainer.py`**:
  - External-Sampling MCCFR with CFR+ regret flooring (`max(0, regret)`), linear strategy averaging, and burn-in skipping.
  - Supports `--resume` to continuously train from an existing JSON checkpoint.
  - Starter checkpoint (`checkpoints/cfr_policy.json`) was pre-warmed with 1,500 iterations (~600 infosets). At 1,500 iterations it is **under-trained** (still exploring heavily) and serves as a working pipeline baseline.
- **`heuristic_bot.py`**:
  - `TAGBot`: Position-aware tight-aggressive baseline (~33% VPIP, ~16% PFR in 6-max). Strong immediate opponent for human friends and benchmark target for CFR checkpoints.
  - `LAGBot` & `RandomBot`: Additional sparring styles for `arena.py`.

### High-Impact Upgrade Roadmap for Making the Bot Truly Strong on Local CPU
1. **Accelerate Simulation Speed (10x–50x speedup):**
   - Replace `copy.deepcopy(table)` inside `MCCFRTrainer._cfr` with a lightweight custom `PokerTable.clone()` (or undo stack) — this single change typically gives a **5x–8x speedup** in pure Python.
   - Replace pure-Python `evaluate_hand` with C-backed `phevaluator` or a Rust (`PyO3`) / Cython evaluator, and precompute a 169-hand preflop equity table (`13x13` suited/offsuit matrix) + board texture features.
   - Parallelize `trainer.py` across all CPU cores using `multiprocessing.Pool` (merge `regret_sum` and `strategy_sum` dictionaries every N iterations).
2. **Richer Card & Betting Abstraction:**
   - Add **hand potential / draw features** on flop & turn (flush draw, OESD/gutshot, board pairedness, high-card texture) instead of raw equity alone—otherwise a nut flush draw and middle pair look identical to CFR.
   - Replace capped raise counts with a short **action sequence history string** (e.g., `"crb"`) so the bot distinguishes 3-bet pots, check-raises, and limped pots.
3. **Training Stabilization & Continuous Self-Play Loop:**
   - Implement **Discounted CFR (DCFR)** (`alpha=1.5, beta=0.0, gamma=2.0`) instead of vanilla CFR+ for dramatically faster convergence.
   - Build a continuous training loop (`train_loop.py`) that trains 10k iterations -> evaluates candidate vs. champion & `TAGBot` over 2,000 duplicate-dealt hands (using **AIVAT / duplicate card deals** to slash variance) -> promotes checkpoint if `bb/100 > +5`.
4. **Exploitative Layer for Live Play:**
   - Track per-session opponent HUD stats (VPIP, PFR, 3-bet%, Fold-to-CBet) in `Room` and slightly shift CFR action probabilities to exploit overly tight or overly loose human friends.

---

## 7. Future v2 Roadmap (Deferred Beyond v1)

- **UI/UX Enhancements:** Action log / hand history drawer, sound effects (card flick, chip clink, turn warning beep), host settings modal inside the room, sit-out / stand-up toggle button, mobile portrait seat spacing polish, spectator mode when table is full (6/6).
- **Multiplayer & Accounts:** Public lobbies, quick-play matchmaking, persistent player accounts/bankrolls (PostgreSQL/Supabase), hand-history replay viewer.
- **Deployment:** Deploy FastAPI backend to Render/Railway (with `uvicorn` single worker for in-memory rooms, or Redis pub/sub for horizontal scaling) and React frontend to Vercel.
- **Optional Sequoia *No Limit* Return:** Re-introduce a Sit-and-Go mode (escalating blinds, 200-hand cap, ICM utility reward) + strict `<1 ms` CPU inference benchmark harness + rule-adapter interface if targeting a future competition.

---

## 8. Copy-Paste Continuation Prompt for Google AI Studio

Paste the following prompt into Google AI Studio alongside this file (or after uploading the repo):

> I am building **Poker Arena**, a mobile-first 6-max No-Limit Texas Hold'em private room web app (FastAPI + WebSockets backend, React + TypeScript frontend) paired with a local-CPU self-play MCCFR poker bot and headless arena sharing the exact same Python poker engine.
>
> I have attached `PROJECT_CONTEXT.md` (and relevant source files). Follow every locked-in constraint:
> - 6-max static-blind cash game, shareable room codes, guest nicknames, optional bots, 30s turn timer, browser-refresh reconnect, in-memory state.
> - Local CPU only (no GPU); optimize for fast pure-CPU training and low-latency inference.
> - Clean, comment-free source code.
> - Mobile-first matte charcoal / forest felt / ivory / gold UI (no purple/indigo gradients, no glassmorphism).
>
> Confirm you understand the architecture, then help me with my next task: **[INSERT YOUR NEXT TASK HERE, e.g., "Optimize MCCFRTrainer with custom table cloning + multiprocessing + draw-aware bucketing so it beats TAGBot consistently in arena.py"]**.
