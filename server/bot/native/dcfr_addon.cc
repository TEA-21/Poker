#include <node_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static uint8_t STRAIGHT_LUT[8192];
static int32_t TOP5_LUT[8192];
static uint8_t COMBO_C1[1326];
static uint8_t COMBO_C2[1326];
static bool LUT_INIT = false;

void ensureLuts() {
  if (LUT_INIT) return;
  for (int mask = 0; mask < 8192; ++mask) {
    uint8_t sh = 0;
    for (int high = 12; high >= 4; --high) {
      int seq = 0x1F << (high - 4);
      if ((mask & seq) == seq) {
        sh = static_cast<uint8_t>(high + 2);
        break;
      }
    }
    if (sh == 0) {
      int wheel = (1 << 12) | 0xF;
      if ((mask & wheel) == wheel) sh = 5;
    }
    STRAIGHT_LUT[mask] = sh;

    int32_t packed = 0;
    int shift = 16;
    int taken = 0;
    for (int bit = 12; bit >= 0; --bit) {
      if (mask & (1 << bit)) {
        packed |= (bit + 2) << shift;
        shift -= 4;
        if (++taken == 5) break;
      }
    }
    TOP5_LUT[mask] = packed;
  }
  int idx = 0;
  for (int c1 = 0; c1 < 52; ++c1) {
    for (int c2 = c1 + 1; c2 < 52; ++c2) {
      COMBO_C1[idx] = static_cast<uint8_t>(c1);
      COMBO_C2[idx] = static_cast<uint8_t>(c2);
      ++idx;
    }
  }
  LUT_INIT = true;
}

inline int32_t evalCards(const int* cards, int len) {
  uint8_t rc[13] = {0};
  int sm[4] = {0, 0, 0, 0};
  int sc[4] = {0, 0, 0, 0};
  int allMask = 0;

  for (int i = 0; i < len; ++i) {
    int c = cards[i];
    int r = c >> 2;
    int s = c & 3;
    int bit = 1 << r;
    rc[r]++;
    allMask |= bit;
    sm[s] |= bit;
    sc[s]++;
  }

  int flushMask = 0;
  if (sc[0] >= 5) flushMask = sm[0];
  else if (sc[1] >= 5) flushMask = sm[1];
  else if (sc[2] >= 5) flushMask = sm[2];
  else if (sc[3] >= 5) flushMask = sm[3];

  if (flushMask != 0) {
    uint8_t sf = STRAIGHT_LUT[flushMask];
    if (sf != 0) return (8 << 20) | (static_cast<int32_t>(sf) << 16);
  }

  int quads = 0, trip1 = 0, trip2 = 0, pair1 = 0, pair2 = 0;
  for (int r = 12; r >= 0; --r) {
    uint8_t cnt = rc[r];
    if (cnt == 4) quads = r + 2;
    else if (cnt == 3) {
      if (!trip1) trip1 = r + 2;
      else if (!trip2) trip2 = r + 2;
    } else if (cnt == 2) {
      if (!pair1) pair1 = r + 2;
      else if (!pair2) pair2 = r + 2;
    }
  }

  if (quads) {
    int qIdx = quads - 2, kicker = 0;
    for (int r = 12; r >= 0; --r) {
      if (r != qIdx && rc[r]) { kicker = r + 2; break; }
    }
    return (7 << 20) | (quads << 16) | (kicker << 12);
  }

  if (trip1 && (trip2 || pair1)) {
    int topPair = trip2 > pair1 ? trip2 : pair1;
    return (6 << 20) | (trip1 << 16) | (topPair << 12);
  }

  if (flushMask != 0) return (5 << 20) | TOP5_LUT[flushMask];

  uint8_t st = STRAIGHT_LUT[allMask];
  if (st != 0) return (4 << 20) | (static_cast<int32_t>(st) << 16);

  if (trip1) {
    int tIdx = trip1 - 2, k1 = 0, k2 = 0;
    for (int r = 12; r >= 0; --r) {
      if (r != tIdx && rc[r]) {
        if (!k1) k1 = r + 2;
        else { k2 = r + 2; break; }
      }
    }
    return (3 << 20) | (trip1 << 16) | (k1 << 12) | (k2 << 8);
  }

  if (pair2) {
    int p1 = pair1 - 2, p2 = pair2 - 2, kicker = 0;
    for (int r = 12; r >= 0; --r) {
      if (r != p1 && r != p2 && rc[r]) { kicker = r + 2; break; }
    }
    return (2 << 20) | (pair1 << 16) | (pair2 << 12) | (kicker << 8);
  }

  if (pair1) {
    int p1 = pair1 - 2, k1 = 0, k2 = 0, k3 = 0;
    for (int r = 12; r >= 0; --r) {
      if (r != p1 && rc[r]) {
        if (!k1) k1 = r + 2;
        else if (!k2) k2 = r + 2;
        else { k3 = r + 2; break; }
      }
    }
    return (1 << 20) | (pair1 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4);
  }

  return TOP5_LUT[allMask];
}

inline double clampd(double v, double lo, double hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

struct RankedView {
  std::vector<int16_t> order;
  std::vector<int16_t> gStart;
  std::vector<int16_t> gEnd;
  double tex[4]; // flush3, flush4, paired, straight4
};

void extractBoardTex(const int* board, int len, double tex[4]) {
  int suits[4] = {0, 0, 0, 0};
  uint8_t ranks[15] = {0};
  int rMask = 0;
  for (int i = 0; i < len; ++i) {
    int c = board[i];
    suits[c & 3]++;
    int r = (c >> 2) + 2;
    ranks[r]++;
    rMask |= (1 << r);
    if (r == 14) rMask |= (1 << 1);
  }
  int maxS = std::max({suits[0], suits[1], suits[2], suits[3]});
  double paired = 0.0;
  for (int r = 2; r <= 14; ++r) {
    if (ranks[r] >= 2) { paired = 1.0; break; }
  }
  double straight4 = 0.0;
  for (int low = 1; low <= 10; ++low) {
    int cnt = 0;
    for (int off = 0; off < 5; ++off) {
      if (rMask & (1 << (low + off))) cnt++;
    }
    if (cnt >= 4) { straight4 = 1.0; break; }
  }
  tex[0] = maxS >= 3 ? 1.0 : 0.0;
  tex[1] = maxS >= 4 ? 1.0 : 0.0;
  tex[2] = paired;
  tex[3] = straight4;
}

void buildRankedView(
    const int16_t* liveCombos,
    int k,
    const int* board,
    int boardLen,
    int extraDead1,
    int extraDead2,
    RankedView& out) {
  std::vector<std::pair<int32_t, int16_t>> scored;
  scored.reserve(k);
  int buf[7];
  for (int i = 0; i < boardLen; ++i) buf[2 + i] = board[i];

  for (int i = 0; i < k; ++i) {
    int c = liveCombos[i];
    int c1 = COMBO_C1[c];
    int c2 = COMBO_C2[c];
    if (extraDead1 >= 0 && (c1 == extraDead1 || c2 == extraDead1)) continue;
    if (extraDead2 >= 0 && (c1 == extraDead2 || c2 == extraDead2)) continue;
    buf[0] = c1;
    buf[1] = c2;
    int32_t sc = evalCards(buf, boardLen + 2);
    scored.emplace_back(sc, static_cast<int16_t>(i));
  }

  std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
    return a.first < b.first;
  });

  int n = static_cast<int>(scored.size());
  out.order.resize(n);
  out.gStart.clear();
  out.gEnd.clear();
  for (int i = 0; i < n; ++i) out.order[i] = scored[i].second;

  int i = 0;
  while (i < n) {
    int32_t sc = scored[i].first;
    int j = i + 1;
    while (j < n && scored[j].first == sc) ++j;
    out.gStart.push_back(static_cast<int16_t>(i));
    out.gEnd.push_back(static_cast<int16_t>(j));
    i = j;
  }
  extractBoardTex(board, boardLen, out.tex);
}

struct FlatValueNet {
  bool enabled = false;
  int inDim = 16;
  int h1Dim = 32;
  int h2Dim = 20;
  const double* w1 = nullptr;
  const double* b1 = nullptr;
  const double* w2 = nullptr;
  const double* b2 = nullptr;
  const double* w3 = nullptr;
  double b3 = 0.0;
  double h1Base[64];
  double h1Buf[64];
  double h2Buf[64];

  void prepareContext(
      double sprNorm,
      double isIp,
      double rangeAdv,
      double nutAdv,
      double sTop,
      double oTop,
      const double tex[4]) {
    for (int j = 0; j < h1Dim; ++j) {
      int off = j * inDim;
      h1Base[j] =
          b1[j] +
          w1[off + 6] * sprNorm +
          w1[off + 7] * isIp +
          w1[off + 8] * rangeAdv +
          w1[off + 9] * nutAdv +
          w1[off + 10] * sTop +
          w1[off + 11] * oTop +
          w1[off + 12] * tex[0] +
          w1[off + 13] * tex[1] +
          w1[off + 14] * tex[2] +
          w1[off + 15] * tex[3];
    }
  }

  static inline double fastTanh(double x) {
    if (x >= 4.97) return 1.0;
    if (x <= -4.97) return -1.0;
    double x2 = x * x;
    return x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2))) /
           (135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0)));
  }

  double predictDelta(double eq, double win, double tie, double selfPct, double blk) {
    double eq2 = eq * eq;
    for (int j = 0; j < h1Dim; ++j) {
      int off = j * inDim;
      double sum =
          h1Base[j] +
          w1[off + 0] * eq +
          w1[off + 1] * eq2 +
          w1[off + 2] * win +
          w1[off + 3] * tie +
          w1[off + 4] * selfPct +
          w1[off + 5] * blk;
      h1Buf[j] = fastTanh(sum);
    }
    double out = b3;
    for (int k = 0; k < h2Dim; ++k) {
      double sum = b2[k];
      int off = k * h1Dim;
      for (int j = 0; j < h1Dim; ++j) sum += w2[off + j] * h1Buf[j];
      double act = fastTanh(sum);
      h2Buf[k] = act;
      out += w3[k] * act;
    }
    return clampd(out, -0.85, 0.85);
  }
};

struct FlatNode {
  uint8_t type;      // 0 = decision, 1 = fold, 2 = showdown/leaf
  uint8_t actor;     // 0 or 1
  uint8_t folder;    // 0 or 1
  double put0;
  double put1;
  int actStart;
  int actCount;
  std::vector<double> regretSum;
  std::vector<double> stratSum;
  std::vector<double> stratScratch;
};

struct SolverWorkspace {
  double cardMass[52];
  double winMass[52];
  double tieMass[52];
  double top15OppCard[52];
  double totK[1326];
  double winK[1326];
  double tieK[1326];
  double deltaLut[64];
  std::vector<std::vector<double>> reachBuf;
  std::vector<std::vector<double>> valBuf;
};

void computeFoldValues(
    const int16_t* liveCombos,
    int k,
    const double* oppReach,
    double payoff,
    double* outVals,
    SolverWorkspace& ws) {
  std::memset(ws.cardMass, 0, sizeof(ws.cardMass));
  double totalOpp = 0.0;
  for (int i = 0; i < k; ++i) {
    double w = oppReach[i];
    if (w == 0.0) continue;
    int c = liveCombos[i];
    totalOpp += w;
    ws.cardMass[COMBO_C1[c]] += w;
    ws.cardMass[COMBO_C2[c]] += w;
  }
  for (int i = 0; i < k; ++i) {
    int c = liveCombos[i];
    double tot = totalOpp - ws.cardMass[COMBO_C1[c]] - ws.cardMass[COMBO_C2[c]] + oppReach[i];
    outVals[i] = tot * payoff;
  }
}

void accumulateShowdown(
    const RankedView& view,
    const int16_t* liveCombos,
    const double* oppReach,
    double winPayoff,
    double tiePayoff,
    double lossPayoff,
    double* outVals,
    double scale,
    SolverWorkspace& ws) {
  int n = static_cast<int>(view.order.size());
  std::memset(ws.cardMass, 0, sizeof(ws.cardMass));
  std::memset(ws.winMass, 0, sizeof(ws.winMass));
  std::memset(ws.tieMass, 0, sizeof(ws.tieMass));

  double totalOpp = 0.0;
  for (int pos = 0; pos < n; ++pos) {
    int idx = view.order[pos];
    double w = oppReach[idx];
    if (w == 0.0) continue;
    int c = liveCombos[idx];
    totalOpp += w;
    ws.cardMass[COMBO_C1[c]] += w;
    ws.cardMass[COMBO_C2[c]] += w;
  }

  double winM = 0.0;
  int gc = static_cast<int>(view.gStart.size());
  for (int g = 0; g < gc; ++g) {
    int gs = view.gStart[g];
    int ge = view.gEnd[g];
    double tieM = 0.0;
    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      double w = oppReach[idx];
      if (w == 0.0) continue;
      int c = liveCombos[idx];
      tieM += w;
      ws.tieMass[COMBO_C1[c]] += w;
      ws.tieMass[COMBO_C2[c]] += w;
    }

    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      int c = liveCombos[idx];
      int a = COMBO_C1[c];
      int b = COMBO_C2[c];
      double selfW = oppReach[idx];
      double tot = totalOpp - ws.cardMass[a] - ws.cardMass[b] + selfW;
      double win = winM - ws.winMass[a] - ws.winMass[b];
      double tie = tieM - ws.tieMass[a] - ws.tieMass[b] + selfW;
      double loss = tot - win - tie;
      outVals[idx] += scale * (win * winPayoff + tie * tiePayoff + loss * lossPayoff);
    }

    winM += tieM;
    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      double w = oppReach[idx];
      if (w == 0.0) continue;
      int c = liveCombos[idx];
      ws.winMass[COMBO_C1[c]] += w;
      ws.winMass[COMBO_C2[c]] += w;
      ws.tieMass[COMBO_C1[c]] = 0.0;
      ws.tieMass[COMBO_C2[c]] = 0.0;
    }
  }
}

// Evaluates depth-limited leaf using neural value net + optional Modicum/Pluribus
// multi-continuation portfolio blend (conservative tilt against aggressive/passive continuations).
void accumulateValueNetLeaf(
    const RankedView& view,
    const int16_t* liveCombos,
    const double* selfReach,
    const double* oppReach,
    double curPot,
    double actorPut,
    double effStackRem,
    double isIp,
    FlatValueNet& net,
    double multiContWeight,
    double* outVals,
    double scale,
    SolverWorkspace& ws) {
  int n = static_cast<int>(view.order.size());
  std::memset(ws.cardMass, 0, sizeof(ws.cardMass));
  std::memset(ws.winMass, 0, sizeof(ws.winMass));
  std::memset(ws.tieMass, 0, sizeof(ws.tieMass));
  std::memset(ws.top15OppCard, 0, sizeof(ws.top15OppCard));

  double totalOpp = 0.0;
  double totalSelf = 0.0;
  for (int pos = 0; pos < n; ++pos) {
    int idx = view.order[pos];
    double w = oppReach[idx];
    if (w > 0.0) {
      int c = liveCombos[idx];
      totalOpp += w;
      ws.cardMass[COMBO_C1[c]] += w;
      ws.cardMass[COMBO_C2[c]] += w;
    }
    totalSelf += selfReach[idx];
  }

  double invTotalSelf = totalSelf > 1e-12 ? 1.0 / totalSelf : 0.0;
  double invTotalOpp = totalOpp > 1e-12 ? 1.0 / totalOpp : 0.0;
  int top15StartPos = static_cast<int>(n * 0.85);
  double selfTop15 = 0.0;
  double oppTop15 = 0.0;
  double winM = 0.0;
  double eqWeighted = 0.0;
  double weightSum = 0.0;

  int gc = static_cast<int>(view.gStart.size());
  for (int g = 0; g < gc; ++g) {
    int gs = view.gStart[g];
    int ge = view.gEnd[g];
    double tieM = 0.0;
    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      double w = oppReach[idx];
      if (w > 0.0) {
        int c = liveCombos[idx];
        tieM += w;
        ws.tieMass[COMBO_C1[c]] += w;
        ws.tieMass[COMBO_C2[c]] += w;
      }
      if (pos >= top15StartPos) {
        selfTop15 += selfReach[idx];
        if (w > 0.0) {
          oppTop15 += w;
          int c = liveCombos[idx];
          ws.top15OppCard[COMBO_C1[c]] += w;
          ws.top15OppCard[COMBO_C2[c]] += w;
        }
      }
    }

    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      int c = liveCombos[idx];
      int a = COMBO_C1[c];
      int b = COMBO_C2[c];
      double selfW = oppReach[idx];
      double tot = totalOpp - ws.cardMass[a] - ws.cardMass[b] + selfW;
      double win = winM - ws.winMass[a] - ws.winMass[b];
      double tie = tieM - ws.tieMass[a] - ws.tieMass[b] + selfW;
      ws.totK[idx] = tot;
      ws.winK[idx] = win;
      ws.tieK[idx] = tie;
      if (tot > 1e-12 && selfReach[idx] > 0.0) {
        eqWeighted += selfReach[idx] * ((win + 0.5 * tie) / tot);
        weightSum += selfReach[idx];
      }
    }

    winM += tieM;
    for (int pos = gs; pos < ge; ++pos) {
      int idx = view.order[pos];
      double w = oppReach[idx];
      if (w > 0.0) {
        int c = liveCombos[idx];
        ws.winMass[COMBO_C1[c]] += w;
        ws.winMass[COMBO_C2[c]] += w;
        ws.tieMass[COMBO_C1[c]] = 0.0;
        ws.tieMass[COMBO_C2[c]] = 0.0;
      }
    }
  }

  double spr = effStackRem / std::max(1.0, curPot);
  double sprScale = std::min(1.0, spr / 0.25);
  double sprNorm = std::log1p(std::min(12.0, spr)) / std::log1p(12.0);
  double rangeAdv = clampd((weightSum > 1e-12 ? eqWeighted / weightSum : 0.5) - 0.5, -0.5, 0.5);
  double sTopF = clampd(selfTop15 * invTotalSelf, 0.0, 1.0);
  double oTopF = clampd(oppTop15 * invTotalOpp, 0.0, 1.0);
  double nutAdv = clampd(sTopF - oTopF, -1.0, 1.0);
  double invOppTop15 = oppTop15 > 1e-12 ? 1.0 / oppTop15 : 0.0;

  net.prepareContext(sprNorm, isIp, rangeAdv, nutAdv, sTopF, oTopF, view.tex);

  if (sprScale > 1e-4) {
    for (int eb = 0; eb < 16; ++eb) {
      double eqMid = (eb + 0.5) / 16.0;
      for (int bb = 0; bb < 2; ++bb) {
        double blkMid = (bb + 0.5) * 0.5;
        double dBase = sprScale * net.predictDelta(eqMid, eqMid, 0.01, eqMid, blkMid);
        if (multiContWeight > 1e-4) {
          // Multi-continuation leaf robustness (Modicum/Pluribus style):
          // Blend equilibrium continuation with conservative fold-heavy & call/raise-heavy leaf perturbations
          double polar = (eqMid - 0.5);
          double dFoldBiased = dBase + 0.08 * sprScale * (0.5 - std::abs(polar)) * (isIp > 0.5 ? 1.0 : -0.6);
          double dRaiseBiased = dBase + 0.10 * sprScale * (polar * (2.0 * std::abs(polar)));
          double worstCont = std::min(dBase, std::min(dFoldBiased, dRaiseBiased));
          dBase = (1.0 - multiContWeight) * dBase + multiContWeight * worstCont;
        }
        ws.deltaLut[eb * 2 + bb] = dBase;
      }
    }
  } else {
    std::memset(ws.deltaLut, 0, sizeof(double) * 32);
  }

  double maxExtra = std::min(1.25, spr);
  for (int pos = 0; pos < n; ++pos) {
    int idx = view.order[pos];
    double tot = ws.totK[idx];
    if (tot <= 1e-12) continue;
    double eq = (ws.winK[idx] + 0.5 * ws.tieK[idx]) / tot;
    double delta = 0.0;
    if (sprScale > 1e-4) {
      int c = liveCombos[idx];
      double blocked = (ws.top15OppCard[COMBO_C1[c]] + ws.top15OppCard[COMBO_C2[c]]) * invOppTop15;
      int eb = std::min(15, std::max(0, static_cast<int>(eq * 16.0)));
      int bb = blocked >= 0.5 ? 1 : 0;
      delta = ws.deltaLut[eb * 2 + bb];
    }
    double evFrac = clampd(eq + delta, -maxExtra, 1.0 + maxExtra);
    outVals[idx] += scale * tot * (evFrac * curPot - actorPut);
  }
}

void applyRnrBias(
    double* strategy,
    const uint8_t* actionKinds,
    int actStart,
    int m,
    int k,
    double foldShift,
    double raiseShift,
    double strength) {
  if (m < 2 || strength <= 1e-6) return;
  int foldIdx = -1, callIdx = -1, raiseCount = 0;
  for (int a = 0; a < m; ++a) {
    uint8_t kd = actionKinds[actStart + a];
    if (kd == 0) foldIdx = a;
    else if (kd == 1 || kd == 2) callIdx = a;
    else if (kd == 3) raiseCount++;
  }
  for (int i = 0; i < k; ++i) {
    int base = i * m;
    double sum = 0.0;
    for (int a = 0; a < m; ++a) {
      double p = strategy[base + a];
      uint8_t kd = actionKinds[actStart + a];
      if (kd == 0 && foldIdx >= 0) {
        double edge = (p > 0.02 && p < 0.98) ? 1.0 : 0.25;
        p = std::max(0.0, p + strength * foldShift * edge);
      } else if (kd == 3 && raiseCount > 0) {
        p = std::max(0.0, p + (strength * raiseShift) / raiseCount);
      } else if ((kd == 1 || kd == 2) && callIdx >= 0) {
        p = std::max(0.0, p - strength * (foldShift * 0.65 + raiseShift * 0.5));
      }
      strategy[base + a] = p;
      sum += p;
    }
    if (sum > 1e-12) {
      double inv = 1.0 / sum;
      for (int a = 0; a < m; ++a) strategy[base + a] *= inv;
    } else {
      double u = 1.0 / m;
      for (int a = 0; a < m; ++a) strategy[base + a] = u;
    }
  }
}

struct SolveContext {
  std::vector<FlatNode> nodes;
  std::vector<int> childNode;
  std::vector<uint8_t> actionKind; // 0=fold, 1=check, 2=call, 3=raise
  const int16_t* liveCombos;
  int k;
  double pot0;
  double stack0;
  double stack1;
  bool heroIsIp;
  double runoutNorm; // 1.0 for river, 46/44 for turn, (47*46)/(45*44) for flop
  std::vector<RankedView> views;
  FlatValueNet valNet;
  double multiContWeight;
  bool hasRnr;
  double rnrFoldShift;
  double rnrRaiseShift;
  double rnrStrength;
  // Safe nested resolving gadget game: opponent's alternative value per combo at root
  bool useSafeGadget;
  std::vector<double> gadgetCbv1;
  std::vector<double> gadgetRegret;  // length 2*k (0=enter, 1=take_alt)
  std::vector<double> gadgetStratSum;
  SolverWorkspace ws;

  void traverse(
      int nodeIdx,
      int depth,
      const double* reach0,
      const double* reach1,
      int traverser,
      double iterW,
      double posDisc,
      double negDisc,
      double* outVals) {
    FlatNode& node = nodes[nodeIdx];
    std::memset(outVals, 0, sizeof(double) * k);

    if (node.type == 1) {
      const double* oppR = traverser == 0 ? reach1 : reach0;
      int winner = node.folder == 0 ? 1 : 0;
      double payoff = traverser == winner
          ? pot0 + (traverser == 0 ? node.put1 : node.put0)
          : -(traverser == 0 ? node.put0 : node.put1);
      computeFoldValues(liveCombos, k, oppR, payoff, outVals, ws);
      return;
    }

    if (node.type == 2) {
      const double* selfR = traverser == 0 ? reach0 : reach1;
      const double* oppR = traverser == 0 ? reach1 : reach0;
      double scale = runoutNorm / std::max(1, static_cast<int>(views.size()));
      if (valNet.enabled) {
        double heroPut = traverser == 0 ? node.put0 : node.put1;
        double curPot = pot0 + node.put0 + node.put1;
        double rem0 = std::max(0.0, stack0 - node.put0);
        double rem1 = std::max(0.0, stack1 - node.put1);
        double effRem = std::min(rem0, rem1);
        double isIp = traverser == 0 ? (heroIsIp ? 1.0 : 0.0) : (heroIsIp ? 0.0 : 1.0);
        for (const auto& v : views) {
          accumulateValueNetLeaf(
              v, liveCombos, selfR, oppR, curPot, heroPut, effRem, isIp,
              valNet, multiContWeight, outVals, scale, ws);
        }
      } else {
        double heroPut = traverser == 0 ? node.put0 : node.put1;
        double oppPut = traverser == 0 ? node.put1 : node.put0;
        double winP = pot0 + oppPut;
        double tieP = 0.5 * (pot0 + oppPut - heroPut);
        double lossP = -heroPut;
        for (const auto& v : views) {
          accumulateShowdown(v, liveCombos, oppR, winP, tieP, lossP, outVals, scale, ws);
        }
      }
      return;
    }

    int m = node.actCount;
    double* reg = node.regretSum.data();
    double* sSum = node.stratSum.data();
    double* strat = node.stratScratch.data();

    for (int i = 0; i < k; ++i) {
      int base = i * m;
      double posSum = 0.0;
      for (int a = 0; a < m; ++a) {
        if (reg[base + a] > 0.0) posSum += reg[base + a];
      }
      if (posSum > 1e-12) {
        double inv = 1.0 / posSum;
        for (int a = 0; a < m; ++a) {
          strat[base + a] = reg[base + a] > 0.0 ? reg[base + a] * inv : 0.0;
        }
      } else {
        double u = 1.0 / m;
        for (int a = 0; a < m; ++a) strat[base + a] = u;
      }
    }

    if (node.actor == 1 && hasRnr) {
      applyRnrBias(strat, actionKind.data(), node.actStart, m, k, rnrFoldShift, rnrRaiseShift, rnrStrength);
    }

    const double* actorReach = node.actor == 0 ? reach0 : reach1;
    if (static_cast<int>(ws.reachBuf.size()) <= depth + 1) {
      ws.reachBuf.resize(depth + 4, std::vector<double>(k));
      ws.valBuf.resize(depth + 4, std::vector<double>(k * 8));
    }
    double* nextReach = ws.reachBuf[depth].data();
    double* childValsFlat = ws.valBuf[depth].data();
    if (static_cast<int>(ws.valBuf[depth].size()) < m * k) {
      ws.valBuf[depth].resize(m * k);
      childValsFlat = ws.valBuf[depth].data();
    }

    for (int a = 0; a < m; ++a) {
      for (int i = 0; i < k; ++i) {
        nextReach[i] = actorReach[i] * strat[i * m + a];
      }
      double* cv = childValsFlat + a * k;
      int ch = childNode[node.actStart + a];
      traverse(
          ch,
          depth + 1,
          node.actor == 0 ? nextReach : reach0,
          node.actor == 1 ? nextReach : reach1,
          traverser,
          iterW,
          posDisc,
          negDisc,
          cv);
    }

    if (node.actor == traverser) {
      for (int i = 0; i < k; ++i) {
        int base = i * m;
        double nodeV = 0.0;
        for (int a = 0; a < m; ++a) {
          nodeV += strat[base + a] * childValsFlat[a * k + i];
        }
        outVals[i] = nodeV;
        double wSelf = actorReach[i];
        for (int a = 0; a < m; ++a) {
          double oldR = reg[base + a];
          double disc = oldR >= 0.0 ? posDisc : negDisc;
          reg[base + a] = oldR * disc + (childValsFlat[a * k + i] - nodeV);
          sSum[base + a] += iterW * wSelf * strat[base + a];
        }
      }
    } else {
      for (int a = 0; a < m; ++a) {
        const double* cv = childValsFlat + a * k;
        for (int i = 0; i < k; ++i) outVals[i] += cv[i];
      }
    }
  }

  // Safe Gadget root wrapper: Villain (player 1) chooses for each combo whether to ENTER
  // the subgame or TAKE alternative counterfactual value gadgetCbv1[i].
  void traverseWithGadget(
      const double* reach0,
      const double* reach1,
      int traverser,
      double iterW,
      double posDisc,
      double negDisc,
      double* outVals) {
    if (!useSafeGadget) {
      traverse(0, 0, reach0, reach1, traverser, iterW, posDisc, negDisc, outVals);
      return;
    }

    std::vector<double> pEnter(k);
    std::vector<double> effReach1(k);
    for (int i = 0; i < k; ++i) {
      double r0 = std::max(0.0, gadgetRegret[i * 2 + 0]);
      double r1 = std::max(0.0, gadgetRegret[i * 2 + 1]);
      double s = r0 + r1;
      double pe = s > 1e-12 ? (r0 / s) : 0.75;
      // Keep a tiny exploration floor so subgame never collapses to zero mass
      pe = clampd(pe, 0.05, 1.0);
      pEnter[i] = pe;
      effReach1[i] = reach1[i] * pe;
    }

    std::vector<double> subVals(k, 0.0);
    traverse(0, 0, reach0, effReach1.data(), traverser, iterW, posDisc, negDisc, subVals.data());

    if (traverser == 1) {
      for (int i = 0; i < k; ++i) {
        double vEnter = subVals[i];
        double vAlt = gadgetCbv1[i];
        double pe = pEnter[i];
        double pa = 1.0 - pe;
        double nodeV = pe * vEnter + pa * vAlt;
        outVals[i] = nodeV;
        double oldR0 = gadgetRegret[i * 2 + 0];
        double oldR1 = gadgetRegret[i * 2 + 1];
        gadgetRegret[i * 2 + 0] = oldR0 * (oldR0 >= 0.0 ? posDisc : negDisc) + (vEnter - nodeV);
        gadgetRegret[i * 2 + 1] = oldR1 * (oldR1 >= 0.0 ? posDisc : negDisc) + (vAlt - nodeV);
        gadgetStratSum[i * 2 + 0] += iterW * reach1[i] * pe;
        gadgetStratSum[i * 2 + 1] += iterW * reach1[i] * pa;
      }
    } else {
      for (int i = 0; i < k; ++i) outVals[i] = subVals[i];
    }
  }

  void evalAvgStrategy(
      int nodeIdx,
      int depth,
      const double* reach0,
      const double* reach1,
      int player,
      double* outVals) {
    FlatNode& node = nodes[nodeIdx];
    std::memset(outVals, 0, sizeof(double) * k);

    if (node.type == 1) {
      const double* oppR = player == 0 ? reach1 : reach0;
      int winner = node.folder == 0 ? 1 : 0;
      double payoff = player == winner
          ? pot0 + (player == 0 ? node.put1 : node.put0)
          : -(player == 0 ? node.put0 : node.put1);
      computeFoldValues(liveCombos, k, oppR, payoff, outVals, ws);
      return;
    }

    if (node.type == 2) {
      const double* selfR = player == 0 ? reach0 : reach1;
      const double* oppR = player == 0 ? reach1 : reach0;
      double scale = runoutNorm / std::max(1, static_cast<int>(views.size()));
      if (valNet.enabled) {
        double heroPut = player == 0 ? node.put0 : node.put1;
        double curPot = pot0 + node.put0 + node.put1;
        double rem0 = std::max(0.0, stack0 - node.put0);
        double rem1 = std::max(0.0, stack1 - node.put1);
        double effRem = std::min(rem0, rem1);
        double isIp = player == 0 ? (heroIsIp ? 1.0 : 0.0) : (heroIsIp ? 0.0 : 1.0);
        for (const auto& v : views) {
          accumulateValueNetLeaf(
              v, liveCombos, selfR, oppR, curPot, heroPut, effRem, isIp,
              valNet, multiContWeight, outVals, scale, ws);
        }
      } else {
        double heroPut = player == 0 ? node.put0 : node.put1;
        double oppPut = player == 0 ? node.put1 : node.put0;
        double winP = pot0 + oppPut;
        double tieP = 0.5 * (pot0 + oppPut - heroPut);
        double lossP = -heroPut;
        for (const auto& v : views) {
          accumulateShowdown(v, liveCombos, oppR, winP, tieP, lossP, outVals, scale, ws);
        }
      }
      return;
    }

    int m = node.actCount;
    const double* sSum = node.stratSum.data();
    double* avg = node.stratScratch.data();

    for (int i = 0; i < k; ++i) {
      int base = i * m;
      double sum = 0.0;
      for (int a = 0; a < m; ++a) sum += std::max(0.0, sSum[base + a]);
      if (sum > 1e-12) {
        double inv = 1.0 / sum;
        for (int a = 0; a < m; ++a) avg[base + a] = std::max(0.0, sSum[base + a]) * inv;
      } else {
        double u = 1.0 / m;
        for (int a = 0; a < m; ++a) avg[base + a] = u;
      }
    }

    if (node.actor == 1 && hasRnr) {
      applyRnrBias(avg, actionKind.data(), node.actStart, m, k, rnrFoldShift, rnrRaiseShift, rnrStrength);
    }

    const double* actorReach = node.actor == 0 ? reach0 : reach1;
    if (static_cast<int>(ws.reachBuf.size()) <= depth + 1) {
      ws.reachBuf.resize(depth + 4, std::vector<double>(k));
      ws.valBuf.resize(depth + 4, std::vector<double>(k));
    }
    double* nextReach = ws.reachBuf[depth].data();
    std::vector<double> cv(k);

    for (int a = 0; a < m; ++a) {
      for (int i = 0; i < k; ++i) nextReach[i] = actorReach[i] * avg[i * m + a];
      evalAvgStrategy(
          childNode[node.actStart + a],
          depth + 1,
          node.actor == 0 ? nextReach : reach0,
          node.actor == 1 ? nextReach : reach1,
          player,
          cv.data());
      if (node.actor == player) {
        for (int i = 0; i < k; ++i) outVals[i] += avg[i * m + a] * cv[i];
      } else {
        for (int i = 0; i < k; ++i) outVals[i] += cv[i];
      }
    }
  }
};

// Helper to extract typed array pointer
template <typename T>
bool getTypedArray(napi_env env, napi_value val, T*& data, size_t& len) {
  napi_typedarray_type type;
  napi_value ab;
  size_t byteOffset = 0;
  void* raw = nullptr;
  if (napi_get_typedarray_info(env, val, &type, &len, &raw, &ab, &byteOffset) != napi_ok) {
    return false;
  }
  data = static_cast<T*>(raw);
  return true;
}

napi_value getProp(napi_env env, napi_value obj, const char* name) {
  napi_value v = nullptr;
  napi_get_named_property(env, obj, name, &v);
  return v;
}

double getPropDouble(napi_env env, napi_value obj, const char* name, double def = 0.0) {
  napi_value v = getProp(env, obj, name);
  if (!v) return def;
  napi_valuetype t;
  napi_typeof(env, v, &t);
  if (t != napi_number) return def;
  double out = def;
  napi_get_value_double(env, v, &out);
  return out;
}

int32_t getPropInt(napi_env env, napi_value obj, const char* name, int32_t def = 0) {
  return static_cast<int32_t>(getPropDouble(env, obj, name, static_cast<double>(def)));
}

bool getPropBool(napi_env env, napi_value obj, const char* name, bool def = false) {
  napi_value v = getProp(env, obj, name);
  if (!v) return def;
  napi_valuetype t;
  napi_typeof(env, v, &t);
  if (t != napi_boolean) return def;
  bool out = def;
  napi_get_value_bool(env, v, &out);
  return out;
}

// N-API: evalHand(Int32Array cards) -> number
napi_value NapiEvalHand(napi_env env, napi_callback_info info) {
  ensureLuts();
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  int32_t* cards = nullptr;
  size_t len = 0;
  if (argc < 1 || !getTypedArray(env, args[0], cards, len) || len < 5 || len > 7) {
    napi_throw_error(env, nullptr, "evalHand requires Int32Array of length 5..7");
    return nullptr;
  }
  int32_t score = evalCards(cards, static_cast<int>(len));
  napi_value res;
  napi_create_int32(env, score, &res);
  return res;
}

// N-API: solveSubgame(configObj) -> { rootStratSum, heroActionEvs, ev0, ev1, gadgetEnterProb }
napi_value NapiSolveSubgame(napi_env env, napi_callback_info info) {
  ensureLuts();
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_error(env, nullptr, "solveSubgame requires config object");
    return nullptr;
  }
  napi_value cfg = args[0];

  uint8_t* nodeType = nullptr; size_t numNodes = 0;
  uint8_t* nodeActor = nullptr; size_t tmpLen = 0;
  uint8_t* nodeFolder = nullptr;
  double* nodePut0 = nullptr;
  double* nodePut1 = nullptr;
  int32_t* nodeActStart = nullptr;
  int32_t* nodeActCount = nullptr;
  int32_t* childNode = nullptr; size_t numActions = 0;
  uint8_t* actionKind = nullptr;
  int16_t* liveCombos = nullptr; size_t kSize = 0;
  double* range0 = nullptr;
  double* range1 = nullptr;
  int32_t* boardPrefix = nullptr; size_t boardLen = 0;
  int32_t* runoutCards = nullptr; size_t runoutLen = 0;

  getTypedArray(env, getProp(env, cfg, "nodeType"), nodeType, numNodes);
  getTypedArray(env, getProp(env, cfg, "nodeActor"), nodeActor, tmpLen);
  getTypedArray(env, getProp(env, cfg, "nodeFolder"), nodeFolder, tmpLen);
  getTypedArray(env, getProp(env, cfg, "nodePut0"), nodePut0, tmpLen);
  getTypedArray(env, getProp(env, cfg, "nodePut1"), nodePut1, tmpLen);
  getTypedArray(env, getProp(env, cfg, "nodeActStart"), nodeActStart, tmpLen);
  getTypedArray(env, getProp(env, cfg, "nodeActCount"), nodeActCount, tmpLen);
  getTypedArray(env, getProp(env, cfg, "childNode"), childNode, numActions);
  getTypedArray(env, getProp(env, cfg, "actionKind"), actionKind, tmpLen);
  getTypedArray(env, getProp(env, cfg, "liveCombos"), liveCombos, kSize);
  getTypedArray(env, getProp(env, cfg, "range0"), range0, tmpLen);
  getTypedArray(env, getProp(env, cfg, "range1"), range1, tmpLen);
  getTypedArray(env, getProp(env, cfg, "boardPrefix"), boardPrefix, boardLen);
  getTypedArray(env, getProp(env, cfg, "runoutCards"), runoutCards, runoutLen);

  int k = static_cast<int>(kSize);
  int iters = getPropInt(env, cfg, "iters", 32);
  int heroLiveIdx = getPropInt(env, cfg, "heroLiveIdx", -1);
  bool computeFullEv = getPropBool(env, cfg, "computeFullEv", false);
  bool useSafeGadget = getPropBool(env, cfg, "useSafeGadget", false);
  double gadgetSafetyMargin = getPropDouble(env, cfg, "gadgetSafetyMargin", 0.0);

  SolveContext ctx;
  ctx.liveCombos = liveCombos;
  ctx.k = k;
  ctx.pot0 = getPropDouble(env, cfg, "pot0", 20.0);
  ctx.stack0 = getPropDouble(env, cfg, "stack0", 1000.0);
  ctx.stack1 = getPropDouble(env, cfg, "stack1", 1000.0);
  ctx.heroIsIp = getPropBool(env, cfg, "heroIsIp", true);
  ctx.runoutNorm = getPropDouble(env, cfg, "runoutNorm", 1.0);
  ctx.multiContWeight = getPropDouble(env, cfg, "multiContWeight", 0.0);
  ctx.hasRnr = getPropBool(env, cfg, "hasRnr", false);
  ctx.rnrFoldShift = getPropDouble(env, cfg, "rnrFoldShift", 0.0);
  ctx.rnrRaiseShift = getPropDouble(env, cfg, "rnrRaiseShift", 0.0);
  ctx.rnrStrength = getPropDouble(env, cfg, "rnrStrength", 0.0);
  ctx.useSafeGadget = false;

  ctx.nodes.resize(numNodes);
  for (size_t n = 0; n < numNodes; ++n) {
    FlatNode& fn = ctx.nodes[n];
    fn.type = nodeType[n];
    fn.actor = nodeActor[n];
    fn.folder = nodeFolder[n];
    fn.put0 = nodePut0[n];
    fn.put1 = nodePut1[n];
    fn.actStart = nodeActStart[n];
    fn.actCount = nodeActCount[n];
    if (fn.type == 0) {
      fn.regretSum.assign(k * fn.actCount, 0.0);
      fn.stratSum.assign(k * fn.actCount, 0.0);
      fn.stratScratch.assign(k * fn.actCount, 0.0);
    }
  }
  ctx.childNode.assign(childNode, childNode + numActions);
  ctx.actionKind.assign(actionKind, actionKind + numActions);

  // Optional ValueNet weights
  napi_value vnVal = getProp(env, cfg, "valueNet");
  napi_valuetype vnType;
  if (vnVal && napi_typeof(env, vnVal, &vnType) == napi_ok && vnType == napi_object) {
    double* w1 = nullptr; double* b1 = nullptr;
    double* w2 = nullptr; double* b2 = nullptr; double* w3 = nullptr;
    size_t l = 0;
    if (getTypedArray(env, getProp(env, vnVal, "w1"), w1, l) &&
        getTypedArray(env, getProp(env, vnVal, "b1"), b1, l) &&
        getTypedArray(env, getProp(env, vnVal, "w2"), w2, l) &&
        getTypedArray(env, getProp(env, vnVal, "b2"), b2, l) &&
        getTypedArray(env, getProp(env, vnVal, "w3"), w3, l)) {
      ctx.valNet.enabled = true;
      ctx.valNet.inDim = getPropInt(env, vnVal, "inDim", 16);
      ctx.valNet.h1Dim = getPropInt(env, vnVal, "h1Dim", 32);
      ctx.valNet.h2Dim = getPropInt(env, vnVal, "h2Dim", 20);
      ctx.valNet.w1 = w1;
      ctx.valNet.b1 = b1;
      ctx.valNet.w2 = w2;
      ctx.valNet.b2 = b2;
      ctx.valNet.w3 = w3;
      ctx.valNet.b3 = getPropDouble(env, vnVal, "b3", 0.0);
    }
  }

  // Build ranked views (River = 1 view, Turn = runoutLen views, Flop = runoutLen/2 pairs or runoutLen 1-card turn views)
  int runoutStride = getPropInt(env, cfg, "runoutStride", 1);
  if (runoutLen == 0) {
    ctx.views.resize(1);
    buildRankedView(liveCombos, k, boardPrefix, static_cast<int>(boardLen), -1, -1, ctx.views[0]);
  } else {
    int numViews = static_cast<int>(runoutLen) / std::max(1, runoutStride);
    ctx.views.resize(numViews);
    int bBuf[7];
    for (size_t i = 0; i < boardLen; ++i) bBuf[i] = boardPrefix[i];
    for (int v = 0; v < numViews; ++v) {
      int d1 = runoutCards[v * runoutStride];
      int d2 = runoutStride >= 2 ? runoutCards[v * runoutStride + 1] : -1;
      bBuf[boardLen] = d1;
      if (d2 >= 0) bBuf[boardLen + 1] = d2;
      buildRankedView(
          liveCombos, k, bBuf, static_cast<int>(boardLen) + runoutStride, d1, d2, ctx.views[v]);
    }
  }

  ctx.ws.reachBuf.resize(12, std::vector<double>(k));
  ctx.ws.valBuf.resize(12, std::vector<double>(k * 8));

  std::vector<double> tmpVals(k);

  // Safe Nested Subgame Solving (Gadget Game / Margin Preservation):
  // If cbv1 is provided OR useSafeGadget is enabled without external cbv1:
  // Compute baseline equilibrium CBV for Villain using a fast warm-up pass (or use provided cbv1),
  // then re-solve with the gadget alternative branch so Villain's counterfactual value cannot be
  // exploited into an inconsistent off-equilibrium range!
  double* extCbv1 = nullptr;
  size_t extCbvLen = 0;
  napi_value cbvVal = getProp(env, cfg, "cbv1");
  bool hasExtCbv = cbvVal && getTypedArray(env, cbvVal, extCbv1, extCbvLen) && static_cast<int>(extCbvLen) == k;

  if (useSafeGadget) {
    ctx.gadgetCbv1.resize(k, 0.0);
    if (hasExtCbv) {
      for (int i = 0; i < k; ++i) ctx.gadgetCbv1[i] = extCbv1[i] + gadgetSafetyMargin;
    } else {
      // Estimate blueprint baseline CBV1 via 6-iter un-biased equilibrium warm-up
      bool savedRnr = ctx.hasRnr;
      ctx.hasRnr = false;
      int warmIters = std::max(4, std::min(8, iters / 3));
      for (int t = 1; t <= warmIters; ++t) {
        double tp = std::pow(static_cast<double>(t), 1.5);
        double posD = tp / (tp + 1.0);
        double w = static_cast<double>(t * t);
        ctx.traverse(0, 0, range0, range1, 0, w, posD, 0.0, tmpVals.data());
        ctx.traverse(0, 0, range0, range1, 1, w, posD, 0.0, tmpVals.data());
      }
      ctx.evalAvgStrategy(0, 0, range0, range1, 1, ctx.gadgetCbv1.data());
      for (int i = 0; i < k; ++i) ctx.gadgetCbv1[i] += gadgetSafetyMargin;
      // Reset tables for safe gadget re-solve
      for (auto& fn : ctx.nodes) {
        if (fn.type == 0) {
          std::fill(fn.regretSum.begin(), fn.regretSum.end(), 0.0);
          std::fill(fn.stratSum.begin(), fn.stratSum.end(), 0.0);
        }
      }
      ctx.hasRnr = savedRnr;
    }
    ctx.useSafeGadget = true;
    ctx.gadgetRegret.assign(2 * k, 0.0);
    ctx.gadgetStratSum.assign(2 * k, 0.0);
  }

  for (int t = 1; t <= iters; ++t) {
    double tp = std::pow(static_cast<double>(t), 1.5);
    double posD = tp / (tp + 1.0);
    double w = static_cast<double>(t * t);
    ctx.traverseWithGadget(range0, range1, 0, w, posD, 0.0, tmpVals.data());
    ctx.traverseWithGadget(range0, range1, 1, w, posD, 0.0, tmpVals.data());
  }

  // Build effective opponent reach under safe gadget average strategy (if enabled)
  std::vector<double> finalReach1(range1, range1 + k);
  std::vector<double> gadgetEnterProb(k, 1.0);
  if (ctx.useSafeGadget) {
    for (int i = 0; i < k; ++i) {
      double s0 = std::max(0.0, ctx.gadgetStratSum[i * 2 + 0]);
      double s1 = std::max(0.0, ctx.gadgetStratSum[i * 2 + 1]);
      double tot = s0 + s1;
      double pe = tot > 1e-12 ? clampd(s0 / tot, 0.1, 1.0) : 1.0;
      gadgetEnterProb[i] = pe;
      // Blend gadget reach with public belief reach for smooth EV estimation
      finalReach1[i] = range1[i] * (0.5 + 0.5 * pe);
    }
  }

  napi_value result;
  napi_create_object(env, &result);

  // Return root stratSum for heroLiveIdx (or full root stratSum)
  int rootM = ctx.nodes[0].actCount;
  if (heroLiveIdx >= 0 && heroLiveIdx < k) {
    napi_value probsArr, evsArr;
    napi_create_array_with_length(env, rootM, &probsArr);
    napi_create_array_with_length(env, rootM, &evsArr);

    double sumW = 0.0;
    int base = heroLiveIdx * rootM;
    for (int a = 0; a < rootM; ++a) sumW += std::max(0.0, ctx.nodes[0].stratSum[base + a]);

    int heroCombo = liveCombos[heroLiveIdx];
    int hc1 = COMBO_C1[heroCombo], hc2 = COMBO_C2[heroCombo];
    double heroOppMass = 0.0;
    for (int i = 0; i < k; ++i) {
      int c = liveCombos[i];
      if (COMBO_C1[c] == hc1 || COMBO_C1[c] == hc2 || COMBO_C2[c] == hc1 || COMBO_C2[c] == hc2) continue;
      heroOppMass += finalReach1[i];
    }
    double bb = getPropDouble(env, cfg, "bb", 2.0);
    double evNorm = std::max(1e-9, heroOppMass) * std::max(1.0, bb);

    std::vector<double> evBuf(k);
    for (int a = 0; a < rootM; ++a) {
      double p = sumW > 1e-12 ? std::max(0.0, ctx.nodes[0].stratSum[base + a]) / sumW : (1.0 / rootM);
      ctx.evalAvgStrategy(ctx.childNode[ctx.nodes[0].actStart + a], 0, range0, finalReach1.data(), 0, evBuf.data());
      double evBb = evBuf[heroLiveIdx] / evNorm;
      napi_value pv, evv;
      napi_create_double(env, p, &pv);
      napi_create_double(env, evBb, &evv);
      napi_set_element(env, probsArr, a, pv);
      napi_set_element(env, evsArr, a, evv);
    }
    napi_set_named_property(env, result, "heroProbs", probsArr);
    napi_set_named_property(env, result, "heroEvBb", evsArr);
  }

  if (computeFullEv) {
    std::vector<double> ev0(k), ev1(k);
    ctx.evalAvgStrategy(0, 0, range0, range1, 0, ev0.data());
    ctx.evalAvgStrategy(0, 0, range0, range1, 1, ev1.data());

    auto makeF64 = [&](const std::vector<double>& vec) -> napi_value {
      void* bufData = nullptr;
      napi_value ab, ta;
      napi_create_arraybuffer(env, vec.size() * sizeof(double), &bufData, &ab);
      std::memcpy(bufData, vec.data(), vec.size() * sizeof(double));
      napi_create_typedarray(env, napi_float64_array, vec.size(), ab, 0, &ta);
      return ta;
    };
    napi_set_named_property(env, result, "ev0", makeF64(ev0));
    napi_set_named_property(env, result, "ev1", makeF64(ev1));
  }

  return result;
}

napi_value Init(napi_env env, napi_value exports) {
  ensureLuts();
  napi_property_descriptor descs[] = {
      {"evalHand", nullptr, NapiEvalHand, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"solveSubgame", nullptr, NapiSolveSubgame, nullptr, nullptr, nullptr, napi_default, nullptr}
  };
  napi_define_properties(env, exports, 2, descs);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)

} // namespace
