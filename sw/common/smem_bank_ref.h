// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// Golden model of the H100-shaped shared memory: banked wavefronts, latency
// and atomic passes of one warp request. Shared by SimX, the testbenches and
// the host tests; shapes come from SmemCfg, never VX_config.h.

#include <sm_sram_sub.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <utility>
#include <vector>

namespace vortex {
namespace smem_bank_ref {

struct SmemCfg {
  uint32_t banks;        // power of two
  uint32_t bank_bytes;   // power of two
  uint32_t pipe;         // smem_pipe_stages
};

// Register stages a shared access passes outside the wavefront stage, from its
// issue to the dependent instruction's issue (VX_gpu_pkg LMEM_PIPE_OVERHEAD):
// issue, operand collection (+ routing between collectors), the LSU and its
// response, the local-memory switch, and the DLMEM address translation.
constexpr uint32_t smem_pipe_stages(uint32_t num_opcs, bool dlmem) {
  return 12 + ((num_opcs > 1) ? 1 : 0) + 2 + (dlmem ? 1 : 0);
}

namespace detail {

constexpr uint32_t MAX_LANES = 32;
// Bank words one lane can touch: an 8-B lane on 1-B banks.
constexpr uint32_t MAX_WORDS_PER_LANE = 8;

inline uint32_t lane_words(uint64_t addr, uint32_t access_bytes, uint32_t bank_bytes, uint64_t* out) {
  uint64_t first = addr / bank_bytes;
  uint64_t last  = (addr + access_bytes - 1) / bank_bytes;
  uint32_t n = 0;
  for (uint64_t w = first; w <= last && n < MAX_WORDS_PER_LANE; ++w) {
    out[n++] = w;
  }
  return n;
}

} // namespace detail

// D: the largest number of distinct bank words one bank serves, over every
// byte of every active lane; lanes on the same word count once (broadcast).
inline uint32_t smem_wavefronts(const uint64_t* addr, uint32_t lane_mask, uint32_t nlanes,
                                uint32_t access_bytes, const SmemCfg& cfg) {
  uint64_t words[detail::MAX_LANES * detail::MAX_WORDS_PER_LANE];
  uint32_t nwords = 0;
  for (uint32_t i = 0; i < nlanes && i < detail::MAX_LANES; ++i) {
    if (!((lane_mask >> i) & 1))
      continue;
    uint64_t lw[detail::MAX_WORDS_PER_LANE];
    uint32_t n = detail::lane_words(addr[i], access_bytes, cfg.bank_bytes, lw);
    for (uint32_t k = 0; k < n; ++k) {
      bool seen = false;
      for (uint32_t j = 0; j < nwords; ++j) {
        if (words[j] == lw[k]) { seen = true; break; }
      }
      if (!seen)
        words[nwords++] = lw[k];
    }
  }
  uint32_t d = 0;
  for (uint32_t b = 0; b < cfg.banks; ++b) {
    uint32_t cnt = 0;
    for (uint32_t j = 0; j < nwords; ++j) {
      if ((words[j] & (cfg.banks - 1)) == b)
        ++cnt;
    }
    if (cnt > d)
      d = cnt;
  }
  return d;
}

// The array's response register, after the wavefront stage's last cycle.
constexpr uint32_t SMEM_RSP_STAGES = 1;

// Dependent-chase time of a load served in `wavefronts` wavefronts: the
// stages, one cycle of the wavefront stage per wavefront (each reads its banks),
// and the response register.
inline uint32_t smem_load_latency(uint32_t wavefronts, const SmemCfg& cfg) {
  return cfg.pipe + ((wavefronts == 0) ? 1 : wavefronts) + SMEM_RSP_STAGES;
}

// Passes of a warp atomic on the AMO path: the most lane-updates one bank
// performs, every active lane counted (no broadcast), an 8-B lane in both of
// its banks. A CAS takes the same passes.
inline uint32_t smem_atom_passes(const uint64_t* addr, uint32_t lane_mask, uint32_t nlanes,
                                 uint32_t access_bytes, const SmemCfg& cfg) {
  uint32_t per_bank[256] = {0};
  uint32_t banks = (cfg.banks > 256) ? 256 : cfg.banks;
  for (uint32_t i = 0; i < nlanes && i < detail::MAX_LANES; ++i) {
    if (!((lane_mask >> i) & 1))
      continue;
    uint64_t lw[detail::MAX_WORDS_PER_LANE];
    uint32_t n = detail::lane_words(addr[i], access_bytes, cfg.bank_bytes, lw);
    for (uint32_t k = 0; k < n; ++k) {
      per_bank[lw[k] & (banks - 1)] += 1;
    }
  }
  uint32_t p = 0;
  for (uint32_t b = 0; b < banks; ++b) {
    if (per_bank[b] > p)
      p = per_bank[b];
  }
  return p;
}

// A CAS crosses the LSU path in two beats (swap values, then comparands); its
// passes start with the second beat, which the item takes while it holds the stage.
constexpr uint32_t SMEM_CAS_BEATS = 2;

// Wavefront-stage cycles of a warp atomic: one per AMO pass, and a CAS's
// comparand beat.
inline uint32_t smem_atom_stage_cycles(uint32_t passes, bool cas) {
  return ((passes == 0) ? 1 : passes) + (cas ? SMEM_CAS_BEATS - 1 : 0);
}

// Dependent-chase time of a warp atomic of `passes` AMO passes, from its first
// beat: as a load, the stage's cycles in place of the wavefronts (the old
// values leave with the pass's read).
inline uint32_t smem_atom_latency(uint32_t passes, const SmemCfg& cfg, bool cas = false) {
  return cfg.pipe + smem_atom_stage_cycles(passes, cas) + SMEM_RSP_STAGES;
}

// ---- The unified L1 / shared-memory array: rows, ports, AMO path, mbarrier ops ----

// Wavefronts of one warp access on the array: each lane reads or writes
// nbanks[i] consecutive banks from bank_lo[i] of row[i]; a bank serves one row
// per wavefront, lanes on the same {bank, row} share it. For a shared access
// row = word / banks, so this equals smem_wavefronts.
inline uint32_t sram_row_wavefronts(const uint32_t* row, const uint32_t* bank_lo, const uint32_t* nbanks,
                                    uint32_t lane_mask, uint32_t nlanes) {
  uint32_t bank[detail::MAX_LANES * detail::MAX_WORDS_PER_LANE];
  uint32_t brow[detail::MAX_LANES * detail::MAX_WORDS_PER_LANE];
  uint32_t n = 0;
  for (uint32_t i = 0; i < nlanes && i < detail::MAX_LANES; ++i) {
    if (!((lane_mask >> i) & 1))
      continue;
    for (uint32_t k = 0; k < nbanks[i] && k < detail::MAX_WORDS_PER_LANE; ++k) {
      uint32_t b = bank_lo[i] + k;
      bool seen = false;
      for (uint32_t j = 0; j < n; ++j) {
        if (bank[j] == b && brow[j] == row[i]) { seen = true; break; }
      }
      if (!seen) {
        bank[n] = b;
        brow[n] = row[i];
        ++n;
      }
    }
  }
  uint32_t d = 0;
  for (uint32_t j = 0; j < n; ++j) {
    uint32_t cnt = 0;
    for (uint32_t k = 0; k < n; ++k) {
      if (bank[k] == bank[j])
        ++cnt;
    }
    if (cnt > d)
      d = cnt;
  }
  return d;
}

enum SramRdClient  { RD_TCU, RD_DXA, RD_DSMEM, RD_AMO, RD_LSU, RD_N };
enum SramWrClient  { WR_L1FILL, WR_DXA, WR_DSMEM, WR_CPASYNC, WR_LSU, WR_N };
enum SramAmoClient { AMO_DXA, AMO_DSMEM, AMO_MBAR, AMO_LSU, AMO_N };
enum SramWfClass   { WF_SHARED, WF_GLOBAL, WF_N };
enum SramWfOp      { WF_READ, WF_WRITE, WF_AMO };

// The banks one access touches, the row in each and, for a write, its bytes.
struct BankRows {
  uint64_t mask = 0;
  std::array<uint16_t, 64> row{};
  std::array<uint8_t, 64> be{};

  void set(uint32_t bank, uint32_t r, uint32_t bytes = 0) {
    mask |= 1ull << bank;
    row[bank] = uint16_t(r);
    be[bank] = uint8_t(bytes);
  }
};

// The bank rows of each wavefront of one warp access to byte addresses: per
// bank the row of its first pending bank word, every pending word of that row
// with it. As many entries as smem_wavefronts.
inline std::vector<BankRows> sram_wavefront_rows(const uint64_t* addr, uint32_t lane_mask, uint32_t nlanes,
                                                 uint32_t access_bytes, const SmemCfg& cfg) {
  struct Word { uint32_t bank, row, be; };
  std::vector<Word> left;
  for (uint32_t i = 0; i < nlanes; ++i) {
    if (!((lane_mask >> i) & 1))
      continue;
    for (uint32_t k = 0; k < access_bytes; ++k) {
      const uint64_t w = (addr[i] + k) / cfg.bank_bytes;
      const uint32_t be = 1u << ((addr[i] + k) % cfg.bank_bytes);
      if (k != 0 && (addr[i] + k) % cfg.bank_bytes != 0)
        left.back().be |= be;
      else
        left.push_back({uint32_t(w % cfg.banks), uint32_t(w / cfg.banks), be});
    }
  }
  std::vector<BankRows> waves;
  while (!left.empty()) {
    BankRows w;
    for (auto& x : left) {
      if (!((w.mask >> x.bank) & 1))
        w.set(x.bank, x.row);
    }
    std::vector<Word> next;
    for (auto& x : left) {
      if (w.row[x.bank] == x.row)
        w.be[x.bank] |= uint8_t(x.be);
      else
        next.push_back(x);
    }
    waves.push_back(w);
    left.swap(next);
  }
  return waves;
}

// One lane-update of the AMO path: bank `bank`, and bank + 1 for an 8-B lane
// (nbanks = 2, even bank). The AMO units sit on even/odd bank pairs.
struct SramAmoLane {
  uint32_t bank;
  uint32_t nbanks;
  uint32_t row = 0;
};

struct SramPortCfg {
  uint32_t dsmem_wr_bytes;
  uint8_t  rd_pri[RD_N];
  uint8_t  wr_pri[WR_N];
  uint8_t  wf_pri_shared;
  uint8_t  wf_pri_global;
  uint8_t  amo_pri[AMO_N];
  uint32_t bank_pairs;    // AMO units, one per even/odd bank pair
  uint32_t amo_wb_delay;  // cycles from an AMO read grant to its write-back (SM_SRAM_AMO_STAGES)
  uint32_t rd_guard;      // level_pick's guard on the read port
  uint32_t sub_banks;     // memories per bank, a power of two
  uint32_t sub_select;    // sm_sram_sub.h
  uint32_t rows;          // of the array
  uint32_t wrq_depth;     // writes that wait per sub-bank
};

// The one arbitration rule (VX_level_arbiter): the highest level wins; equal
// levels share round robin from the input after that level's last winner. With a
// guard, a lower level that waits gets one grant after `guard` grants in a row
// to the highest one. Returns n when nothing requests. The state moves only for a
// grant that is taken: pick on a copy and keep it then.
struct LevelState {
  uint32_t rr[4] = {};
  uint32_t run = 0;
};

inline uint32_t level_pick(const uint8_t* level, const bool* req, uint32_t n, LevelState& st, uint32_t guard = 0) {
  int top = -1, below = -1;
  for (uint32_t i = 0; i < n; ++i) {
    if (req[i] && int(level[i]) > top) {
      below = top;
      top = level[i];
    } else if (req[i] && int(level[i]) < top && int(level[i]) > below) {
      below = level[i];
    }
  }
  const bool turn = guard != 0 && below >= 0 && st.run == guard;
  st.run = (guard != 0 && below >= 0 && !turn) ? st.run + 1 : 0;
  if (top < 0)
    return n;
  const int best = turn ? below : top;
  for (uint32_t k = 0; k < n; ++k) {
    uint32_t i = (st.rr[best] + k) % n;
    if (req[i] && int(level[i]) == best) {
      st.rr[best] = (i + 1) % n;
      return i;
    }
  }
  return n;
}

// The writes that wait in front of the one-port sub-banks (VX_sm_sram_bank). A
// sub-bank that is not read takes its oldest waiting write; a write to a row
// that already waits joins it. Reads go first until a queue they need is full.
class WriteQueues {
public:
  WriteQueues(uint32_t sub_banks, uint32_t depth, uint32_t select, uint32_t rows)
    : sub_(sub_banks, rows, select), depth_(depth) {}

  void reset() {
    for (auto& q : q_) q.n = 0;
    busy_ = {};
  }

  bool full(uint32_t bank, uint32_t row) const { return at(bank, row).n == depth_; }

  bool read_ok(const BankRows& r) const {
    bool ok = true;
    each(r, [&](uint32_t b, uint32_t row) { ok &= !full(b, row); });
    return ok;
  }

  // Room for a client's write beside this cycle's write-backs. `beside`: it is refused where one of them goes.
  bool write_ok(const BankRows& w, const BankRows& wb, bool& beside) const {
    bool ok = true;
    each(w, [&](uint32_t b, uint32_t row) {
      const bool mine = ((wb.mask >> b) & 1) && sub_(wb.row[b]) == sub_(row);
      if (at(b, row).n + (mine ? 1u : 0u) >= depth_) {
        ok = false;
        beside |= mine;
      }
    });
    return ok;
  }

  // One cycle: the granted read, the write-backs, then the granted client write.
  // `wrote(bank, sub-bank, bytes)` for every write that goes into its memory.
  template <typename F>
  void tick(const BankRows& rd, const BankRows& wb, const BankRows& wr, F wrote) {
    for (uint32_t s = 0; s < sub_.sub_banks(); ++s) {
      uint64_t go = busy_[s];
      for (; go; go &= go - 1) {
        const uint32_t b = uint32_t(__builtin_ctzll(go));
        if (((rd.mask >> b) & 1) && sub_(rd.row[b]) == s)
          continue;
        auto& q = q_[b * MAX_SUB + s];
        const uint32_t be = q.be[0];
        for (uint32_t i = 1; i < q.n; ++i) {
          q.row[i - 1] = q.row[i];
          q.be[i - 1] = q.be[i];
        }
        if (--q.n == 0)
          busy_[s] &= ~(1ull << b);
        wrote(b, s, be);
      }
    }
    for (const BankRows* w : {&wb, &wr})
      each(*w, [&](uint32_t b, uint32_t row) { this->push(b, row, w->be[b]); });
  }
  void tick(const BankRows& rd, const BankRows& wb, const BankRows& wr) { tick(rd, wb, wr, [](uint32_t, uint32_t, uint32_t) {}); }

  bool empty() const {
    uint64_t any = 0;
    for (auto b : busy_) any |= b;
    return any == 0;
  }

  const sm_sram_sub::SubBank& sub() const { return sub_; }

private:
  static constexpr uint32_t MAX_SUB = 16, MAX_DEPTH = 8;
  struct Queue {
    uint8_t n = 0;
    std::array<uint16_t, MAX_DEPTH> row{};
    std::array<uint8_t, MAX_DEPTH> be{};
  };

  template <typename F>
  static void each(const BankRows& r, F f) {
    for (uint64_t m = r.mask; m; m &= m - 1) {
      const uint32_t b = uint32_t(__builtin_ctzll(m));
      f(b, r.row[b]);
    }
  }

  const Queue& at(uint32_t bank, uint32_t row) const { return q_[bank * MAX_SUB + sub_(row)]; }

  void push(uint32_t bank, uint32_t row, uint8_t be) {
    const uint32_t s = sub_(row);
    auto& q = q_[bank * MAX_SUB + s];
    for (uint32_t i = 0; i < q.n; ++i) {
      if (q.row[i] == row) {
        q.be[i] |= be;
        return;
      }
    }
    if (q.n == depth_)
      std::abort();
    q.row[q.n] = uint16_t(row);
    q.be[q.n++] = be;
    busy_[s] |= 1ull << bank;
  }

  sm_sram_sub::SubBank sub_;
  uint32_t depth_;
  std::array<Queue, 64 * MAX_SUB> q_{};
  std::array<uint64_t, MAX_SUB> busy_{};
};

// Write cycles of one DSMEM packet's 32-B slots: consecutive slots of one row
// merge up to dsmem_wr_bytes; a different row, a full merge or the packet end
// closes a write.
inline uint32_t dsmem_write_cycles(const uint32_t* slot_rows, uint32_t nslots, uint32_t slot_bytes,
                                   const SramPortCfg& cfg) {
  uint32_t writes = 0, bytes = 0, cur = 0;
  for (uint32_t i = 0; i < nslots; ++i) {
    if (bytes == 0 || slot_rows[i] != cur || bytes + slot_bytes > cfg.dsmem_wr_bytes) {
      ++writes;
      bytes = 0;
      cur = slot_rows[i];
    }
    bytes += slot_bytes;
  }
  return writes;
}

// Cycle model of the array's ports (both RTL and SimX follow it):
// - the wavefront stage holds one LSU item (shared or global class, picked by
//   wf_pri_* when the stage is empty) until each of its wavefronts has its port:
//   a read the read port (RD_LSU), a write the write port (WR_LSU), an AMO pass
//   until every lane has been updated on the AMO path (AMO_LSU);
// - AMO path: per bank pair the winner among the AMO clients' head ops by
//   amo_pri (kept while not granted); the winners together are one RD_AMO read;
//   granted, each pair's winner updates, per bank of the pair, the first of its
//   remaining lanes on that bank (one lane when the two firsts differ and one
//   is 8 B: the earlier), and writes back amo_wb_delay later;
// - read port: one grant among RD_TCU/DXA/DSMEM/AMO/LSU by rd_pri and
//   rd_guard; it is held, and keeps its turn, while a sub-bank it reads has a
//   full write queue;
// - write port: one grant among the WR clients by wr_pri, held while a queue it
//   needs has no room beside the AMO write-backs due this cycle. Where one of
//   those took the room, AMO reads are held too until the write has gone in, so
//   atomics on its sub-bank cannot keep it out.
// An access pushed without rows meets no other one in a sub-bank.
class SramPortRef {
public:
  struct Grants {
    uint32_t rd = RD_N;        // read-port winner, RD_N = none
    uint32_t wr = WR_N;        // write-port winner, WR_N = none
    bool     amo_wb = false;   // AMO write-backs went into their queues
    uint32_t amo_pairs = 0;    // bank pairs updated by this cycle's RD_AMO grant (bit mask)
    uint32_t wf_pick = WF_N;   // class picked into the empty wavefront stage this cycle
    bool     wf_done = false;  // the stage's item finished this cycle
    uint32_t wf_id = 0;        // that item's id
  };

  typedef std::vector<BankRows> Rows;  // one entry per port grant

  explicit SramPortRef(const SramPortCfg& cfg)
    : cfg_(cfg), queues_(cfg.sub_banks, cfg.wrq_depth, cfg.sub_select, cfg.rows)
    , amo_rr_(cfg.bank_pairs), amo_held_(cfg.bank_pairs, AMO_N) {}

  // A client request of `cycles` port grants (rows for TCU/DXA/DSMEM, write
  // cycles for fills); one FIFO per client.
  void push_read(uint32_t client, uint32_t cycles) { for (; cycles; --cycles) rdq_[client].push_back(BankRows()); }
  void push_write(uint32_t client, uint32_t cycles) { for (; cycles; --cycles) wrq_[client].push_back(BankRows()); }
  void push_read(uint32_t client, const BankRows& r) { rdq_[client].push_back(r); }
  void push_write(uint32_t client, const BankRows& r) { wrq_[client].push_back(r); }
  // One 8-B lane-update on bank_pair (a DXA completion, a DSMEM AMO slot).
  void push_amo(uint32_t client, uint32_t bank_pair, uint32_t row = 0) {
    amoq_[client].push_back(std::vector<SramAmoLane>(1, SramAmoLane{2 * bank_pair, 2, row}));
  }
  // One op of several lane-updates (an mbarrier op over a warp's lanes): lanes
  // on different banks go in the same cycle; the client's next op waits.
  void push_amo_op(uint32_t client, const std::vector<SramAmoLane>& lanes) {
    if (!lanes.empty())
      amoq_[client].push_back(lanes);
  }
  // An LSU warp access into its class queue: `cycles` wavefronts (WF_READ,
  // WF_WRITE) or, for WF_AMO, its lane-updates (a CAS lane listed once per pass).
  void push_wf(uint32_t cls, uint32_t op, uint32_t cycles, uint32_t id,
               const std::vector<SramAmoLane>& lanes = std::vector<SramAmoLane>()) {
    wfq_[cls].push_back(WfItem{op, cycles, id, lanes, Rows(op == WF_AMO ? 0 : cycles)});
  }
  void push_wf(uint32_t cls, uint32_t op, const Rows& waves, uint32_t id) {
    wfq_[cls].push_back(WfItem{op, uint32_t(waves.size()), id, std::vector<SramAmoLane>(), waves});
  }

  Grants tick() {
    Grants g;
    // Wavefront stage
    if (!wf_busy_) {
      bool req[WF_N] = {!wfq_[WF_SHARED].empty(), !wfq_[WF_GLOBAL].empty()};
      uint8_t lvl[WF_N] = {cfg_.wf_pri_shared, cfg_.wf_pri_global};
      uint32_t c = level_pick(lvl, req, WF_N, wf_rr_);
      if (c != WF_N) {
        wf_ = wfq_[c].front();
        wfq_[c].pop_front();
        wf_busy_ = true;
        g.wf_pick = c;
        if (wf_.op == WF_AMO) {
          wf_.cycles = wf_.lanes.empty() ? 0 : 1;
          if (!wf_.lanes.empty())
            amoq_[AMO_LSU].push_back(wf_.lanes);
        }
      }
    }
    // AMO path: per pair winner among the clients' head ops with a lane there
    uint32_t pairs_req = 0;
    for (uint32_t p = 0; p < cfg_.bank_pairs; ++p) {
      if (amo_held_[p] == AMO_N) {
        bool req[AMO_N];
        for (uint32_t a = 0; a < AMO_N; ++a)
          req[a] = !amoq_[a].empty() && has_pair(amoq_[a].front(), p);
        amo_held_[p] = level_pick(cfg_.amo_pri, req, AMO_N, amo_rr_[p]);
      }
      if (amo_held_[p] != AMO_N)
        pairs_req |= (1u << p);
    }
    BankRows amo_rows;
    for (uint32_t p = 0; p < cfg_.bank_pairs; ++p) {
      if ((pairs_req >> p) & 1) {
        for (auto k : pair_lanes(amoq_[amo_held_[p]].front(), p)) {
          const auto& l = amoq_[amo_held_[p]].front()[k];
          for (uint32_t b = 0; b < l.nbanks; ++b)
            amo_rows.set(l.bank + b, l.row);
        }
      }
    }
    // Read port
    BankRows rd, wb, wr;
    {
      bool req[RD_N] = {!rdq_[RD_TCU].empty(), !rdq_[RD_DXA].empty(), !rdq_[RD_DSMEM].empty(),
                        pairs_req != 0, wf_busy_ && wf_.op == WF_READ};
      LevelState st = rd_rr_;
      const uint32_t c = level_pick(cfg_.rd_pri, req, RD_N, st, cfg_.rd_guard);
      if (c < RD_AMO)
        rd = rdq_[c].front();
      else if (c == RD_AMO)
        rd = amo_rows;
      else if (c == RD_LSU)
        rd = wf_.waves[wf_.waves.size() - wf_.cycles];
      if (queues_.read_ok(rd) && !(c == RD_AMO && amo_stop_)) {
        rd_rr_ = st;
        g.rd = c;
      } else {
        rd = BankRows();
      }
    }
    // Write port
    if (!wb_.empty() && wb_.front().first == cycle_) {
      g.amo_wb = true;
      wb = wb_.front().second;
      wb_.pop_front();
    }
    amo_stop_ = false;
    {
      bool req[WR_N] = {!wrq_[WR_L1FILL].empty(), !wrq_[WR_DXA].empty(), !wrq_[WR_DSMEM].empty(),
                        !wrq_[WR_CPASYNC].empty(), wf_busy_ && wf_.op == WF_WRITE && wf_.cycles != 0};
      LevelState st = wr_rr_;
      const uint32_t c = level_pick(cfg_.wr_pri, req, WR_N, st);
      if (c < WR_LSU)
        wr = wrq_[c].front();
      else if (c == WR_LSU)
        wr = wf_.waves[wf_.waves.size() - wf_.cycles];
      if (queues_.write_ok(wr, wb, amo_stop_)) {
        wr_rr_ = st;
        g.wr = c;
      } else {
        wr = BankRows();
      }
    }
    queues_.tick(rd, wb, wr);
    // Apply
    if (g.rd < RD_AMO) {
      rdq_[g.rd].pop_front();
    } else if (g.rd == RD_AMO) {
      g.amo_pairs = pairs_req;
      for (uint32_t p = 0; p < cfg_.bank_pairs; ++p) {
        if (!((pairs_req >> p) & 1))
          continue;
        auto& op = amoq_[amo_held_[p]].front();
        const auto done = pair_lanes(op, p);
        for (size_t k = done.size(); k-- > 0;)
          op.erase(op.begin() + done[k]);
        amo_held_[p] = AMO_N;
      }
      for (uint32_t a = 0; a < AMO_N; ++a) {
        if (!amoq_[a].empty() && amoq_[a].front().empty()) {
          amoq_[a].pop_front();
          if (a == AMO_LSU)
            wf_.cycles = 0;
        }
      }
      wb_.push_back({cycle_ + cfg_.amo_wb_delay, rd});
    } else if (g.rd == RD_LSU) {
      --wf_.cycles;
    }
    if (g.wr < WR_LSU) {
      wrq_[g.wr].pop_front();
    } else if (g.wr == WR_LSU) {
      --wf_.cycles;
    }
    if (wf_busy_ && wf_.cycles == 0) {
      g.wf_done = true;
      g.wf_id = wf_.id;
      wf_busy_ = false;
    }
    ++cycle_;
    return g;
  }

  uint64_t cycle() const { return cycle_; }
  bool idle() const {
    if (wf_busy_ || !wb_.empty() || !queues_.empty())
      return false;
    for (auto& q : rdq_) if (!q.empty()) return false;
    for (auto& q : wrq_) if (!q.empty()) return false;
    for (auto& q : amoq_) if (!q.empty()) return false;
    for (auto& q : wfq_) if (!q.empty()) return false;
    return true;
  }

private:
  struct WfItem {
    uint32_t op;
    uint32_t cycles;
    uint32_t id;
    std::vector<SramAmoLane> lanes;
    Rows waves;
  };

  static bool on_bank(const SramAmoLane& l, uint32_t b) { return b >= l.bank && b < l.bank + l.nbanks; }

  static bool has_pair(const std::vector<SramAmoLane>& op, uint32_t p) {
    for (auto& l : op) {
      if (on_bank(l, 2 * p) || on_bank(l, 2 * p + 1))
        return true;
    }
    return false;
  }

  static int first_on(const std::vector<SramAmoLane>& op, uint32_t b) {
    for (size_t k = 0; k < op.size(); ++k) {
      if (on_bank(op[k], b))
        return int(k);
    }
    return -1;
  }

  // The lanes of the op that a grant updates on pair p, in ascending order.
  static std::vector<uint32_t> pair_lanes(const std::vector<SramAmoLane>& op, uint32_t p) {
    int e = first_on(op, 2 * p);
    int o = first_on(op, 2 * p + 1);
    if (e >= 0 && o >= 0 && e != o && (op[e].nbanks > 1 || op[o].nbanks > 1)) {
      if (e < o) o = -1; else e = -1;
    }
    std::vector<uint32_t> k;
    if (std::min(e, o) >= 0 && e != o)
      k.push_back(uint32_t(std::min(e, o)));
    k.push_back(uint32_t(std::max(e, o)));
    return k;
  }

  SramPortCfg cfg_;
  WriteQueues queues_;
  std::deque<BankRows> rdq_[RD_N];
  std::deque<BankRows> wrq_[WR_N];
  std::deque<std::vector<SramAmoLane>> amoq_[AMO_N];
  std::deque<WfItem> wfq_[WF_N];
  std::deque<std::pair<uint64_t, BankRows>> wb_;
  std::vector<LevelState> amo_rr_;
  std::vector<uint32_t> amo_held_;
  LevelState rd_rr_, wr_rr_, wf_rr_;
  WfItem wf_{};
  bool wf_busy_ = false;
  bool amo_stop_ = false;
  uint64_t cycle_ = 0;
};

// mbarrier ops issued by instructions; each is one AMO pass on the array,
// taken from the op queue, whose write adds a stage to a shared atomic's path.
constexpr uint32_t MBAR_QUEUE_STAGES = 1;

enum MbarOp {
  MBAR_ARRIVE, MBAR_ARRIVE_TX, MBAR_ARRIVE_DROP, MBAR_TEST_WAIT, MBAR_TRY_WAIT,
  MBAR_EXPECT_TX, MBAR_COMPLETE_TX, MBAR_N
};

} // namespace smem_bank_ref
} // namespace vortex
