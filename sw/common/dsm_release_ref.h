#pragma once

#include <cstdint>
#include <vector>

// Golden of VX_dlmem_release and VX_dlmem_acks: how an SM learns that its
// stores into other SMs are performed. The target counts them and returns the
// count now and then, so a store costs no reply of its own. The sender counts
// what it sent under a phase bit; a release flips the bit and waits for the
// old phase alone, so stores sent during the wait cannot prolong it.

namespace dsm_ref {

enum { PHASES = 2 };

// The sending SM. Outputs are the state at the start of a cycle; then
// eval() once with everything that happens in the cycle.
class ReleaseRef {
public:
  struct In {
    uint32_t request = 0;     // per requester: a release waits at its head
    uint32_t leave   = 0;     // per requester: that release goes on
    bool     exiting = false; // a warp wants to leave its slot
    bool     sent    = false; // a counted store left, sent by sent_warp
    uint32_t sent_warp = 0;
    bool     ack = false;     // ack_count stores of ack_phase are performed
    uint32_t ack_phase = 0;
    uint32_t ack_count = 0;
  };

  ReleaseRef(uint32_t requesters, uint32_t warps)
    : requesters_(requesters), warps_(warps) { this->reset(); }

  void reset() {
    phase_ = 0;
    waiting_ = false;
    served_ = done_ = 0;
    for (uint32_t p = 0; p < PHASES; ++p) {
      count_[p] = 0;
      dirty_[p].assign(warps_, false);
    }
  }

  uint32_t phase() const { return phase_; }              // of a store leaving now
  uint32_t count(uint32_t p) const { return count_[p]; }
  bool idle() const { return !waiting_ && this->clean(); }
  bool clean() const { return count_[0] == 0 && count_[1] == 0; }
  bool granted(uint32_t r) const { return this->clean() || ((done_ >> r) & 1); }
  bool warp_clean(uint32_t w) const { return !dirty_[0].at(w) && !dirty_[1].at(w); }

  // False if an acknowledgement names more stores than were sent.
  bool eval(const In& in) {
    uint32_t next[PHASES] = {count_[0], count_[1]};
    if (in.sent)
      ++next[phase_];
    if (in.ack) {
      if (in.ack_count > count_[in.ack_phase])
        return false;
      next[in.ack_phase] -= in.ack_count;
    }
    // The old phase takes no more stores, so its zero is final.
    const uint32_t open = in.request & ~done_ & ((1u << requesters_) - 1);
    uint32_t done = done_ & ~in.leave;
    // Once granted, a release stays so: a store that leaves meanwhile is a later one.
    if (this->clean())
      done |= open & ~in.leave;
    bool flip = false;
    if (waiting_) {
      if (count_[1 - phase_] == 0) {
        waiting_ = false;
        done |= served_ & ~in.leave;
        served_ = 0;
      }
    } else if (!this->clean() && ((open & ~in.leave) != 0 || in.exiting)) {
      waiting_ = true;
      served_  = open & ~in.leave;
      flip     = true;
    }
    done_ = done;
    if (in.sent)
      dirty_[phase_].at(in.sent_warp) = true;
    for (uint32_t p = 0; p < PHASES; ++p) {
      count_[p] = next[p];
      if (next[p] == 0)
        dirty_[p].assign(warps_, false);
    }
    if (flip)
      phase_ = 1 - phase_;
    return true;
  }

private:
  uint32_t requesters_, warps_;
  uint32_t phase_ = 0;
  bool     waiting_ = false;
  uint32_t served_ = 0, done_ = 0;
  uint32_t count_[PHASES] = {};
  std::vector<bool> dirty_[PHASES];   // per warp: a store of it is unacknowledged
};

struct AckCfg {
  uint32_t sources   = 1;    // SMs that may store here
  uint32_t threshold = 16;   // stores that make an acknowledgement due
  uint32_t flush     = 64;   // cycles of an epoch; one without a store makes the rest due
  uint32_t max       = 255;  // what a counter holds
};

// The SM that is stored into.
class AcksRef {
public:
  explicit AcksRef(const AckCfg& cfg) : cfg_(cfg) { this->reset(); }

  void reset() {
    slots_.assign(cfg_.sources * PHASES, Slot{});
    last_ = uint32_t(slots_.size()) - 1;
    epoch_ = 0;
  }

  bool empty() const {
    for (auto& s : slots_) {
      if (s.count != 0)
        return false;
    }
    return true;
  }

  // A store is counted only while its counter has room.
  bool room(uint32_t src, uint32_t phase) const {
    return slots_.at(src * PHASES + phase).count < cfg_.max;
  }

  // The acknowledgement to send next, one per cycle in turn; -1 if none is due.
  int32_t due() const {
    for (uint32_t k = 1; k <= slots_.size(); ++k) {
      const uint32_t i = (last_ + k) % slots_.size();
      if (slots_[i].due)
        return int32_t(i);
    }
    return -1;
  }
  static uint32_t src_of(int32_t i)   { return uint32_t(i) / PHASES; }
  static uint32_t phase_of(int32_t i) { return uint32_t(i) % PHASES; }
  uint32_t count(int32_t i) const { return slots_.at(i).count; }

  // The cycle's end: taken = due() was sent; counted = a store of (src, phase)
  // was performed. A cycle may be left out while empty().
  void eval(uint64_t now, bool taken, bool counted, uint32_t src, uint32_t phase) {
    const int32_t out = taken ? this->due() : -1;
    const int32_t in  = counted ? int32_t(src * PHASES + phase) : -1;
    if (now / cfg_.flush != epoch_) {
      for (auto& s : slots_)
        s.seen = false;
      epoch_ = now / cfg_.flush;
    }
    const bool wrap = (now % cfg_.flush) == cfg_.flush - 1;
    for (int32_t i = 0; i < int32_t(slots_.size()); ++i) {
      auto& s = slots_[i];
      const bool idle = wrap && !s.seen && s.count != 0;
      if (i == out) {
        s.count = 0;
        s.due = false;
      } else if (idle && i != in) {
        s.due = true;
      }
      if (wrap)
        s.seen = false;
      if (i == in) {
        ++s.count;
        s.seen = true;
        if (s.count >= cfg_.threshold)
          s.due = true;
      }
    }
    if (wrap)
      ++epoch_;
    if (out >= 0)
      last_ = uint32_t(out);
  }

private:
  struct Slot {
    uint32_t count = 0;
    bool     due   = false;
    bool     seen  = false;   // counted something in this epoch
  };
  AckCfg cfg_;
  std::vector<Slot> slots_;   // by source, then phase
  uint32_t last_ = 0;
  uint64_t epoch_ = 0;
};

} // namespace dsm_ref
