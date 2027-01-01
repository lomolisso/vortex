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

// A full L1 seen from outside, on RTL and SimX: no L1SlotDir and no expected
// victim, only what a program sees. Every load and atomic returns the bytes that
// program order gives, whatever line has just left its slot, and a stream of new
// lines passes at one line per cycle, as many as a full L1 may take.

#pragma once

#include "l1h100_cases.h"

#include <unordered_map>
#include <unordered_set>

namespace l1h100_chk {

using namespace l1h100_cases;

template <typename Driver>
class FullL1 {
public:
  FullL1(Driver& d, uint32_t nlanes, uint32_t seed) : d_(d), nl_(std::min(nlanes, MAX_LANES)), rng_(seed) {
    for (uint32_t t = 0; t < NUM_TAGS; ++t)
      tags_.push_back(t);
    lines_ = l1_lines(knob_l1_cfg());
  }

  int run() {
    for (uint32_t words : {1u, 4u})
      this->rate(words);
    for (uint32_t delay : {0u, 1u, 3u, 9u, 40u, 200u})
      this->soup(delay, 6000);
    d_.set_mem_delay(MEM_DELAY);
    std::printf("full L1 from outside: %lu values, %lu errors\n", (unsigned long)values_, (unsigned long)errors_);
    return errors_ != 0;
  }

private:
  struct Ask {
    Req r;
    uint32_t got = 0;
  };

  void error(const char* what, uint64_t a, uint64_t got, uint64_t want) {
    if (++errors_ <= 20)
      std::printf("  ERROR %s: %s, address 0x%lx: 0x%lx, expected 0x%lx\n", name_.c_str(), what,
                  (unsigned long)a, (unsigned long)got, (unsigned long)want);
  }

  // The memory's first content is this function of the word's address.
  static uint64_t first(uint64_t word) { return (word ^ 0x5bd1e995u) * 0xff51afd7ed558ccdull; }

  uint64_t& word(uint64_t a) {
    const uint64_t w = a / 8;
    const uint64_t l = a / LINE;
    if (known_.insert(l).second) {
      for (uint64_t i = l * LINE / 8; i < (l + 1) * LINE / 8; ++i) {
        now_[i] = first(i);
        d_.mem().img.store(i * 8, 8, first(i));
      }
    }
    return now_[w];
  }

  void push(Req r) {
    for (uint32_t i = 0; i < nl_; ++i) {
      if (!((r.mask >> i) & 1))
        continue;
      uint64_t& w = this->word(r.addr[i]);
      const uint32_t sh = 8 * (r.addr[i] % 8);
      const uint64_t m = value_mask(r.bytes) << sh;
      r.exp[i] = (w & m) >> sh;
      if (r.kind == K_ST)
        w = (w & ~m) | ((r.val[i] << sh) & m);
      else if (r.kind == K_ADD)
        w = (w & ~m) | (((r.exp[i] + r.val[i]) << sh) & m);
    }
    while (tags_.empty())
      this->step();
    const uint32_t t = tags_.front();
    tags_.pop_front();
    asks_[t] = Ask{r, 0};
    d_.push(r, t);
  }

  void step() {
    ++cycles_;
    for (auto& e : d_.cycle()) {
      if (e.type == EV_FLUSHED) {
        flushed_ = true;
      } else if (e.type == EV_MEMRD) {
        ++reads_;
        again_ += !seen_.insert(e.line).second;
      } else if (e.type == EV_ACCEPT) {
        if (asks_.at(e.tag).r.kind == K_ST)
          this->done(e.tag);
      } else {
        auto it = asks_.find(e.tag);
        if (it == asks_.end()) {
          this->error("an answer nobody waits for", 0, e.tag, 0);
          continue;
        }
        Ask& a = it->second;
        for (uint32_t i = 0; i < nl_; ++i) {
          if (!((e.mask >> i) & 1))
            continue;
          const uint64_t got = (e.data[i] >> (8 * (a.r.addr[i] % 8))) & value_mask(a.r.bytes);
          ++values_;
          if (!((a.r.mask >> i) & 1) || ((a.got >> i) & 1))
            this->error("a lane answered twice or not asked", a.r.addr[i], i, i);
          else if (got != a.r.exp[i])
            this->error(a.r.kind == K_ADD ? "an atomic's old value" : "a load's value", a.r.addr[i], got, a.r.exp[i]);
        }
        a.got |= e.mask;
        if (a.got == a.r.mask)
          this->done(e.tag);
      }
    }
  }

  void done(uint32_t tag) {
    asks_.erase(tag);
    tags_.push_back(tag);
  }

  void answered() {
    while (!asks_.empty())
      this->step();
  }

  // Without waiting for the L1's own fills and stores.
  void flush() {
    flushed_ = false;
    d_.flush();
    while (!flushed_)
      this->step();
    seen_.clear();
  }

  Req loads(uint64_t line, uint32_t words) {
    Req r;
    r.kind = K_LD;
    r.bytes = 8;
    const uint32_t n = std::min(nl_, 4 * words);
    for (uint32_t i = 0; i < n; ++i) {
      r.mask |= 1u << i;
      r.addr[i] = (line + i % 4) * LINE + (i / 4) * SECTOR;
    }
    return r;
  }

  // Only new lines, four per load. One line per cycle is the goal of the L1; the
  // tenth below it is for a victim that is itself still being filled.
  void rate(uint32_t words) {
    name_ = "rate, " + std::to_string(words) + " words per line";
    this->answered();
    this->flush();
    d_.set_mem_delay(8);
    double rate[2];
    uint64_t line = base_;
    for (uint32_t full = 0; full < 2; ++full) {
      if (full) {
        for (uint32_t k = 0; k < 2 * lines_; k += 4, line += 4)
          this->push(this->loads(line, words));
      }
      const uint32_t n = full ? 8000 : lines_ / 4 * 4;
      const uint64_t from = cycles_, reads = reads_;
      for (uint32_t k = 0; k < n; k += 4, line += 4)
        this->push(this->loads(line, words));
      if (!full)
        this->answered();
      rate[full] = double(reads_ - reads) / (cycles_ - from);
    }
    this->answered();
    base_ = line + 1024;
    std::printf("%s: %.3f lines per cycle into an empty L1 of %u lines (with its start and end), %.3f into a full one\n",
                name_.c_str(), rate[0], lines_, rate[1]);
    if (rate[1] < 0.9)
      this->error("a full L1 takes less than 0.9 lines per cycle, in 1/1000", 0, uint64_t(rate[1] * 1000), 900);
  }

  // New lines press old ones out while those are read and written again.
  void soup(uint32_t delay, uint32_t n) {
    name_ = "soup, memory " + std::to_string(delay) + " cycles away";
    d_.set_mem_delay(delay);
    const uint64_t pool = lines_ + lines_ / 4;
    const uint64_t values = values_, reads = reads_, again = again_;
    uint64_t fresh = 0;
    for (uint32_t k = 0; k < n; ++k) {
      Req r;
      const uint32_t x = rng_() % 100;
      r.kind = x < 60 ? K_LD : x < 95 ? K_ST : K_ADD;
      r.bytes = r.kind == K_ADD ? 8 : 1u << (rng_() % 4);
      const uint32_t nls = 1 + rng_() % 4, lanes = r.kind == K_ADD ? 1 + rng_() % 4 : nls + rng_() % (nl_ - nls + 1);
      const uint32_t what = rng_() % 100;
      uint64_t ls[4];
      for (uint32_t j = 0; j < nls; ++j) {
        if (what < 35)
          ls[j] = base_ + pool + fresh++;                                    // never seen
        else if (what < 55 && fresh > 0)
          ls[j] = base_ + pool + fresh - 1 - rng_() % std::min<uint64_t>(fresh, 300);  // new ones again
        else if (what < 70)
          ls[j] = base_ + rng_() % 8;                                       // few lines all the time
        else
          ls[j] = base_ + rng_() % pool;
      }
      std::unordered_set<uint64_t> words;
      for (uint32_t i = 0; i < lanes; ++i) {
        const uint64_t a = ls[i % nls] * LINE + rng_() % (LINE / r.bytes) * r.bytes;
        if (r.kind != K_LD && !words.insert(a / 8).second)
          continue;  // two lanes that write one word have no order
        r.mask |= 1u << i;
        r.addr[i] = a;
        r.val[i] = uint64_t(rng_()) << 32 | rng_();
      }
      this->push(r);
      if (rng_() % 40 == 0) {
        for (uint32_t i = rng_() % 60; i > 0; --i)
          this->step();
      }
      if (rng_() % 700 == 0) {
        this->answered();
        this->flush();
      }
    }
    this->answered();
    this->flush();
    while (d_.busy())
      this->step();
    // stores go through: the memory now holds what the program wrote
    for (auto& w : now_) {
      const uint64_t got = d_.mem().img.load(w.first * 8, 8);
      if (got != w.second)
        this->error("the memory's word", w.first * 8, got, w.second);
    }
    std::printf("%s: %lu values, %lu lines read, %lu of them again\n", name_.c_str(), (unsigned long)(values_ - values),
                (unsigned long)(reads_ - reads), (unsigned long)(again_ - again));
    if (again_ - again < n / 40)
      this->error("few lines were read again, the L1 was not full", 0, again_ - again, n / 40);
    base_ += pool + fresh + 1024;
    now_.clear();
  }

  Driver& d_;
  const uint32_t nl_;
  std::mt19937 rng_;
  std::string name_;
  uint32_t lines_ = 0;
  uint64_t base_ = GL_LINE0 + (1u << 20);
  std::unordered_map<uint64_t, uint64_t> now_;  // word -> value in program order
  std::unordered_set<uint64_t> known_, seen_;
  std::unordered_map<uint32_t, Ask> asks_;
  std::deque<uint32_t> tags_;
  uint64_t cycles_ = 0, reads_ = 0, again_ = 0, values_ = 0, errors_ = 0;
  bool flushed_ = false;
};

} // namespace l1h100_chk
