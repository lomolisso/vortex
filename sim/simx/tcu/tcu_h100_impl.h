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

// Members of TcuUnit::Impl for WGMMA as on the H100 (VX_CFG_EXT_TCU_ENABLE).
// Textually included inside the class. A WGMMA is one instruction: each block
// takes its warp's command, and once the four warps of a warpgroup have issued
// the same one it is an operation, which the four blocks compute in step
// (VX_tcu_wgmma). The dot products are tcu_fedp_ref's, bit for bit the TFR
// datapath.

public:
  void h100_reset() {
    slot_.fill(0);
    rank_.fill(0);
    slot_warps_.fill(0);
    cta_warps_.fill(0);
    seen_.reset();
    stride_ = 0;
    arrived_.fill(0);
    started_.fill(0);
    done_.fill(0);
    for (auto& q : cmds_) q.clear();
    queued_.reset();
    order_.clear();
    starting_ = false;
    op_done_.clear();
    for (auto& w : acc_free_) {
      for (auto& r : w) r.fill(0);
    }
    for (auto& g : groups_) g = Groups{};
    for (auto& r : wg_ready_) r.reset();
  }

  // Back to front, so that each step below takes a cycle of its own.
  void h100_tick() {
    const uint64_t now = SimPlatform::instance().cycles();
    this->slot_events();
    this->unlock_step();
    this->wait_check(now);
    // Counted before this cycle's micro-op, which may be the last of an operation.
    const bool room = simobject_->tbuf()->fetch().count() + starting_ < TcuFetch::OPS;
    const bool computing = this->compute(now);
    this->start_step(now, room);
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      this->accept(b, computing);
    }
    // What is done in this cycle counts for the waits from the next one.
    while (!op_done_.empty() && op_done_.front().first <= now) {
      this->op_done(op_done_.front().second);
      op_done_.pop_front();
    }
  }

  // Warp wid issues a commit_group behind its WGMMA number `issued`. The
  // boundary is stored at issue; the instruction itself only passes through.
  void commit_group(uint32_t wid, uint8_t issued) {
    auto& g = groups_.at(wid);
    // wait_group N names at most the 7 newest groups, so the oldest boundary may go.
    g.number.at(g.next) = issued;
    g.pending.set(g.next, issued != done_.at(wid / 4));
    g.next = (g.next + 1) % GROUPS;
    tcu_csv(SimPlatform::instance().cycles(), "grp", int32_t(wid % VX_CFG_NUM_TCU_BLOCKS), "commit",
            "w" + std::to_string(wid) + " issued" + std::to_string(issued) + " done" + std::to_string(done_.at(wid / 4)));
    DT(2, simobject_->name() << " commit_group: wid=" << wid << ", issued=" << uint32_t(issued)
       << ", pending=" << g.pending.count());
  }

  // Warp wid waits at its end for WGMMAs that a warp of its warpgroup never
  // issues: the program is wrong, and the wait would last for ever.
  void check_mates(uint32_t wid) const {
    const uint32_t wg = wid / 4;
    const auto& sb = core_->scoreboard();
    auto open = [&](uint32_t w) { return uint8_t(sb.acc_issued(w) - sb.acc_done(wg)); };
    const uint32_t slot = slot_.at(wid);
    for (uint32_t m = 4 * wg; m < 4 * wg + 4; ++m) {
      if (open(m) >= open(wid))
        continue;
      const bool absent = rank_.at(wid) - wid % 4 + m % 4 >= cta_warps_.at(slot);
      const bool left = seen_.test(m)
                     && (slot_.at(m) != slot || !core_->scheduler().active_warps().test(m));
      if (absent || left) {
        std::cout << "Error: a WGMMA needs all four warps of its warpgroup: wid=" << wid << " issued "
                  << uint32_t(open(wid)) << " that are not done, wid=" << m << " only " << uint32_t(open(m))
                  << (absent ? " and is not in the CTA" : " and has exited") << std::endl;
        std::abort();
      }
    }
  }

private:
  static constexpr uint32_t WARPGROUPS = VX_CFG_NUM_WARPS / 4;
  static constexpr uint32_t GROUPS = 8;

  // A warp's newest commit_group boundaries: the number of the WGMMA in front of
  // each, and whether that one is still to be done.
  struct Groups {
    std::array<uint8_t, GROUPS> number{};
    std::bitset<GROUPS> pending;
    uint32_t next = 0;
    bool     waiting = false;
    uint32_t wait_n = 0;
  };

  // The dispatcher's slot events: each warp's slot, its rank and the slot pitch.
  void slot_events() {
    auto& in = simobject_->SlotIn;
    while (!in.empty()) {
      const auto& e = in.peek();
      if (e.kind == CtaSlotEvt::ADMIT) {
        stride_ = e.stride;
        slot_warps_.at(e.slot) = 0;
        cta_warps_.at(e.slot) = e.warps;
      } else if (e.kind == CtaSlotEvt::WARP) {
        // A block's warps are dispatched in rank order after its admission.
        slot_.at(e.wid) = e.slot;
        rank_.at(e.wid) = slot_warps_.at(e.slot)++;
        if (e.wid % 4 == 0) {
          for (uint32_t m = 1; m < 4; ++m)
            seen_.reset(e.wid + m);
        }
        seen_.set(e.wid);
      }
      in.pop();
    }
  }

  // One release per block per cycle, lowest warp first.
  void unlock_step() {
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& ready = wg_ready_.at(b);
      if (ready.none())
        continue;
      uint32_t wid = 0;
      while (!ready.test(wid)) ++wid;
      ready.reset(wid);
      DT(2, simobject_->name() << " wait-unlock: wid=" << wid);
      // An unbound channel would keep the release and hang the warp silently.
      __assert(simobject_->UnlockOut.at(b).sink() != nullptr, "TCU unlock channel is not bound");
      simobject_->UnlockOut.at(b).send(wid, TcuUnit::WAIT_UNLOCK_DELAY);
      tcu_csv(SimPlatform::instance().cycles(), "grp", int32_t(b), "unlock", "w" + std::to_string(wid));
    }
  }

  void wait_check(uint64_t now) {
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      auto& g = groups_.at(w);
      if (g.waiting && g.pending.count() <= g.wait_n) {
        g.waiting = false;
        wg_ready_.at(w % VX_CFG_NUM_TCU_BLOCKS).set(w);
        tcu_csv(now, "grp", int32_t(w % VX_CFG_NUM_TCU_BLOCKS), "wait_sat", "w" + std::to_string(w));
        DT(2, simobject_->name() << " wait satisfied: wid=" << w);
      }
    }
  }

  void op_done(uint32_t wg) {
    const uint8_t done = ++done_.at(wg);
    for (uint32_t w = 4 * wg; w < 4 * wg + 4; ++w) {
      auto& g = groups_.at(w);
      for (uint32_t i = 0; i < GROUPS; ++i) {
        if (g.number.at(i) == done)
          g.pending.reset(i);
      }
    }
    tcu_csv(SimPlatform::instance().cycles(), "grp", -1, "done", "wg" + std::to_string(wg) + " n" + std::to_string(done));
    DT(2, simobject_->name() << " wgmma done: warpgroup=" << wg << ", number=" << uint32_t(done));
  }

  // Block b's instruction. A WGMMA leaves its command and commits; the tensor
  // unit always has room for it, as warp 0 of a warpgroup issues no more than
  // the queue holds and the other warps leave a count. A WMMA micro-op uses the
  // datapath in a cycle in which no WGMMA does.
  void accept(uint32_t b, bool computing) {
    auto& input = simobject_->Inputs.at(b);
    if (input.empty())
      return;
    auto trace = input.peek();
    const auto tcu_type = std::get<TcuType>(trace->op_type);
    const bool is_mma = tcu_is_wmma(tcu_type);
    if ((is_mma && computing) || simobject_->Outputs.at(b).full())
      return;
    const uint32_t wid = trace->wid;
    const auto args = std::get<IntrTcuArgs>(trace->instr_ptr->get_args());
    if (tcu_is_wgmma(tcu_type)) {
      this->command(wid, trace, args);
    } else if (is_mma) {
      if (tcu_type != TcuType::WMMA)
        std::abort();
      trace->dst_data.assign(VX_CFG_NUM_THREADS, reg_data_t{});
      this->h100_wmma(trace, args);
    } else if (tcu_type == TcuType::WAIT) {
      // The scheduler releases the warp once at most N groups are pending.
      trace->resume_warp = false;
      auto& g = groups_.at(wid);
      __assert(!g.waiting, "second wgmma wait of a warp: wid=" << wid);
      g.waiting = true;
      g.wait_n = args.step_m;
      tcu_csv(SimPlatform::instance().cycles(), "grp", int32_t(b), "wait",
              "w" + std::to_string(wid) + " n" + std::to_string(g.wait_n) + " pending" + std::to_string(g.pending.count()));
    }
    DT(3, simobject_->name() << " execute: op=" << tcu_type << ", " << *trace);
    simobject_->Outputs.at(b).send(trace, is_mma ? kMmaLatency : 1);
    input.pop();
  }

  void command(uint32_t wid, const instr_trace_t* trace, const IntrTcuArgs& args) {
    TcuOp op;
    op.wg     = wid / 4;
    op.fmt_s  = args.fmt_s;
    op.fmt_d  = args.fmt_d;
    op.esize  = elem_bits(args.fmt_s) / 8;
    op.packed = tcu_h100::packed(args.fmt_d);
    op.lg_n   = log2ceil(tcu_h100::nrc(args.cd_nregs));
    op.desc_a = trace->src_data.at(0).at(0).u64;
    op.desc_b = trace->src_data.at(1).at(0).u64;
    op.base   = uint64_t(slot_.at(wid)) * stride_;
    this->check(wid, trace, args, op);
    cmds_.at(wid).push_back(op);
    __assert(wid % 4 != 0 || cmds_.at(wid).size() <= VX_CFG_TCU_WGMMA_QUEUE, "the WGMMA queue of a warpgroup overflows");
    ++arrived_.at(wid);
    tcu_csv(SimPlatform::instance().cycles(), "tcu", int32_t(wid % 4), "wgmma", "w" + std::to_string(wid));
  }

  void check(uint32_t wid, const instr_trace_t* trace, const IntrTcuArgs& args, const TcuOp& op) const {
    auto fail = [&](const char* msg) {
      std::cout << "Error: " << msg << ": wid=" << wid << std::hex
                << ", desc_a=0x" << op.desc_a << ", desc_b=0x" << op.desc_b << std::dec << std::endl;
      std::abort();
    };
    if (!args.is_a_smem)
      fail("H100 WGMMA needs A in shared memory");
    // A block computes the 16 rows of its warp's rank in the warpgroup.
    if ((rank_.at(wid) % 4) != (wid % 4))
      fail("H100 WGMMA needs each CTA's warps 4-aligned");
    if (!trace->tmask.all())
      fail("H100 WGMMA needs all threads of its warp");
    uint32_t fs = args.fmt_s, fd = args.fmt_d;
    bool pair_ok = (fs == vt::fp16::id && (fd == vt::fp16::id || fd == vt::fp32::id))
                || ((fs == vt::bf16::id || fs == vt::fp8::id || fs == vt::bf8::id) && fd == vt::fp32::id);
    if (!pair_ok)
      fail("H100 WGMMA does not support this type pair");
    if (const char* msg = tcu_desc_ref::check(op.desc_a, op.esize))
      fail(msg);
    if (const char* msg = tcu_desc_ref::check(op.desc_b, op.esize))
      fail(msg);
  }

  // The order of the operations: a warpgroup whose four warps have issued its
  // next WGMMA goes into a queue, one per cycle and once at a time; the oldest
  // entry starts when the operand fetch has a place, and is read out for it in
  // the cycle after.
  void start_step(uint64_t now, bool room) {
    uint32_t next = WARPGROUPS;
    for (uint32_t wg = 0; wg < WARPGROUPS && next == WARPGROUPS; ++wg) {
      bool all = !queued_.test(wg);
      for (uint32_t w = 4 * wg; w < 4 * wg + 4; ++w)
        all &= (arrived_.at(w) != started_.at(wg));
      if (all)
        next = wg;
    }

    auto& fetch = simobject_->tbuf()->fetch();
    if (starting_) {
      fetch.start(starting_op_);
      starting_ = false;
    }
    if (!order_.empty() && room) {
      const uint32_t wg = order_.front();
      order_.pop_front();
      queued_.reset(wg);
      ++started_.at(wg);
      core_->scoreboard().acc_started_at(wg, now + 1);
      starting_op_ = cmds_.at(4 * wg).front();
      starting_ = true;
      for (uint32_t w = 4 * wg; w < 4 * wg + 4; ++w) {
        if (!(cmds_.at(w).front() == starting_op_)) {
          std::cout << "Error: the warps of a warpgroup issue different WGMMAs: wid=" << w << std::endl;
          std::abort();
        }
        cmds_.at(w).pop_front();
      }
      tcu_csv(now, "tcu", -1, "start", "wg" + std::to_string(wg));
    }
    if (next != WARPGROUPS) {
      order_.push_back(next);
      queued_.set(next);
    }
  }

  // The next micro-op of the oldest operation, in all four blocks at once, when
  // its operands are there and the accumulator's last result has left the
  // pipeline. Lane 4i + q computes row 8h + i of the block's 16 and column
  // 8j + 2q + e over one k-step, one FEDP call per lane. A packed f16 D reads and
  // writes half e of the register; the other half and the NaN box stay.
  bool compute(uint64_t now) {
    auto& fetch = simobject_->tbuf()->fetch();
    const bool ready = fetch.ready(now);
    perf_stats_.tbuf_stalls     = fetch.perf().stalls;
    perf_stats_.tbuf_cache_hits = fetch.perf().hits;
    if (!ready)
      return false;
    const TcuOp op = fetch.op();
    const auto s = fetch.step();
    const uint32_t r = tcu_h100::acc_reg(op, s);
    const uint32_t half = op.packed ? s.e : 0;
    auto& acc_free = acc_free_.at(op.wg).at(r);
    // An f32 result takes both halves of its register, an f16 one its own. The
    // bank has no defined data for a word that it writes: a half is not read in
    // the cycle in which the other one is written (VX_tcu_wgmma's acc_busy).
    if (now < (op.packed ? acc_free.at(half) : std::max(acc_free.at(0), acc_free.at(1))))
      return false;
    if (op.packed && now + kAccRead == acc_free.at(1 - half))
      return false;
    const uint32_t fmt_d = op.packed ? tcu_fedp_ref::FMT_FP16 : tcu_fedp_ref::FMT_FP32;
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      const uint32_t wid = 4 * op.wg + b;
      uint32_t aw[8][tcu_h100::KW];
      uint32_t bw[4][tcu_h100::KW];
      fetch.words(b, aw, bw);
      auto& regfile = core_->operands(wid % VX_CFG_ISSUE_WIDTH);
      const auto& acc = regfile.acc_read(wid, r, now + kAccRead);
      OpcUnit::freg_t rd;
      for (uint32_t i = 0; i < 8; ++i) {
        for (uint32_t q = 0; q < 4; ++q) {
          uint32_t t = i * 4 + q;
          uint32_t c = op.packed ? (uint32_t(acc.at(t) >> (16 * half)) & 0xffff) : uint32_t(acc.at(t));
          uint32_t d = tcu_fedp_ref::fedp(op.fmt_s, fmt_d, aw[i], bw[q], c, tcu_h100::KW);
          rd.at(t) = op.packed ? (uint64_t(d & 0xffff) << (16 * half)) : nan_box(d);
          DTH(3, simobject_->name() << " FEDP: wid=" << wid << ", b=" << b << ", i=" << i << ", q=" << q
              << ", k=" << s.k << ", j=" << s.j << ", h=" << s.h << ", e=" << s.e << std::hex
              << ", a0=0x" << aw[i][0] << ", b0=0x" << bw[q][0]
              << ", c=0x" << c << ", d=0x" << d << std::dec << std::endl);
        }
      }
      regfile.acc_write(wid, r, rd, ~ThreadMask(VX_CFG_NUM_THREADS), op.packed ? uint8_t(0x3u << (2 * half)) : uint8_t(0xff),
                        now + kAccWrite);
    }
    acc_free.at(half) = now + kAccWrite;
    if (!op.packed)
      acc_free.at(1) = now + kAccWrite;
    if (tcu_csv_on()) {
      tcu_csv(now, "tcu", -1, "uop_fire", "wg" + std::to_string(op.wg) + " k" + std::to_string(s.k) + " j" + std::to_string(s.j)
              + " h" + std::to_string(s.h) + " e" + std::to_string(s.e));
    }
    if (fetch.last()) {
      op_done_.push_back({now + kAccWrite, op.wg});
      core_->scoreboard().acc_done_at(op.wg, now + kAccWrite);
    }
    fetch.fired();
    return true;
  }

  // A dense WMMA micro-op: float formats through the TFR model with an f32
  // result, as the RTL computes WMMA; integer formats as before.
  void h100_wmma(instr_trace_t* trace, const IntrTcuArgs& args) {
    const auto& rs1 = trace->src_data.at(0);
    const auto& rs2 = trace->src_data.at(1);
    const auto& rs3 = trace->src_data.at(2);
    auto& rd = trace->dst_data;
    uint32_t a_off = (args.step_m % cfg::a_sub_blocks) * cfg::a_block_size;
    uint32_t b_off = (args.step_n % cfg::b_sub_blocks) * cfg::b_block_size;
    bool is_float = (args.fmt_s >= vt::tf32::id && args.fmt_s <= vt::bf8::id);
    PFN_FEDP_N fedp = is_float ? nullptr : select_FEDP_N(args.fmt_s, args.fmt_d);
    for (uint32_t i = 0; i < cfg::tcM; ++i) {
      for (uint32_t j = 0; j < cfg::tcN; ++j) {
        uint32_t aw[cfg::tcK], bw[cfg::tcK];
        reg_data_t ar[cfg::tcK], br[cfg::tcK];
        for (uint32_t z = 0; z < cfg::tcK; ++z) {
          ar[z] = rs1.at(a_off + i * cfg::tcK + z);
          br[z] = rs2.at(b_off + j * cfg::tcK + z);
          aw[z] = ar[z].u32;
          bw[z] = br[z].u32;
        }
        uint32_t t = i * cfg::tcN + j;
        uint32_t c = rs3.at(t).u32;
        uint32_t d = is_float ? tcu_fedp_ref::fedp(args.fmt_s, tcu_fedp_ref::FMT_FP32, aw, bw, c, cfg::tcK)
                              : fedp(ar, br, c, cfg::tcK);
        rd.at(t).u64 = nan_box(d);
      }
    }
  }

  std::array<uint32_t, VX_CFG_NUM_WARPS> slot_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> rank_{};        // in its CTA, counted from the slot events
  std::array<uint32_t, VX_CFG_NUM_WARPS> slot_warps_{};  // per slot: warps dispatched
  std::array<uint32_t, VX_CFG_NUM_WARPS> cta_warps_{};   // per slot: the CTA's warps
  std::bitset<VX_CFG_NUM_WARPS> seen_;                   // dispatched since its warpgroup's warp 0
  uint32_t stride_ = 0;

  // WGMMAs of a warp that have come here, of a warpgroup that have started and
  // that are done. They tell up to 255 in flight apart.
  std::array<uint8_t, VX_CFG_NUM_WARPS> arrived_{};
  std::array<uint8_t, WARPGROUPS> started_{};
  std::array<uint8_t, WARPGROUPS> done_{};
  // The commands. The unit stores warp 0's; those of the others are here to
  // check that they are the same.
  std::array<std::deque<TcuOp>, VX_CFG_NUM_WARPS> cmds_;
  std::bitset<WARPGROUPS> queued_;
  std::deque<uint32_t> order_;
  bool  starting_ = false;
  TcuOp starting_op_;
  std::deque<std::pair<uint64_t, uint32_t>> op_done_;    // cycle of the last write, warpgroup
  // Per register half: the first cycle in which a micro-op may take it again,
  // which is the cycle of its last write.
  std::array<std::array<std::array<uint64_t, 2>, 32>, WARPGROUPS> acc_free_{};
  std::array<Groups, VX_CFG_NUM_WARPS> groups_;
  // Per block: warps whose wait is satisfied, awaiting their release.
  std::array<std::bitset<VX_CFG_NUM_WARPS>, VX_CFG_NUM_TCU_BLOCKS> wg_ready_;
