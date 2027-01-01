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

#include <VX_types.h>
#include "processor.h"

#include "Vrtlsim_shim.h"

#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

#if defined(VCD_OUTPUT) && defined(SAIF_OUTPUT)
#error "VCD_OUTPUT and SAIF_OUTPUT cannot both be defined"
#endif


#include <cstdlib>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <mem.h>
#include <host_monitor.h>
#include <cout_drainer.h>

#include <VX_config.h>
#include <ostream>
#include <memory>
#include <vector>
#include <sstream>
#include <unordered_map>

#include <dram_sim.h>
#ifdef TRAFFIC_STATS
#include <traffic_stats.h>
#endif
#include <vx_hash.h>
#include <vl_options.h>
#include <launch_cycles.h>
#include <util.h>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

#ifndef VERILATOR_RESET_VALUE
#define VERILATOR_RESET_VALUE 2
#endif

#if (VX_CFG_XLEN == 32)
typedef uint32_t Word;
#elif (VX_CFG_XLEN == 64)
typedef uint64_t Word;
#else
#error unsupported VX_CFG_XLEN
#endif

#define VL_WDATA_GETW(lwp, i, n, w) \
  VL_SEL_IWII(0, n * w, 0, 0, lwp, i * w, w)

using namespace vortex;

static uint64_t timestamp = 0;

double sc_time_stamp() {
  return timestamp;
}

///////////////////////////////////////////////////////////////////////////////

static uint64_t trace_start_time = TRACE_START_TIME;
static uint64_t trace_stop_time  = TRACE_STOP_TIME;

bool sim_trace_enabled() {
  if (timestamp >= trace_start_time
   && timestamp < trace_stop_time)
    return true;
  return false;
}

///////////////////////////////////////////////////////////////////////////////

class Processor::Impl {
public:
  Impl() {
    for (uint32_t s = 0; s < DramSim::num_systems(); ++s) {
      dram_sims_.emplace_back(new DramSim(DramSim::Config{
        DramSim::channels_per_system(), s * DramSim::channels_per_system(), false}));
    }

    // restart sim time so a re-created model registers at time zero
    timestamp = 0;

    // A context of our own rather than the process-wide default. A model
    // registers a trace callback on its context at construction, and
    // VerilatedContext::addModel has no counterpart -- the registration lives as
    // long as the context does. On the shared default context those entries
    // accumulate across device opens and keep naming models that have since been
    // deleted, so tracing a second open walks the list and dereferences freed
    // memory. Per-context, the list dies with the models it names. Reset values,
    // the seed and the assertion window are per-context settings and move with it.
    context_ = new VerilatedContext();

    // force random values for uninitialized signals
    context_->randReset(VERILATOR_RESET_VALUE);
    context_->randSeed(50);

  #ifndef TRAFFIC_STATS
    if (auto file = std::getenv("TRAFFIC_STATS"); file && *file) {
      std::fprintf(stderr, "TRAFFIC_STATS: this simulator was built without traffic counters; build it with TRAFFIC_STATS set\n");
      std::exit(1);
    }
  #endif

    // turn off assertion before reset
    context_->assertOn(false);

    vl_ram_stats(context_);

    // create device instance
    device_ = new Vrtlsim_shim(context_);

  #ifdef VCD_OUTPUT
    context_->traceEverOn(true);
    tfp_ = new VerilatedVcdC();
    device_->trace(tfp_, 99);
    const char* vcd_file = std::getenv("VCD_FILE");
    tfp_->open(vcd_file ? vcd_file : "trace.vcd");
  #endif

  #ifdef SAIF_OUTPUT
    saif_.reset(new SaifTrace(context_, device_, trace_start_time, trace_stop_time));
  #endif

    ram_ = nullptr;

    // reset the device
    this->reset();

    // A program that leaks a reference to the device never destroys the model;
    // its use counters and activity file are written when the program exits.
  #ifndef SAIF_OUTPUT
    if (std::getenv("RAM_STATS"))
  #endif
    {
      static bool once = false;
      if (!once) {
        once = true;
        std::atexit([] {
          if (open_)
            open_->finish_model();
        });
      }
      open_ = this;
    }

    // Turn on assertion after reset
    context_->assertOn(true);
  }

  ~Impl() {
    this->cout_flush();

    std::vector<const DramSim*> systems;
    for (auto& d : dram_sims_) {
      systems.push_back(d.get());
    }
    DramSim::print_perf(systems.data(), systems.size());

  #ifdef VCD_OUTPUT
    tfp_->close();
    delete tfp_;
  #endif
    this->finish_model();

    // Model before context: the model holds a reference to the context it was
    // built with, so releasing the context first would leave that reference
    // dangling through the model's own destruction.
    delete device_;
    delete context_;
  #ifdef TRAFFIC_STATS
    TrafficStats::finish();
  #endif
  }

  void finish_model() {
    if (open_ == this)
      open_ = nullptr;
  #ifdef SAIF_OUTPUT
    saif_.reset();
  #endif
    device_->final();
  }

  void cout_flush() {
    for (auto& buf : print_bufs_) {
      auto str = buf.second.str();
      if (!str.empty()) {
        std::cout << "#" << buf.first << ": " << str << std::endl;
      }
    }
  }

  void attach_ram(RAM* ram) {
    ram_ = ram;
  }

  void run(HostMonitor* monitor, CoutDrainer* cout_drainer) {
  #ifndef NDEBUG
    std::cout << std::dec << timestamp << ": [sim] run()" << std::endl;
  #endif
  #ifdef TRAFFIC_STATS
    TrafficStats::begin(TrafficStats::clock());
  #endif
    const uint64_t start_time = timestamp;
    // pulse start for one cycle
    device_->start = 1;
    this->tick();
    device_->start = 0;

    // Upper bound on the post-start wait for busy (see below); a no-work frame
    // never asserts busy, so the wait must not be unbounded.
    constexpr uint32_t NO_WORK_TIMEOUT = 100000;

    // wait for device to go busy. A frame may legitimately have no work — e.g. a
    // fully-culled graphics draw whose rasterizer emits zero fragment waves — and
    // then busy never re-asserts after the start pulse. Bound the wait so such a
    // frame drains immediately instead of spinning forever. Real work asserts
    // busy within a few cycles of start, far below this window.
    for (uint32_t i = 0; !device_->busy && i < NO_WORK_TIMEOUT; ++i) {
      this->tick();
    }

    // wait for device to go idle, or for the HTIF tohost write.
    //
    // Standalone rtlsim has no host runtime, so a kernel that uses
    // vx_printf would back-pressure on a full COUT ring forever unless
    // it's drained here (cf. Device::drain_cout). Drainer is only wired
    // by sim/rtlsim/main.cpp — the runtime path leaves it null so the
    // runtime's own drainer is the sole COUT consumer.
    while (device_->busy) {
      this->tick();
      if (cout_drainer) cout_drainer->tick();
      if (monitor && monitor->enabled() && monitor->tick(*ram_))
        break;
    }
  #ifdef TRAFFIC_STATS
    TrafficStats::end(TrafficStats::clock());
  #endif
    LaunchCycles::add((timestamp - start_time) / 2);   // two steps a cycle
    if (cout_drainer) cout_drainer->tick(); // final flush

    this->cout_flush();
  }

  int dcr_write(uint32_t addr, uint32_t value) {
  #ifdef TRAFFIC_STATS
    if (addr == VX_DCR_KMU_STARTUP_ARG0 || addr == VX_DCR_KMU_STARTUP_ARG1) {
      TrafficStats::arguments(TrafficStats::clock());
    }
  #endif
    device_->dcr_req_valid = 1;
    device_->dcr_req_rw    = 1;
    device_->dcr_req_addr  = addr;
    device_->dcr_req_data  = value;
    this->tick();
    device_->dcr_req_valid = 0;
    this->tick();
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    device_->dcr_req_valid = 1;
    device_->dcr_req_rw    = 0;
    device_->dcr_req_addr  = addr;
    device_->dcr_req_data  = tag;
    this->tick();
    device_->dcr_req_valid = 0;
    this->tick();
    // READ response is returned when dcr_rsp_valid is high
    while (!device_->dcr_rsp_valid) {
      this->tick();
    }
    *value = device_->dcr_rsp_data;
    return 0;
  }

private:

  void reset() {
    this->mem_bus_reset();
    this->dcr_bus_reset();

    print_bufs_.clear();

    pending_reads_.clear();
    for (auto& d : dram_sims_) {
      d->reset();
    }

    device_->start = 0;
    device_->reset = 1;

    // Hold reset high until all internal pipeline state are initialized.
    for (int i = 0; i < VX_CFG_RESET_DELAY; ++i) {
      device_->clk = 0;
      this->eval();
      device_->clk = 1;
      this->eval();
    }

    device_->reset = 0;

    // Pump clocks after reset drops to allow internal pipeline states to settle.
    for (int i = 0; i < VX_CFG_RESET_DELAY; ++i) {
      device_->clk = 0;
      this->eval();
      device_->clk = 1;
      this->eval();
    }

    for (int b = 0; b < VX_CFG_DRAM_CHANNELS; ++b) {
      device_->mem_req_ready[b] = 1;
    }
  }

  void tick() {
  #ifdef TRAFFIC_STATS
    ++TrafficStats::clock();
  #endif
    device_->clk = 0;
    this->eval();

    this->mem_bus_eval(0);

    device_->clk = 1;
    this->eval();

    this->mem_bus_eval(1);

    for (auto& d : dram_sims_) {
      d->tick();
    }

  #ifndef NDEBUG
    fflush(stdout);
  #endif
  }

  void eval() {
    device_->eval();
  #ifdef VCD_OUTPUT
    if (sim_trace_enabled()) {
      tfp_->dump(timestamp);
    }
  #endif
  #ifdef SAIF_OUTPUT
    saif_->dump(timestamp);
  #endif
    ++timestamp;
  }

  void mem_bus_reset() {
    for (int b = 0; b < VX_CFG_DRAM_CHANNELS; ++b) {
      device_->mem_req_ready[b] = 0;
      device_->mem_rsp_valid[b] = 0;
    }
  }

  void mem_bus_eval(bool clk) {
    if (!clk) {
      for (int b = 0; b < VX_CFG_DRAM_CHANNELS; ++b) {
        mem_rd_rsp_ready_[b] = device_->mem_rsp_ready[b];
      }
      return;
    }

    for (int b = 0; b < VX_CFG_DRAM_CHANNELS; ++b) {
      auto& dram = this->dram_of(b);
      uint32_t ch = b % DramSim::channels_per_system();

      // Responses in completion order.
      if (device_->mem_rsp_valid[b] && mem_rd_rsp_ready_[b]) {
        device_->mem_rsp_valid[b] = 0;
      }
      if (device_->mem_rsp_valid[b] == 0 && dram.rsp_valid(ch)) {
        auto it = pending_reads_.find(dram.rsp_peek(ch).tag);
        device_->mem_rsp_valid[b] = 1;
        memcpy(VDataCast<void*, VX_CFG_DRAM_PORT_DATA_SIZE>::get(device_->mem_rsp_data[b]), it->second.data.data(), VX_CFG_DRAM_PORT_DATA_SIZE);
        device_->mem_rsp_tag[b] = it->second.tag;
        pending_reads_.erase(it);
        dram.rsp_pop(ch);
      }

      // The request visible now fires at the next edge when the channel takes it.
      bool rw = device_->mem_req_rw[b];
      bool ready = !device_->mem_req_valid[b] || dram.can_accept(ch, rw);
      device_->mem_req_ready[b] = ready;
      if (!(device_->mem_req_valid[b] && ready))
        continue;

      uint64_t local_addr = uint64_t(device_->mem_req_addr[b]) * VX_CFG_DRAM_PORT_DATA_SIZE;
      uint64_t byte_addr = vx_hash_unplace(DramSim::global_addr(b, local_addr));
      uint64_t byteen = ~uint64_t(0);
      if (rw) {
        byteen = device_->mem_req_byteen[b];
        auto data = VDataCast<uint8_t*, VX_CFG_DRAM_PORT_DATA_SIZE>::get(device_->mem_req_data[b]);
        for (int i = 0; i < VX_CFG_DRAM_PORT_DATA_SIZE; i++) {
          if ((byteen >> i) & 0x1) {
            (*ram_)[byte_addr + i] = data[i];
          }
        }
      }
      uint32_t sectors = DramSim::sector_mask(local_addr, VX_CFG_DRAM_PORT_DATA_SIZE, byteen);
      if (sectors == 0)
        continue;
      uint64_t id = next_id_++;
      if (!rw) {
        auto& p = pending_reads_[id];
        p.tag = device_->mem_req_tag[b];
        ram_->read(p.data.data(), byte_addr, VX_CFG_DRAM_PORT_DATA_SIZE);
      }
      dram.send(DramSim::Req{ch, local_addr, sectors, rw, id});
    }
  }

  void dcr_bus_reset() {
    device_->dcr_req_valid = 0;
    device_->dcr_req_rw    = 0;
  }

  void wait(uint32_t cycles) {
    for (int i = 0; i < cycles; ++i) {
      this->tick();
    }
  }

private:

  struct pending_read_t {
    std::array<uint8_t, VX_CFG_DRAM_PORT_DATA_SIZE> data;
    uint64_t tag;
  };

  DramSim& dram_of(uint32_t channel) {
    return *dram_sims_.at(channel / DramSim::channels_per_system());
  }

  std::unordered_map<int, std::stringstream> print_bufs_;

  std::unordered_map<uint64_t, pending_read_t> pending_reads_;
  uint64_t next_id_ = 0;

  std::array<bool, VX_CFG_DRAM_CHANNELS> mem_rd_rsp_ready_;

  std::vector<std::unique_ptr<DramSim>> dram_sims_;

  VerilatedContext* context_;
  Vrtlsim_shim* device_;

  RAM* ram_;

#ifdef VCD_OUTPUT
  VerilatedVcdC *tfp_;
#endif
#ifdef SAIF_OUTPUT
  std::unique_ptr<SaifTrace> saif_;
#endif
  static inline Impl* open_ = nullptr;
};

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new Impl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::run(HostMonitor* monitor, CoutDrainer* cout_drainer) {
  impl_->run(monitor, cout_drainer);
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}