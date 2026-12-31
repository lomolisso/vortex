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

#include "instr_trace.h"
#include <queue>
#include <vector>

namespace vortex {

class Core;

class Dispatcher : public SimObject<Dispatcher> {
public:
	// Per issue slice, the unit's dispatch queue.
	std::vector<SimChannel<instr_trace_t*>> Inputs;
	// Per block, what the unit accepts this cycle, or its input buffer.
	std::vector<SimChannel<instr_trace_t*>> Outputs;

	// queue_size: instructions a slice's queue holds, the limit of its dispatch credits.
	// out_buf: the unit has an input buffer; else the queues' outputs are its inputs.
	Dispatcher(const SimContext& ctx, const char* name, Core* core, uint32_t queue_size, bool out_buf, uint32_t block_size, uint32_t num_lanes);

	virtual ~Dispatcher();

	uint32_t queue_size() const { return queue_size_; }

	// Whether the slice's queue handed over an instruction's last packet in the
	// last tick; reading clears it.
	bool take_release(uint32_t iw) {
		bool released = released_.at(iw);
		released_.at(iw) = 0;
		return released;
	}

protected:
	virtual void on_reset();
	virtual void on_tick();

private:
	bool is_issued(const instr_trace_t* trace, uint32_t pid) const;

	Core*    core_;
	uint32_t queue_size_;
	bool     out_buf_;
	uint32_t block_size_;
	uint32_t num_lanes_;
	uint32_t num_blocks_;
	uint32_t num_packets_;
	uint32_t batch_idx_;
	uint32_t last_batch_; // the batch chosen last; reset: the last one
	std::vector<int> block_pids_;
	std::vector<uint8_t> released_;

	friend class SimObject<Dispatcher>;
};

}
