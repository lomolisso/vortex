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

#include <VX_config.h>
#include <vx_hash.h>
#include "types.h"

namespace vortex {

// Connects a requester to the shared memory path, where a request carries its place in memory
// instead of its address (RTL: VX_hash_place). Only Memory converts back, to index the RAM.
inline void bind_placed(SimChannel<MemReq>& src, SimChannel<MemReq>* dst) {
	src.bind(dst, [](const MemReq& req) {
		MemReq placed(req);
		placed.addr = vx_hash_place(req.addr);
		return placed;
	});
}

}
