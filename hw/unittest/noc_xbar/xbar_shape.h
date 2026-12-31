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

// The shape of the network under test. The Makefile turns this file into
// xbar_shape.vh for the Verilog side; a build changes a value with -DXB_...=.

#ifndef XB_GPCS
#define XB_GPCS 1
#endif

#ifndef XB_CPCS
#define XB_CPCS 4
#endif

#ifndef XB_CPC_SMS
#define XB_CPC_SMS 4
#endif

// TPCs of a CPC. Above 1 an SM's index is not its place in the order of the CPCs, and
// the packets name the index (needs XB_DST_HIGH).
#ifndef XB_TPCS
#define XB_TPCS 1
#endif

#ifndef XB_MPS
#define XB_MPS 2
#endif

#ifndef XB_MP_SLICES
#define XB_MP_SLICES 8
#endif

#ifndef XB_LANES
#define XB_LANES 4
#endif

#ifndef XB_BLOCKS
#define XB_BLOCKS 2
#endif

// Whether an SM's request store at the CPC keeps a queue per slice.
#ifndef XB_SLICE_QUEUES
#define XB_SLICE_QUEUES 1
#endif

#ifndef XB_STAGES_0
#define XB_STAGES_0 0
#endif

#ifndef XB_STAGES_1
#define XB_STAGES_1 3
#endif

#ifndef XB_STAGES_2
#define XB_STAGES_2 0
#endif

#ifndef XB_CPC_DEPTH
#define XB_CPC_DEPTH 64
#endif

#ifndef XB_CPC_SRAM
#define XB_CPC_SRAM 0
#endif

#ifndef XB_MP_DEPTH
#define XB_MP_DEPTH 64
#endif

#ifndef XB_MP_SRAM
#define XB_MP_SRAM 1
#endif

#ifndef XB_RPL_DEPTH
#define XB_RPL_DEPTH 16
#endif

#ifndef XB_RPL_SRAM
#define XB_RPL_SRAM 0
#endif

// Whether a request leaves the MP only with a place for its answer in the reply store.
#ifndef XB_PLACES
#define XB_PLACES 0
#endif

// Whether a reply can go to several SMs of a GPC, 16 at most.
#ifndef XB_MULTICAST
#define XB_MULTICAST 0
#endif

// Cycles from an SM's request to its answer, without load.
#ifndef XB_ROUND_TRIP
#define XB_ROUND_TRIP 200
#endif

#ifndef XB_EGR_DEPTH
#define XB_EGR_DEPTH 16
#endif

#ifndef XB_SER
#define XB_SER 1
#endif

#ifndef XB_CLK_DIV
#define XB_CLK_DIV 1
#endif

#ifndef XB_CLK_MUL
#define XB_CLK_MUL 1
#endif

#ifndef XB_ENDS_TOO
#define XB_ENDS_TOO 1
#endif

#ifndef XB_REQ_W
#define XB_REQ_W 64
#endif

#ifndef XB_RSP_W
#define XB_RSP_W 64
#endif

#ifndef XB_REQ_LEN
#define XB_REQ_LEN 5
#endif

#ifndef XB_RSP_LEN
#define XB_RSP_LEN 1
#endif

#ifndef XB_DST_HIGH
#define XB_DST_HIGH 0
#endif
