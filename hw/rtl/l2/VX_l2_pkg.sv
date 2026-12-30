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

`include "VX_define.vh"

package VX_l2_pkg;
    import VX_noc_pkg::*;

`IGNORE_UNUSED_BEGIN

    // Shape of a slice. A lane is a tag bank with its own queues and miss
    // entries; the lanes of a group share one data bank per sector.
    localparam L2_LANES         = `VX_CFG_L2_SLICE_LANES;
    localparam L2_GROUPS        = `VX_CFG_L2_SLICE_GROUPS;
    localparam L2_FORWARDS      = `VX_CFG_L2_SLICE_FORWARDS;
    localparam L2_SLOTS         = `VX_CFG_L2_SLICE_SLOTS;
    localparam L2_IOS           = `VX_CFG_L2_SLICE_IOS;
    localparam L2_FENCES        = `VX_CFG_L2_SLICE_FENCES;
    localparam L2_MEM_BYTES     = `VX_CFG_L2_SLICE_MEM_BYTES;

    localparam L2_SETS          = `VX_CFG_L2_SLICE_SETS;
    localparam L2_WAYS          = `VX_CFG_L2_SLICE_WAYS;
    localparam L2_ENTRIES       = `VX_CFG_L2_SLICE_ENTRIES;
    localparam L2_RECORDS       = `VX_CFG_L2_SLICE_RECORDS;
    localparam L2_OPERANDS      = `VX_CFG_L2_SLICE_OPERANDS;
    localparam L2_LANE_QUEUE    = `VX_CFG_L2_SLICE_LANE_QUEUE;
    localparam L2_BANK_QUEUE    = `VX_CFG_L2_SLICE_BANK_QUEUE;
    localparam L2_FETCHES       = `VX_CFG_L2_SLICE_FETCHES;
    localparam L2_LINES         = `VX_CFG_L2_SLICE_LINES;
    localparam L2_BEATS         = `VX_CFG_L2_SLICE_BEATS;
    localparam L2_UNACKED       = `VX_CFG_L2_SLICE_WRITES;
    localparam L2_STATIONS      = `VX_CFG_L2_SLICE_STATIONS;

    localparam L2_TAG_LATENCY   = `VX_CFG_L2_SLICE_TAG_LATENCY;
    localparam L2_TAG_INTERVAL  = `VX_CFG_L2_SLICE_TAG_INTERVAL;
    localparam L2_DATA_LATENCY  = `VX_CFG_L2_SLICE_DATA_LATENCY;
    localparam L2_DATA_INTERVAL = `VX_CFG_L2_SLICE_DATA_INTERVAL;
    localparam L2_OPER_LATENCY  = `VX_CFG_L2_SLICE_OPER_LATENCY;
    localparam L2_FLOAT_LATENCY = `VX_CFG_L2_SLICE_FLOAT_LATENCY;

    localparam L2_PER_GROUP     = L2_LANES / L2_GROUPS;
    localparam L2_BANKS         = L2_GROUPS * NOC_SECTORS;
    localparam L2_ROWS          = L2_PER_GROUP * L2_SETS * L2_WAYS;
    localparam L2_MEM_SECTORS   = L2_MEM_BYTES / NOC_SECTOR_SIZE;

    localparam L2_LANEW         = `LOG2UP(L2_LANES);
    localparam L2_LANE_BITS     = `CLOG2(L2_LANES);
    localparam L2_BANKW         = `LOG2UP(L2_BANKS);
    localparam L2_SECTW         = `CLOG2(NOC_SECTORS);
    localparam L2_SETW          = `LOG2UP(L2_SETS);
    localparam L2_WAYW          = `LOG2UP(L2_WAYS);
    localparam L2_ROWW          = `LOG2UP(L2_ROWS);
    localparam L2_ENTW          = `LOG2UP(L2_ENTRIES);
    localparam L2_RECW          = `LOG2UP(L2_RECORDS);   // bit 0 is the bank
    localparam L2_OPERW         = `LOG2UP(L2_OPERANDS);  // likewise
    localparam L2_LINEW         = `LOG2UP(L2_LINES);
    localparam L2_BEATW         = `LOG2UP(L2_BEATS);
    localparam L2_SLOTW         = `LOG2UP(L2_SLOTS);
    localparam L2_IOW           = `LOG2UP(L2_IOS);
    localparam L2_FENCEW        = `LOG2UP(L2_FENCES);
    localparam L2_HARTW         = NOC_PART_WIDTH + NOC_INDEX_WIDTH + NOC_WARP_WIDTH + NOC_THREAD_WIDTH;

    // Inputs and outputs that exist twice.
    localparam L2_XBAR          = 0;    // towards the crossbars
    localparam L2_LINK          = 1;    // towards the partition link

`IGNORE_UNUSED_END

    // What passes a lane's decision stage.
    typedef enum logic [2:0] {
        L2_LOOK  = 3'd0,    // a request sees the tags for the first time
        L2_AGAIN = 3'd1,    // a request that waited for its sectors
        L2_FILL  = 3'd2,    // sectors from memory
        L2_WALK  = 3'd3,    // a flush empties one way of one set
        L2_MARK  = 3'd4     // a fence, which only has to pass
    } l2_kind_e;

    // What a request that has to wait brings back to the decision stage.
    typedef struct packed {
        logic [NOC_SECTORS-1:0] smask;
        logic                   data;       // answered with its sectors
        logic                   out;        // the side that gets the answer
        logic                   store;
        logic                   nokeep;
    } l2_info_t;

    // The packet's trace id exists in simulation only. (The synthesis flows expand
    // macros file by file, so the packet package's own macro does not reach here.)
`ifdef SIMULATION
    `define L2_TRACE_FIELD logic [NOC_TRACE_WIDTH-1:0] trace;
`else
    `define L2_TRACE_FIELD
`endif

    // What only the data path wants to know. It waits in a memory.
    typedef struct packed {
        `L2_TRACE_FIELD
        logic                                  push;    // the receivers are the operand
        noc_node_t                             ret;
        logic [NOC_TAG_WIDTH-1:0]              tag;
        logic                                  atomic;
        logic [4:0]                            aop;
        logic [1:0]                            esize;
        noc_ekind_e                            ekind;
        logic                                  sc_fail;
        logic [NOC_SECTORS-1:0]                held;    // sectors with an operand
        logic [NOC_SECTORS-1:0][L2_OPERW-1:0]  operand;
    } l2_rest_t;

    typedef struct packed {
        l2_rest_t                   rest;
        l2_info_t                   info;
        logic                       ack;        // answered as soon as its order is fixed
        logic                       mark;       // has no sectors
        logic                       fence;
        logic [L2_FENCEW-1:0]       fence_id;
        logic [NOC_ADDR_WIDTH-1:0]  addr;
        noc_home_t                  home;
        logic [L2_SETW-1:0]         set;
        logic [NOC_SECTORS-1:0]     need;       // sectors that have to be there
        logic [L2_HARTW-1:0]        hart;
    } l2_req_t;

    typedef enum logic [1:0] {
        L2_READ   = 2'd0,
        L2_WRITE  = 2'd1,
        L2_ATOMIC = 2'd2,
        L2_REFILL = 2'd3
    } l2_access_e;

    // One place of a data bank's queue: the read of a victim, then the access.
    typedef struct packed {
        logic [L2_ROWW-1:0]     row;
        logic                   evict;
        logic                   op;
        logic [L2_LINEW-1:0]    line;           // the victim's place
        l2_access_e             kind;
        logic                   has_operand;    // of a read: receivers of a push
        logic [L2_OPERW-1:0]    operand;
        logic                   has_slot;
        logic                   out;
        logic [L2_SLOTW-1:0]    slot;
        logic [L2_BEATW-1:0]    beat;
        logic                   sc_fail;
        logic [4:0]             aop;
        logic [1:0]             esize;
        noc_ekind_e             ekind;
    } l2_access_t;

    // A place among the replies of one side.
    typedef struct packed {
        logic                   valid;
        logic                   out;
        logic [L2_SLOTW-1:0]    slot;
    } l2_place_t;

    typedef struct packed {
        l2_place_t              place;
        `L2_TRACE_FIELD
        noc_rsp_op_e            op;
        noc_node_t              dst;
        logic [NOC_TAG_WIDTH-1:0] tag;
        logic [NOC_SECTORS-1:0] smask;
        logic [NOC_SECTORS-1:0] left;           // sectors still to come
    } l2_arm_t;

    // The answer to an I/O access or a fence.
    typedef struct packed {
        `L2_TRACE_FIELD
        noc_node_t              dst;
        logic [NOC_TAG_WIDTH-1:0] tag;
        logic [NOC_SECTORS-1:0] smask;
    } l2_answer_t;

    typedef struct packed {
        logic [NOC_ADDR_WIDTH-1:0] addr;
        logic [NOC_SECTORS-1:0]    smask;
        logic [L2_ENTW-1:0]        ent;
    } l2_fetch_t;

    // An I/O access on its way to memory.
    typedef struct packed {
        `L2_TRACE_FIELD
        logic                      read;
        logic [NOC_ADDR_WIDTH-1:0] addr;
        logic [NOC_SECTORS-1:0]    smask;
    } l2_io_t;

    // Requests to memory, by the lowest bits of their tag.
    typedef enum logic [1:0] {
        L2_MEM_FETCH  = 2'd0,
        L2_MEM_VICTIM = 2'd1,
        L2_MEM_IO     = 2'd2
    } l2_mem_e;

    typedef struct packed {
        `L2_TRACE_FIELD
        noc_req_hdr_t              hdr;
        logic [L2_MEM_BYTES-1:0]   byteen;
        logic [L2_MEM_BYTES*8-1:0] data;
    } l2_mem_req_t;

    typedef struct packed {
        noc_rsp_hdr_t              hdr;
        logic [L2_MEM_BYTES*8-1:0] data;
    } l2_mem_rsp_t;

    // Simulation: these sectors of a request have just got their place in the
    // order of their line.
    typedef struct packed {
        `L2_TRACE_FIELD
        logic                   valid;
        logic [NOC_SECTORS-1:0] smask;
        logic                   sc_fail;
    } l2_commit_t;

    // What a lane's request had to wait for.
    typedef enum logic [1:0] {
        L2_NO_ENTRY  = 2'd0,
        L2_NO_RECORD = 2'd1,
        L2_NO_LINE   = 2'd2,
        L2_NO_WAY    = 2'd3
    } l2_wait_e;

    localparam L2_WAITS = 4;

    // A request that this slice serves, once each.
    typedef enum logic [1:0] {
        L2_READS   = 2'd0,
        L2_WRITES  = 2'd1,
        L2_ATOMICS = 2'd2
    } l2_class_e;

    localparam L2_CLASSES = 3;

    typedef struct packed {
        logic                      valid;
        logic                      other;       // asked by an SM of another partition
        l2_class_e                 kind;
        logic [NOC_LEN_WIDTH-1:0]  sectors;
    } l2_count_t;

    // Counters since the last reset; l2_ports::Perf is the C++ form.
    typedef logic [VX_gpu_pkg::PERF_CTR_BITS-1:0] l2_ctr_t;

    typedef struct packed {
        l2_ctr_t reads;
        l2_ctr_t writes;
    } l2_bank_perf_t;

    typedef struct packed {
        l2_ctr_t                          cycles;
        l2_ctr_t [L2_WAITS-1:0]           waits;        // by l2_wait_e
        l2_bank_perf_t [L2_LANES-1:0]     tags;
        l2_bank_perf_t [L2_BANKS-1:0]     data;
        l2_bank_perf_t [2*L2_LANES-1:0]   operands;
        l2_bank_perf_t [2*L2_LANES-1:0]   records;
        l2_ctr_t [L2_CLASSES-1:0][1:0]    requests;     // by l2_class_e and `other`
        l2_ctr_t [L2_CLASSES-1:0][1:0]    bytes;
        l2_ctr_t                          fwd_flits;
        l2_ctr_t                          hits;
        l2_ctr_t                          misses;
        l2_ctr_t                          mem_reads;
        l2_ctr_t                          mem_read_bytes;
        l2_ctr_t                          mem_writes;
        l2_ctr_t                          mem_write_bytes;
    } l2_perf_t;

    // Primitive polynomials over GF(2) without their leading term, one per degree.
    function automatic logic [15:0] l2_poly(input integer degree);
        case (degree)
            1:  return 16'h0001;
            2:  return 16'h0003;
            3:  return 16'h0003;
            4:  return 16'h0003;
            5:  return 16'h0005;
            6:  return 16'h0003;
            7:  return 16'h0003;
            8:  return 16'h001d;
            9:  return 16'h0011;
            10: return 16'h0009;
            11: return 16'h0005;
            12: return 16'h0053;
            default: return 16'h0000;
        endcase
    endfunction

    // x^n modulo the polynomial of this degree.
    function automatic logic [15:0] l2_residue(input integer n, input integer degree);
        logic [15:0] r;
        logic out;
        r = 16'(degree != 0);
        for (integer i = 0; i < n; ++i) begin
            out = r[(degree - 1) & 15];
            r   = (r << 1) & ((16'd1 << degree) - 16'd1);
            if (out) begin
                r ^= l2_poly(degree);
            end
        end
        return r;
    endfunction

endpackage
