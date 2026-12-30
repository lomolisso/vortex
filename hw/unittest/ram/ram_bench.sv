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


// All configurations side by side. The two depths of queue have their own traffic.

module ram_bench #(
    parameter RAMS   = 43,
    parameter QUEUES = 12
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [2:0]  mode,
    input  wire [1:0]  push,  // 0: 128 entries, 1: 256
    input  wire [1:0]  pop,
    output wire [RAMS-1:0][31:0] ram_errors,
    output wire [RAMS-1:0][31:0] reads,
    output wire [RAMS-1:0][31:0] writes,
    output wire [RAMS-1:0][31:0] hits,
    output wire [RAMS-1:0][31:0] interval,
    output wire [RAMS-1:0]       one_port,
    output wire [QUEUES-1:0][31:0] queue_errors,
    output wire [QUEUES-1:0][31:0] compared
);
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(1), .INTERVAL(1)) masked_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[0]), .reads(reads[0]), .writes(writes[0]), .hits(hits[0]));
    assign interval[0] = 1; assign one_port[0] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(1), .INTERVAL(1)) tiled_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[1]), .reads(reads[1]), .writes(writes[1]), .hits(hits[1]));
    assign interval[1] = 1; assign one_port[1] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(1), .INTERVAL(1)) two_port_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[2]), .reads(reads[2]), .writes(writes[2]), .hits(hits[2]));
    assign interval[2] = 1; assign one_port[2] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(1), .INTERVAL(1)) two_port_new_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[3]), .reads(reads[3]), .writes(writes[3]), .hits(hits[3]));
    assign interval[3] = 1; assign one_port[3] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(1), .INTERVAL(1)) ways_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[4]), .reads(reads[4]), .writes(writes[4]), .hits(hits[4]));
    assign interval[4] = 1; assign one_port[4] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(1), .INTERVAL(1)) flops_l1_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[5]), .reads(reads[5]), .writes(writes[5]), .hits(hits[5]));
    assign interval[5] = 1; assign one_port[5] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(1), .INTERVAL(2)) masked_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[6]), .reads(reads[6]), .writes(writes[6]), .hits(hits[6]));
    assign interval[6] = 2; assign one_port[6] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(1), .INTERVAL(2)) tiled_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[7]), .reads(reads[7]), .writes(writes[7]), .hits(hits[7]));
    assign interval[7] = 2; assign one_port[7] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(1), .INTERVAL(2)) two_port_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[8]), .reads(reads[8]), .writes(writes[8]), .hits(hits[8]));
    assign interval[8] = 2; assign one_port[8] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(1), .INTERVAL(2)) two_port_new_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[9]), .reads(reads[9]), .writes(writes[9]), .hits(hits[9]));
    assign interval[9] = 2; assign one_port[9] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(1), .INTERVAL(2)) ways_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[10]), .reads(reads[10]), .writes(writes[10]), .hits(hits[10]));
    assign interval[10] = 2; assign one_port[10] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(1), .INTERVAL(2)) flops_l1_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[11]), .reads(reads[11]), .writes(writes[11]), .hits(hits[11]));
    assign interval[11] = 2; assign one_port[11] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(2), .INTERVAL(1)) masked_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[12]), .reads(reads[12]), .writes(writes[12]), .hits(hits[12]));
    assign interval[12] = 1; assign one_port[12] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(2), .INTERVAL(1)) tiled_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[13]), .reads(reads[13]), .writes(writes[13]), .hits(hits[13]));
    assign interval[13] = 1; assign one_port[13] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(2), .INTERVAL(1)) two_port_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[14]), .reads(reads[14]), .writes(writes[14]), .hits(hits[14]));
    assign interval[14] = 1; assign one_port[14] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(2), .INTERVAL(1)) two_port_new_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[15]), .reads(reads[15]), .writes(writes[15]), .hits(hits[15]));
    assign interval[15] = 1; assign one_port[15] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(2), .INTERVAL(1)) ways_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[16]), .reads(reads[16]), .writes(writes[16]), .hits(hits[16]));
    assign interval[16] = 1; assign one_port[16] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(2), .INTERVAL(1)) flops_l2_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[17]), .reads(reads[17]), .writes(writes[17]), .hits(hits[17]));
    assign interval[17] = 1; assign one_port[17] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(2), .INTERVAL(2)) masked_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[18]), .reads(reads[18]), .writes(writes[18]), .hits(hits[18]));
    assign interval[18] = 2; assign one_port[18] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(2), .INTERVAL(2)) tiled_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[19]), .reads(reads[19]), .writes(writes[19]), .hits(hits[19]));
    assign interval[19] = 2; assign one_port[19] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(2), .INTERVAL(2)) two_port_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[20]), .reads(reads[20]), .writes(writes[20]), .hits(hits[20]));
    assign interval[20] = 2; assign one_port[20] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(2), .INTERVAL(2)) two_port_new_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[21]), .reads(reads[21]), .writes(writes[21]), .hits(hits[21]));
    assign interval[21] = 2; assign one_port[21] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(2), .INTERVAL(2)) ways_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[22]), .reads(reads[22]), .writes(writes[22]), .hits(hits[22]));
    assign interval[22] = 2; assign one_port[22] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(2), .INTERVAL(2)) flops_l2_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[23]), .reads(reads[23]), .writes(writes[23]), .hits(hits[23]));
    assign interval[23] = 2; assign one_port[23] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(3), .INTERVAL(1)) masked_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[24]), .reads(reads[24]), .writes(writes[24]), .hits(hits[24]));
    assign interval[24] = 1; assign one_port[24] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(3), .INTERVAL(1)) tiled_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[25]), .reads(reads[25]), .writes(writes[25]), .hits(hits[25]));
    assign interval[25] = 1; assign one_port[25] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(3), .INTERVAL(1)) two_port_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[26]), .reads(reads[26]), .writes(writes[26]), .hits(hits[26]));
    assign interval[26] = 1; assign one_port[26] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(3), .INTERVAL(1)) two_port_new_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[27]), .reads(reads[27]), .writes(writes[27]), .hits(hits[27]));
    assign interval[27] = 1; assign one_port[27] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(3), .INTERVAL(1)) ways_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[28]), .reads(reads[28]), .writes(writes[28]), .hits(hits[28]));
    assign interval[28] = 1; assign one_port[28] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(3), .INTERVAL(1)) flops_l3_i1 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[29]), .reads(reads[29]), .writes(writes[29]), .hits(hits[29]));
    assign interval[29] = 1; assign one_port[29] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW"), .LATENCY(3), .INTERVAL(2)) masked_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[30]), .reads(reads[30]), .writes(writes[30]), .hits(hits[30]));
    assign interval[30] = 2; assign one_port[30] = 1'b1;
    ram_check #(.DATAW(72), .SIZE(1000), .MASKW(9), .PORTS("1RW"), .LATENCY(3), .INTERVAL(2)) tiled_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[31]), .reads(reads[31]), .writes(writes[31]), .hits(hits[31]));
    assign interval[31] = 2; assign one_port[31] = 1'b1;
    ram_check #(.DATAW(64), .SIZE(256), .LATENCY(3), .INTERVAL(2)) two_port_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[32]), .reads(reads[32]), .writes(writes[32]), .hits(hits[32]));
    assign interval[32] = 2; assign one_port[32] = 1'b0;
    ram_check #(.DATAW(64), .SIZE(256), .COLLISION("NEW"), .LATENCY(3), .INTERVAL(2)) two_port_new_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[33]), .reads(reads[33]), .writes(writes[33]), .hits(hits[33]));
    assign interval[33] = 2; assign one_port[33] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(512), .MASKW(2), .LATENCY(3), .INTERVAL(2)) ways_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[34]), .reads(reads[34]), .writes(writes[34]), .hits(hits[34]));
    assign interval[34] = 2; assign one_port[34] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .LATENCY(3), .INTERVAL(2)) flops_l3_i2 (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[35]), .reads(reads[35]), .writes(writes[35]), .hits(hits[35]));
    assign interval[35] = 2; assign one_port[35] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .COLLISION("NEW")) flops_new (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[36]), .reads(reads[36]), .writes(writes[36]), .hits(hits[36]));
    assign interval[36] = 1; assign one_port[36] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .MASKW(4), .COLLISION("OLD")) flops_old (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[37]), .reads(reads[37]), .writes(writes[37]), .hits(hits[37]));
    assign interval[37] = 1; assign one_port[37] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .PORTS("1RW")) flops_one_port (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[38]), .reads(reads[38]), .writes(writes[38]), .hits(hits[38]));
    assign interval[38] = 1; assign one_port[38] = 1'b1;
    ram_check #(.DATAW(32), .SIZE(32), .LATENCY(0), .COLLISION("OLD")) async_old (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[39]), .reads(reads[39]), .writes(writes[39]), .hits(hits[39]));
    assign interval[39] = 1; assign one_port[39] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .LATENCY(0), .COLLISION("NEW")) async_new (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[40]), .reads(reads[40]), .writes(writes[40]), .hits(hits[40]));
    assign interval[40] = 1; assign one_port[40] = 1'b0;
    ram_check #(.DATAW(32), .SIZE(32), .LATENCY(0)) async_x (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[41]), .reads(reads[41]), .writes(writes[41]), .hits(hits[41]));
    assign interval[41] = 1; assign one_port[41] = 1'b0;
    ram_check #(.DATAW(40), .SIZE(128), .LATENCY(0), .COLLISION("OLD"), .STORE("FLOPS")) large_flops (.clk(clk), .reset(reset), .mode(mode), .errors(ram_errors[42]), .reads(reads[42]), .writes(writes[42]), .hits(hits[42]));
    assign interval[42] = 1; assign one_port[42] = 1'b0;

    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(1), .INTERVAL(1)) q8_l1_i1 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[0]), .compared(compared[0]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(1), .INTERVAL(1), .OUT_REG(1)) q600_l1_i1 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[1]), .compared(compared[1]));
    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(2), .INTERVAL(1)) q8_l2_i1 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[2]), .compared(compared[2]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(2), .INTERVAL(1), .OUT_REG(1)) q600_l2_i1 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[3]), .compared(compared[3]));
    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(3), .INTERVAL(1)) q8_l3_i1 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[4]), .compared(compared[4]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(3), .INTERVAL(1), .OUT_REG(1)) q600_l3_i1 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[5]), .compared(compared[5]));
    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(1), .INTERVAL(2)) q8_l1_i2 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[6]), .compared(compared[6]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(1), .INTERVAL(2), .OUT_REG(1)) q600_l1_i2 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[7]), .compared(compared[7]));
    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(2), .INTERVAL(2)) q8_l2_i2 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[8]), .compared(compared[8]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(2), .INTERVAL(2), .OUT_REG(1)) q600_l2_i2 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[9]), .compared(compared[9]));
    queue_check #(.DATAW(8), .DEPTH(256), .LATENCY(3), .INTERVAL(2)) q8_l3_i2 (.clk(clk), .reset(reset), .push(push[1]), .pop(pop[1]), .errors(queue_errors[10]), .compared(compared[10]));
    queue_check #(.DATAW(600), .DEPTH(128), .LATENCY(3), .INTERVAL(2), .OUT_REG(1)) q600_l3_i2 (.clk(clk), .reset(reset), .push(push[0]), .pop(pop[0]), .errors(queue_errors[11]), .compared(compared[11]));

endmodule
