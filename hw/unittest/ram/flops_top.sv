// Memories that become flip-flops, for synth_scripts.sh and for a run of a real synthesis.

module chk_one (input clk, input reset, input read, input write, input [3:0] wmask, input [8:0] addr, input [31:0] wdata, output [31:0] rdata);
  VX_ram #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW")) m (.clk(clk), .reset(reset), .read(read), .raddr(addr), .rd_ready(),
    .rdata(rdata), .write(write), .wmask(wmask), .waddr(addr), .wdata(wdata), .wr_ready());
endmodule

// A VX_ram with a macro (16,384 bits) beside one that states flip-flops, 16,896 of them.
module chk_half (input clk, input reset, input [1:0] read, input [1:0] write, input [3:0] wmask, input [8:0] addr, input [32:0] wdata, output [31:0] rdata, output [32:0] old);
  chk_one good (.clk(clk), .reset(reset), .read(read[0]), .write(write[0]), .wmask(wmask), .addr(addr), .wdata(wdata[31:0]), .rdata(rdata));
  VX_ram #(.DATAW(33), .SIZE(512), .LATENCY(0), .STORE("FLOPS")) bad (.clk(clk), .reset(reset), .read(read[1]), .raddr(addr), .rd_ready(),
    .rdata(old), .write(write[1]), .wmask(1'b1), .waddr(addr), .wdata(wdata), .wr_ready());
endmodule

// 64 x 33 bits without a wrapper.
module chk_twin (input clk, input write, input [5:0] addr, input [32:0] wdata, output [32:0] rdata);
  reg [32:0] ram [0:63];
  always @(posedge clk) if (write) ram[addr] <= wdata;
  assign rdata = ram[addr];
endmodule

// The same and arrays without any wrapper: 64 x 32 is a memory, 63 x 40 has too few words, 64 x 31 too few bits.
// Two copies of a 64 x 33, and one with two unpacked dimensions, 64 x 4 x 8.
module chk_bare (input clk, input reset, input [1:0] read, input [7:0] write, input [3:0] wmask, input [8:0] addr, input [39:0] wdata,
  output [31:0] rdata, output [32:0] old, output [31:0] a, output [39:0] b, output [30:0] c,
  output [65:0] d, output [7:0] e);
  chk_half half (.clk(clk), .reset(reset), .read(read), .write(write[1:0]), .wmask(wmask), .addr(addr), .wdata(wdata[32:0]), .rdata(rdata), .old(old));
  reg [31:0] big [0:63];
  reg [39:0] few [0:62];
  reg [30:0] thin [0:63];
  reg [7:0] grid [0:63][0:3];
  for (genvar i = 0; i < 2; ++i) begin : g_twin
    chk_twin twin (.clk(clk), .write(write[5 + i]), .addr(addr[5:0]), .wdata(wdata[32:0]), .rdata(d[i * 33 +: 33]));
  end
  always @(posedge clk) begin
    if (write[2]) big[addr[5:0]] <= wdata[31:0];
    if (write[3]) few[addr[5:0]] <= wdata;
    if (write[4]) thin[addr[5:0]] <= wdata[30:0];
    if (write[7]) grid[addr[5:0]][addr[7:6]] <= wdata[7:0];
  end
  assign a = big[addr[5:0]];
  assign b = few[addr[5:0]];
  assign c = thin[addr[5:0]];
  assign e = grid[addr[5:0]][addr[7:6]];
endmodule
