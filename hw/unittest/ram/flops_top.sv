// Memories that become flip-flops, for synth_scripts.sh and for a run of a real synthesis.

module chk_one (input clk, input reset, input read, input write, input [3:0] wmask, input [8:0] addr, input [31:0] wdata, output [31:0] rdata);
  VX_ram #(.DATAW(32), .SIZE(512), .MASKW(4), .PORTS("1RW")) m (.clk(clk), .reset(reset), .read(read), .raddr(addr), .rd_ready(),
    .rdata(rdata), .write(write), .wmask(wmask), .waddr(addr), .wdata(wdata), .wr_ready());
endmodule

// A VX_ram with a macro (16,384 bits) beside a VX_sp_ram that has no output register and becomes 16,896 flip-flops.
module chk_half (input clk, input reset, input [1:0] read, input [1:0] write, input [3:0] wmask, input [8:0] addr, input [32:0] wdata, output [31:0] rdata, output [32:0] old);
  chk_one good (.clk(clk), .reset(reset), .read(read[0]), .write(write[0]), .wmask(wmask), .addr(addr), .wdata(wdata[31:0]), .rdata(rdata));
  VX_sp_ram #(.DATAW(33), .SIZE(512), .OUT_REG(0)) bad (.clk(clk), .reset(reset), .read(read[1]), .write(write[1]), .wren(1'b1),
    .addr(addr), .wdata(wdata), .rdata(old));
endmodule

// The same and arrays without any wrapper: 64 x 32 is a memory, 63 x 40 has too few words, 64 x 31 too few bits.
module chk_bare (input clk, input reset, input [1:0] read, input [4:0] write, input [3:0] wmask, input [8:0] addr, input [39:0] wdata,
  output [31:0] rdata, output [32:0] old, output [31:0] a, output [39:0] b, output [30:0] c);
  chk_half half (.clk(clk), .reset(reset), .read(read), .write(write[1:0]), .wmask(wmask), .addr(addr), .wdata(wdata[32:0]), .rdata(rdata), .old(old));
  reg [31:0] big [0:63];
  reg [39:0] few [0:62];
  reg [30:0] thin [0:63];
  always @(posedge clk) begin
    if (write[2]) big[addr[5:0]] <= wdata[31:0];
    if (write[3]) few[addr[5:0]] <= wdata;
    if (write[4]) thin[addr[5:0]] <= wdata[30:0];
  end
  assign a = big[addr[5:0]];
  assign b = few[addr[5:0]];
  assign c = thin[addr[5:0]];
endmodule
