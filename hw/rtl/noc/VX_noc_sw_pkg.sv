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

// Arithmetic of the switches between SMs and L2 slices that both ends of a link
// must agree on.
package VX_noc_sw_pkg;

    // Credits that keep a link busy: a flit's time, the way there and back, and
    // `pipe` more cycles from the choice of a flit to its wires.
    function automatic integer credits_for(
        input integer stages, input integer ser, input integer clk_div, input integer clk_mul,
        input integer max_len, input integer pipe
    );
        integer flit, trip;
        flit = ser * clk_div / clk_mul;
        trip = flit + clk_div + 2 * (stages * clk_div / clk_mul) + pipe;
        return (trip + flit - 1) / flit + max_len - 1;
    endfunction

    // The lane, of `lanes` that join two switches, of a packet from input i of a
    // switch with `inputs` of them to end d behind the other switch. A pair keeps
    // its order, the packets of one source and those to one destination spread, and
    // all lanes carry equally many pairs.
    function automatic integer lane_of(input integer i, input integer d, input integer inputs, input integer lanes);
        return (i * ((lanes > inputs) ? (lanes / inputs) : 1) + d) % lanes;
    endfunction

    // The first end d with that lane.
    function automatic integer first_end(input integer i, input integer lane, input integer inputs, input integer lanes);
        return (lane + lanes - lane_of(i, 0, inputs, lanes)) % lanes;
    endfunction

endpackage
