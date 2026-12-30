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

// Routing: the next stop of a request, from its header alone. An SM sends to
// its own partition's slice of the line's index. A slice passes on what is
// homed elsewhere, whoever sent it: `leave` takes it past the tag lookup into
// its own queue, so a busy partition link holds up no local request. With
// remote caching such a request takes the lookup first and `dst` is where a
// miss goes.
module VX_noc_route import VX_noc_pkg::*; #(
    parameter REMOTE_CACHING = 0
) (
    input  noc_node_t self,
    input  noc_home_t home,
    output noc_node_t dst,
    output wire       leave
);
    wire at_slice = (self.kind == NOC_SLICE);
    wire at_home  = (home.part == self.part) && (home.slice == self.index);

    assign dst.part  = at_slice ? home.part : self.part;
    assign dst.kind  = NOC_SLICE;
    assign dst.index = home.slice;

    assign leave = at_slice && !at_home && (REMOTE_CACHING == 0);

endmodule
