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

// Cache allocation: whether a slice keeps the line of a request it looked up.
// "Home only" keeps no line of another home, so there is one copy of each.
module VX_l2_alloc import VX_noc_pkg::*; #(
    parameter REMOTE_CACHING = 0
) (
    input  noc_node_t self,
    input  noc_home_t home,
    input  noc_hint_e hint,
    output wire       keep
);
    `UNUSED_VAR (self.kind)

    wire at_home = (home.part == self.part) && (home.slice == self.index);

    assign keep = (at_home || (REMOTE_CACHING != 0)) && (hint != NOC_HINT_NO_KEEP);

endmodule
