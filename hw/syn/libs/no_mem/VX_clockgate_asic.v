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

// Stands in the sources until the flow replaces it with the library's cell (hw/syn/libs/icg).
// A gate that is still here has no cell: the module below does not exist, so the build stops there.
module VX_clockgate_asic (
    input  wire clk_in,
    input  wire en,
    output wire clk_out
);
    VX_clockgate_has_no_library_cell missing (
        .clk_in  (clk_in),
        .en      (en),
        .clk_out (clk_out)
    );
endmodule
