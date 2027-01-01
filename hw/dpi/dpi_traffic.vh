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

`ifndef DPI_TRAFFIC_VH
`define DPI_TRAFFIC_VH

// Classes: 0 read, 1 write, 2 atomic, 3 other (sim/common/traffic_stats.h).
import "DPI-C" function int  dpi_traffic_open(input string level, input string client, input string place);
import "DPI-C" function void dpi_traffic_bytes(input int unit_id, input int cls, input int bytes);
import "DPI-C" function void dpi_traffic_line(input int unit_id, input int cls, input longint addr, input bit [127:0] byteen, input int size);
import "DPI-C" function void dpi_traffic_packet(input int unit_id, input int cls, input bit [127:0] byteen, input int size, input int slice, input int away);

`endif
