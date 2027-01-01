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

#include <traffic_stats.h>
#include "svdpi.h"

using vortex::TrafficClass;
using vortex::TrafficStats;

extern "C" {
  int  dpi_traffic_open(const char* level, const char* client, const char* place);
  void dpi_traffic_bytes(int unit_id, int cls, int bytes);
  void dpi_traffic_line(int unit_id, int cls, long long addr, const svBitVecVal* byteen, int size);
  void dpi_traffic_packet(int unit_id, int cls, const svBitVecVal* byteen, int size, int slice, int away);
}

int dpi_traffic_open(const char* level, const char* client, const char* place) {
  return TrafficStats::on() ? int(TrafficStats::open(level, client, place)) : -1;
}

void dpi_traffic_bytes(int unit_id, int cls, int bytes) {
  TrafficStats::add_bytes(unit_id, TrafficStats::clock(), TrafficClass(cls), bytes);
}

void dpi_traffic_line(int unit_id, int cls, long long addr, const svBitVecVal* byteen, int size) {
  TrafficStats::add_line(unit_id, TrafficStats::clock(), TrafficClass(cls), addr, byteen, size);
}

void dpi_traffic_packet(int unit_id, int cls, const svBitVecVal* byteen, int size, int slice, int away) {
  TrafficStats::add_packet(unit_id, TrafficStats::clock(), TrafficClass(cls), byteen, size, slice, away != 0);
}
