// A guard band: words behind a result that no thread of the kernel may change.
//
// A launch has whole blocks only, so the last block also starts the threads beyond
// the last point. Either the kernel ends them, or the buffers hold whole blocks.
// A band of one block catches every thread that one block too many can start.
#ifndef GUARD_BAND_H
#define GUARD_BAND_H

#include <vortex2.h>
#include <cstdint>
#include <cstdio>
#include <vector>

class GuardBand {
public:
  GuardBand(uint64_t offset, uint32_t words)
    : offset_(offset), words_(words), readback_(words, 0) {
    for (uint32_t i = 0; i < words; ++i)
      words_[i] = 0xc3a50000u + i;
  }

  uint64_t end() const { return offset_ + bytes(); }

  // Before the launch. The band must outlive the queue's work.
  vx_result_t write(vx_queue_h queue, vx_buffer_h buffer) const {
    return vx_enqueue_write(queue, buffer, offset_, words_.data(), bytes(), 0, nullptr, nullptr);
  }

  // After the launch. Counts the words that changed.
  vx_result_t check(vx_queue_h queue, vx_buffer_h buffer, int* errors) {
    vx_event_h ev = nullptr;
    auto r = vx_enqueue_read(queue, readback_.data(), buffer, offset_, bytes(), 0, nullptr, &ev);
    if (r != VX_SUCCESS)
      return r;
    r = vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE);
    vx_event_release(ev);
    if (r != VX_SUCCESS)
      return r;
    for (uint32_t i = 0; i < words_.size(); ++i) {
      if (readback_[i] == words_[i])
        continue;
      if ((*errors)++ < 16)
        std::printf("*** guard band: word %u behind the result is 0x%08x\n", i, readback_[i]);
    }
    return VX_SUCCESS;
  }

private:
  uint64_t bytes() const { return words_.size() * sizeof(uint32_t); }

  uint64_t offset_;
  std::vector<uint32_t> words_;
  std::vector<uint32_t> readback_;
};

#endif
