#include <vx_spawn2.h>
#include "common.h"

template <typename T>
static uint32_t bytes_of(uintptr_t area, uint32_t points, uint32_t gid) {
	auto table = (volatile T*)(area + bytes_table(sizeof(T), points));
	uint32_t errors = 0;
	for (uint32_t t = 0; t < BYTES_TURNS; ++t) {
		table[t * points + gid] = (T)~bytes_value(sizeof(T), t, gid);
		table[t * points + gid] = (T)bytes_value(sizeof(T), t, gid);
	}
	for (uint32_t t = 0; t < BYTES_TURNS; ++t) {
		errors += (table[t * points + gid] != (T)bytes_value(sizeof(T), t, gid));
	}
	return errors;
}

// Two harts of different warps send each other messages: who sees the flag must
// see the words written before the fence, and nothing of the round after.
static uint32_t messages(uintptr_t area, uint32_t points, uint32_t gid) {
	auto words = (volatile uint32_t*)(area + 15 * points * BYTES_TURNS);
	uint32_t peer = (gid + points / 2) % points;
	uint32_t errors = 0;
	for (uint32_t r = 1; r <= MSG_ROUNDS; ++r) {
		for (uint32_t w = 0; w < MSG_WORDS; ++w)
			words[w * points + gid] = msg_value(r, gid, w);
		__asm__ volatile("fence iorw, iorw" ::: "memory");
		words[MSG_WORDS * points + gid] = r;
		while (words[MSG_WORDS * points + peer] < r);
		__asm__ volatile("fence iorw, iorw" ::: "memory");
		for (uint32_t w = 0; w < MSG_WORDS; ++w)
			errors += (words[w * points + peer] != msg_value(r, peer, w));
		__asm__ volatile("fence iorw, iorw" ::: "memory");
		words[(MSG_WORDS + 1) * points + gid] = r;
		while (words[(MSG_WORDS + 1) * points + peer] < r);
	}
	return errors;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	uint64_t* src_ptr = (uint64_t*)arg->src_addr;
	uint32_t* dst_ptr = (uint32_t*)arg->dst_addr;

	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= arg->num_points) return; // the last block may be only partly used
	if (arg->bytes) {
		uint32_t errors = bytes_of<uint8_t>(arg->io_addr, arg->num_points, gid);
		errors += bytes_of<uint16_t>(arg->io_addr, arg->num_points, gid) << 4;
		errors += bytes_of<uint32_t>(arg->io_addr, arg->num_points, gid) << 8;
		errors += bytes_of<uint64_t>(arg->io_addr, arg->num_points, gid) << 12;
		errors += messages(arg->io_addr, arg->num_points, gid) << 16;
		dst_ptr[gid] = errors;
		return;
	}
	int32_t* addr_ptr = (int32_t*)(src_ptr[gid]);
	dst_ptr[gid] = arg->atomic ? __atomic_fetch_add(addr_ptr, 1, __ATOMIC_RELAXED) : *addr_ptr;
}
