#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

static inline uint32_t amo_add(volatile uint32_t* addr, uint32_t value) {
	uint32_t old;
	asm volatile ("amoadd.w %0, %2, (%1)" : "=r"(old) : "r"(addr), "r"(value) : "memory");
	return old;
}

// Reads at the L2, past the L1.
static inline uint32_t amo_read(volatile uint32_t* addr) {
	uint32_t old;
	asm volatile ("amoor.w %0, zero, (%1)" : "=r"(old) : "r"(addr) : "memory");
	return old;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	const uint32_t g    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t T    = arg->threads;
	const uint32_t seed = arg->seed;
	const uint32_t warp = g / arg->lanes;
	const uint32_t at   = apart(g, T);
	const uint32_t peer = g ^ (T / 2);
	auto full  = (volatile uint32_t*)arg->full_addr;
	auto word  = (volatile uint32_t*)arg->word_addr;
	auto bytes = (volatile uint8_t*)arg->byte_addr;
	auto count = (volatile uint32_t*)arg->count_addr;
	auto head  = (volatile uint32_t*)arg->head_addr;
	auto slot  = (volatile uint32_t*)arg->slot_addr;
	auto msg   = (volatile uint32_t*)arg->msg_addr;
	auto flag  = (volatile uint32_t*)arg->flag_addr;
	uint32_t own_amo = 0, own_load = 0, byte = 0, back = 0, atomic = 0, stale = 0, limit = 0;

	for (uint32_t i = 0; i < arg->rounds; ++i) {
		const uint32_t p = plan(seed, warp, i);

		// Stores to one word of its own, one behind the other, then what the
		// slice and the L1 have: the last one.
		volatile uint32_t* mine = plan_full(p) ? &full[(p >> 16) % OWN_WORDS * T + g]
		                                       : &word[draw(seed, g, i, 1) % OWN_WORDS * T + at];
		const uint32_t n = plan_stores(p);
		for (uint32_t j = 0; j < n; ++j)
			*mine = value(i, j);
		if (p & 0x10)
			own_amo += (amo_read(mine) != value(i, n - 1));
		if (p & 0x20)
			own_load += (*mine != value(i, n - 1));

		// A byte of its own among bytes of other SMs.
		volatile uint8_t* b = &bytes[draw(seed, g, i, 2) % OWN_BYTES * T + at];
		*b = byte_value(g, i);
		if (p & 0x40)
			byte += (*b != byte_value(g, i));

		// Two atomics on one of the counters all SMs share.
		volatile uint32_t* c = &count[draw(seed, g, i, 3) % COUNTERS];
		const uint32_t add = 1 + (g & 3);
		const uint32_t old = amo_add(c, add);
		atomic += (amo_add(c, add) < old + add);

		// Somebody else's word never goes back.
		volatile uint32_t* theirs = &word[draw(seed, g, i, 4) % (OWN_WORDS * T)];
		const uint32_t r0 = *theirs;
		const uint32_t r1 = amo_read(theirs);
		const uint32_t r2 = amo_read(theirs);
		back += (r1 < r0) + (r2 < r1);

		if (i % MSG_EVERY == MSG_EVERY - 1) {
			const uint32_t h = draw(seed, g, i, 5) % HEADS;
			const uint32_t t = amo_add(&head[h * HEAD_WORDS], 1);
			slot[h * (T * (arg->rounds / MSG_EVERY)) + t] = g + 1;

			// Words in lines of several slices, a fence, a flag in another; the
			// partner is in the other half of the GPU.
			const uint32_t m = i / MSG_EVERY;
			for (uint32_t j = 0; j < MSG_WORDS; ++j)
				msg[(m * MSG_WORDS + j) * T + at] = msg_value(g, m, j);
			vx_fence();
			if (p & 0x80)
				amo_add(&flag[g], 1);
			else
				flag[g] = m + 1;
			uint32_t polls = 0;
			while (amo_read(&flag[peer]) < m + 1 && polls < POLL_LIMIT)
				++polls;
			limit += (polls == POLL_LIMIT);
			vx_fence();
			for (uint32_t j = 0; j < MSG_WORDS; ++j)
				stale += (msg[(m * MSG_WORDS + j) * T + apart(peer, T)] != msg_value(peer, m, j));
		}
	}

	auto rec = (volatile uint32_t*)arg->rec_addr + g * REC_WORDS;
	rec[ERR_OWN_AMO]  = own_amo;
	rec[ERR_OWN_LOAD] = own_load;
	rec[ERR_BYTE]     = byte;
	rec[ERR_BACK]     = back;
	rec[ERR_ATOMIC]   = atomic;
	rec[ERR_STALE]    = stale;
	rec[ERR_LIMIT]    = limit;
	rec[REC_DONE]     = g + 1;
}
