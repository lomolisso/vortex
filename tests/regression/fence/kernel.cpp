#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

static void vecadd(kernel_arg_t* arg) {
	uint32_t count    = arg->task_size;
	int32_t* src0_ptr = (int32_t*)arg->src0_addr;
	int32_t* src1_ptr = (int32_t*)arg->src1_addr;
	int32_t* dst_ptr  = (int32_t*)arg->dst_addr;

	uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	uint32_t offset = gid * count;
	for (uint32_t i = 0; i < count; ++i) {
		dst_ptr[offset+i] = src0_ptr[offset+i] + src1_ptr[offset+i];
	}

	vx_fence();
}

static inline uint32_t cycles() {
	return (uint32_t)csr_read(VX_CSR_MCYCLE);
}

// The add consumes both values, so in-order issue holds the cycle read until
// they have returned.
static inline uint32_t cycles_after(uint32_t a, uint32_t b) {
	uint32_t t;
	asm volatile ("add %0, %1, %2\n\tcsrr %0, %3"
	              : "=&r"(t) : "r"(a), "r"(b), "i"(VX_CSR_MCYCLE));
	return t;
}

static inline uint32_t amo_add(volatile uint32_t* addr, uint32_t value) {
	uint32_t old;
	asm volatile ("amoadd.w %0, %2, (%1)" : "=r"(old) : "r"(addr), "r"(value) : "memory");
	return old;
}

static inline uint32_t amo_read(volatile uint32_t* addr) {
	uint32_t old;
	asm volatile ("amoor.w %0, zero, (%1)" : "=r"(old) : "r"(addr) : "memory");
	return old;
}

static void storm_timer(kernel_arg_t* arg, uint32_t lane, volatile uint32_t* rec) {
	auto ctrl = (volatile uint32_t*)arg->ctrl_addr;
	auto data = (volatile uint32_t*)arg->src0_addr;
	const uint32_t budget  = arg->storm_budget;
	const uint32_t iters   = arg->storm_iters;
	const uint32_t fencers = arg->storm_fencers * vx_num_threads();

	// Time while the storm runs. Greedy warp issue can hold a fencer back until
	// its sibling warps stop fencing, so a start window bounds the wait for all.
	const uint32_t w0 = cycles();
	uint32_t started = amo_read(ctrl + STORM_STARTED);
	while (started < fencers && cycles() - w0 < budget / 8) {
		started = amo_read(ctrl + STORM_STARTED);
	}
	const uint32_t t0 = cycles_after(started, started);

	uint32_t errors = 0, max_lat = 0, last = t0;
	for (uint32_t i = 0; i < iters; ++i) {
		const uint32_t v   = data[i * STORM_ITER_WORDS + lane];
		const uint32_t old = amo_add(ctrl + STORM_COUNTER, 1);
		const uint32_t now = cycles_after(v, old);
		errors += (v != storm_value(i, lane));
		if (now - last > max_lat)
			max_lat = now - last;
		last = now;
	}

	ctrl[STORM_DONE] = 1;

	rec[STORM_REC_COUNT]  = iters;
	rec[STORM_REC_FLAG]   = started;
	rec[STORM_REC_CYCLES] = last - t0;
	rec[STORM_REC_MAXLAT] = max_lat;
	rec[STORM_REC_ERRORS] = errors;
	rec[STORM_REC_WAIT]   = t0 - w0;
	rec[STORM_REC_SEEN]   = 0;
	rec[STORM_REC_LAST]   = 0;
	rec[STORM_REC_KIND]   = STORM_KIND_TIMER;
}

static void storm_fencer(kernel_arg_t* arg, volatile uint32_t* rec) {
	auto ctrl = (volatile uint32_t*)arg->ctrl_addr;
	const uint32_t budget = arg->storm_budget;

	const uint32_t t0 = cycles();
	amo_add(ctrl + STORM_STARTED, 1);

	// Each pass caches the counter's line, so only a fence that invalidates it
	// lets the final read below see the timer's last AMO. The budget bounds the
	// storm when the done flag never arrives.
	uint32_t fences = 0, last, done, elapsed;
	do {
		rec[STORM_REC_COUNT] = fences;
		vx_fence();
		++fences;
		last = ctrl[STORM_COUNTER];
		done = ctrl[STORM_DONE];
		elapsed = cycles() - t0;
	} while (done == 0 && elapsed < budget);

	uint32_t seen = 0;
	if (done != 0) {
		vx_fence();
		seen = ctrl[STORM_COUNTER];
	}

	rec[STORM_REC_COUNT]  = fences;
	rec[STORM_REC_FLAG]   = (done != 0);
	rec[STORM_REC_CYCLES] = elapsed;
	rec[STORM_REC_MAXLAT] = 0;
	rec[STORM_REC_ERRORS] = 0;
	rec[STORM_REC_WAIT]   = 0;
	rec[STORM_REC_SEEN]   = seen;
	rec[STORM_REC_LAST]   = last;
	rec[STORM_REC_KIND]   = STORM_KIND_FENCER;
}

// The first warp of block 0 times its own loads and AMOs while the other
// cores' warps fence in a loop until they see the timer finish. On a device
// with several cores the timer's siblings idle: a fence locks its core's LSU,
// and greedy warp issue can hold the timer back for as long as a sibling keeps
// fencing, which measures the core's issue policy instead of the caches.
static void storm(kernel_arg_t* arg) {
	const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
	auto rec = (volatile uint32_t*)arg->rec_addr + gtid * STORM_REC_WORDS;
	if (gtid < (uint32_t)vx_num_threads()) {
		storm_timer(arg, gtid, rec);
	} else if (blockIdx.x == 0 && gridDim.x > 1) {
		rec[STORM_REC_KIND] = STORM_KIND_IDLE;
	} else {
		storm_fencer(arg, rec);
	}
}

// Stores to lines homed in the messages' slice until the last message is read,
// from the cores that send and read none.
static void order_flood(kernel_arg_t* arg, uint32_t lane) {
	auto lines = (volatile uint8_t*)arg->flood_addr;
	auto ack   = (volatile uint32_t*)arg->ctrl_addr + STORM_LINE_WORDS;
	auto cores = ack + STORM_LINE_WORDS;
	for (uint32_t b = 0; b < 2; ++b) {
		uint32_t core;
		while ((core = amo_read(&cores[b])) == 0);
		if (core == 1 + (uint32_t)vx_core_id())
			return;
	}
	uint32_t n = blockIdx.x * 61;
	for (uint32_t t = 0; t < arg->storm_budget && amo_read(ack) != arg->storm_iters; ++t) {
		for (uint32_t i = 0; i < ORDER_LINES; ++i, ++n)
			*(volatile uint32_t*)&lines[order_line(n % ORDER_FLOOD_LINES, arg->order_slices) + 4 * (lane % 16)] = n;
	}
}

// The first warp of core 0 sends messages to the first warp of core 1: stores,
// a fence, then the flag, written by a store or by an atomic in turns. The
// reader polls with an atomic, and has never touched the lines it then loads:
// they miss its L1, so a store that the fence overtook on its way to the
// shared level reads as old.
static void order(kernel_arg_t* arg) {
	const uint32_t lane = threadIdx.x;
	const uint32_t slices = arg->order_slices;
	if (lane >= (uint32_t)vx_num_threads())
		return;
	if (blockIdx.x > 1) {
		if (slices > 1)
			order_flood(arg, lane);
		return;
	}
	auto rec  = (volatile uint32_t*)arg->rec_addr + (blockIdx.x * blockDim.x + lane) * ORDER_REC_WORDS;
	auto data = (volatile uint8_t*)arg->src0_addr;
	auto flag = (volatile uint32_t*)arg->ctrl_addr;
	const uint32_t rounds = arg->storm_iters;
	const uint32_t lines = order_lines(slices);
	// Few live values: a reload from the stack between the fence and the flag
	// could wait behind the stores and hide that the fence did not.
	const intptr_t step = order_line(1, slices) - order_line(0, slices);
	uint32_t stale = 0, timeouts = 0;
	if (lane == 0)
		amo_add(&flag[2 * STORM_LINE_WORDS + blockIdx.x], 1 + vx_core_id());
	for (uint32_t r = 0; r < rounds; ++r) {
		if (blockIdx.x == 0) {
			// Unrolled, so that the stores follow each other and queue up on their way.
			volatile uint8_t* line = &data[order_offset(r, 0, lane, slices)];
			uint32_t value = order_value(r, 0, lane);
			#pragma GCC unroll 16
			for (uint32_t i = 0; i < lines; ++i, line += step)
				*line = (uint8_t)value++;
			vx_fence();
			if (r & 1)
				amo_add(&flag[lane], 1);
			else
				flag[lane] = r + 1;
			// The next message waits for the reader, so nothing hides a late store.
			while (amo_read(&flag[STORM_LINE_WORDS + lane]) != r + 1);
		} else {
			uint32_t polls = 0;
			while (amo_read(&flag[lane]) != r + 1 && polls < arg->storm_budget)
				++polls;
			timeouts += (polls == arg->storm_budget);
			volatile uint8_t* line = &data[order_offset(r, lines - 1, lane, slices)];
			uint32_t value = order_value(r, lines - 1, lane);
			for (uint32_t i = 0; i < lines; ++i, line -= step)
				stale += (*line != (uint8_t)value--);
			vx_fence();
			amo_add(&flag[STORM_LINE_WORDS + lane], 1);
		}
	}
	rec[ORDER_REC_STALE]   = stale;
	rec[ORDER_REC_TIMEOUT] = timeouts;
	rec[ORDER_REC_DONE]    = 1 + blockIdx.x;
}

#include <vx_dlmem.h>

// The blocks of a cluster pair up (rank r with r ^ 1) and pass messages
// through global memory in turns: the writer stores a line, fences and raises
// its flag; the reader polls the flag with an atomic, fences and reads the
// line. The reader's L1 holds the line from the round before (and from a
// first read), so only a fence that drops it returns the new words.
static void cluster_mp(cluster_arg_t* arg) {
	const uint32_t lane  = threadIdx.x % arg->num_threads;
	const uint32_t b     = blockIdx.x;
	const uint32_t rank  = vx_cluster_block_rank();
	const uint32_t peer  = b - rank + (rank ^ 1);
	auto data    = (volatile uint32_t*)arg->data_addr;
	auto flags   = (volatile uint32_t*)arg->flag_addr;
	auto scratch = (volatile uint32_t*)arg->scratch_addr;
	auto rec     = (volatile uint32_t*)arg->rec_addr + b * CLUSTER_REC_WORDS;
	volatile uint32_t* mine  = data + b * CLUSTER_LINE_WORDS;
	volatile uint32_t* yours = data + peer * CLUSTER_LINE_WORDS;

	(void)yours[lane];
	uint32_t stale = 0, timeouts = 0;
	for (uint32_t i = 0; i < arg->rounds; ++i) {
		if ((i & 1) == (rank & 1)) {
			mine[lane] = cluster_tag(i, b, lane);
			vx_fence_cluster();
			if (lane == 0)
				flags[b * CLUSTER_LINE_WORDS] = i + 1;
		} else {
			uint32_t polls = 0;
			while (amo_read(&flags[peer * CLUSTER_LINE_WORDS]) < i + 1 && polls < arg->bound)
				++polls;
			timeouts += (polls == arg->bound);
			vx_fence_cluster();
			stale += (yours[lane] != cluster_tag(i, peer, lane));
		}
	}

	volatile uint32_t* line = scratch + b * CLUSTER_LINE_WORDS;
	const uint32_t t0 = cycles();
	for (uint32_t n = 0; n < arg->fences; ++n) {
		line[lane] = n;
		vx_fence_cluster();
	}
	const uint32_t t1 = cycles();
	for (uint32_t n = 0; n < arg->fences; ++n) {
		line[lane] = n;
		vx_fence();
	}
	const uint32_t t2 = cycles();

	if (stale != 0)
		amo_add(&rec[CLUSTER_REC_STALE], stale);
	if (lane == 0) {
		rec[CLUSTER_REC_CORE]    = vx_core_id();
		rec[CLUSTER_REC_RANK]    = rank;
		rec[CLUSTER_REC_TIMEOUT] = timeouts;
		rec[CLUSTER_REC_CFENCE]  = t1 - t0;
		rec[CLUSTER_REC_GFENCE]  = t2 - t1;
		rec[CLUSTER_REC_DONE]    = 1;
	}
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
	if (arg->mode == FENCE_MODE_STORM) {
		storm(arg);
	} else if (arg->mode == FENCE_MODE_ORDER) {
		order(arg);
	} else if (arg->mode == FENCE_MODE_CLUSTER) {
		cluster_mp((cluster_arg_t*)arg);
	} else {
		vecadd(arg);
	}
}
