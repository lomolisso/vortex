#include <mem_alloc.h>
#include <map>
#include <random>
#include <stdio.h>
#include <vector>

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     return -1;                                                 \
   } while (false)

static uint64_t minAddress = 0;
static uint64_t maxAddress = 0xffffffff;
static uint32_t pageAlign  = 4096;
static uint32_t blockAlign = 64;

static const uint64_t BASE = 0x10000;     // the runtime's: the I/O region lies below
static const uint64_t CAPACITY = 0x40000;

// An allocator with a list of what is in use. Every address it returns must be
// aligned, inside [BASE, BASE + CAPACITY) and clear of all ranges in use.
class Checked {
public:
    Checked(const char* name) : name_(name), alloc_(BASE, CAPACITY, pageAlign, blockAlign) {}

    ~Checked() {
        for (auto& u : used_)
            alloc_.release(u.first);
    }

    void reserve(uint64_t addr, uint64_t size) {
        if (alloc_.reserve(addr, size) != 0)
            fail("reservation refused", addr);
        used_[addr] = (size + pageAlign - 1) & ~uint64_t(pageAlign - 1);
    }

    bool allocate(uint64_t size) {
        uint64_t addr = 0;
        if (alloc_.allocate(size, &addr) != 0)
            return false;
        size = (size + blockAlign - 1) & ~uint64_t(blockAlign - 1);
        if (addr < BASE) fail("address below the base", addr);
        if (addr + size > BASE + CAPACITY) fail("address beyond the capacity", addr);
        if (addr % blockAlign) fail("address not aligned", addr);
        for (auto& u : used_) {
            if (addr < u.first + u.second && u.first < addr + size) fail("address in use", addr);
        }
        used_[addr] = size;
        order_.push_back(addr);
        return true;
    }

    void release(uint64_t addr) {
        if (alloc_.release(addr) != 0)
            fail("release refused", addr);
        used_.erase(addr);
        for (size_t i = 0; i < order_.size(); ++i) {
            if (order_[i] == addr) { order_.erase(order_.begin() + i); break; }
        }
    }

    // Whole pages until none is left: the free ones above the base, no more and no fewer.
    void fill(uint64_t pages) {
        uint64_t n = 0;
        while (n <= pages && allocate(pageAlign)) ++n;
        if (n != pages) fail("wrong number of pages", n);
    }

    const std::vector<uint64_t>& order() const { return order_; }
    int errors() const { return errors_; }

private:
    void fail(const char* what, uint64_t value) {
        printf("Error: %s: %s: 0x%lx\n", name_, what, value);
        ++errors_;
    }

    const char* name_;
    vortex::MemoryAllocator alloc_;
    std::map<uint64_t, uint64_t> used_;
    std::vector<uint64_t> order_;
    int errors_ = 0;
};

static int test_reservations() {
    const uint64_t pages = CAPACITY / pageAlign;
    struct Case { const char* name; std::vector<std::pair<uint64_t, uint64_t>> ranges; uint64_t left; };
    const std::vector<Case> cases = {
        {"none",                   {}, pages},
        {"below",                  {{0x40, 64}}, pages},
        {"below, large",           {{0x1000, 0x8000}}, pages},
        {"below, up to the base",  {{BASE - 0x1000, 0x1000}}, pages},
        {"across the base",        {{BASE - 0x1000, 0x2000}}, pages - 1},
        {"at the base",            {{BASE, 64}}, pages - 1},
        {"above, with a gap",      {{BASE + 0x3000, 0x2000}}, pages - 2},
        {"at the end",             {{BASE + CAPACITY - 0x1000, 0x1000}}, pages - 1},
        {"two below",              {{0x40, 64}, {0x8000, 0x1000}}, pages},
        {"below, at and above",    {{0x40, 64}, {BASE, 0x1000}, {BASE + 0x5000, 0x1000}}, pages - 2},
    };
    int errors = 0;
    for (auto& c : cases) {
        // Reserved first, then everything that is free.
        {
            Checked m(c.name);
            for (auto& r : c.ranges) m.reserve(r.first, r.second);
            m.fill(c.left);
            errors += m.errors();
        }
        // The reservation goes in the middle of the run: what it frees is given out only above the base.
        {
            Checked m(c.name);
            for (auto& r : c.ranges) m.reserve(r.first, r.second);
            for (uint64_t size : {1, 100, 4096, 5000}) m.allocate(size);
            for (auto& r : c.ranges) m.release(r.first);
            for (uint64_t size : {64, 4097, 1}) m.allocate(size);
            errors += m.errors();
        }
    }
    // A buffer at the base before the reservation below it, as a program does.
    {
        Checked m("below, after a buffer");
        m.allocate(64);
        m.reserve(0x40, 64);
        m.fill(pages - 1);
        errors += m.errors();
    }
    // Any mix of sizes and releases beside two reservations.
    {
        Checked m("random");
        std::mt19937 rnd(1);
        m.reserve(0x40, 0x2000);
        m.reserve(BASE + 0x9000, 0x3000);
        for (int i = 0; i < 20000 && m.errors() == 0; ++i) {
            if (m.order().empty() || rnd() % 5 < 3) {
                if (!m.allocate(1 + rnd() % ((rnd() % 4) ? 500 : 12000)))
                    while (m.order().size() > 4) m.release(m.order()[rnd() % m.order().size()]);
            } else {
                m.release(m.order()[rnd() % m.order().size()]);
            }
        }
        errors += m.errors();
    }
    return errors;
}

int main() {

    auto allocator = new vortex::MemoryAllocator(
        minAddress, maxAddress, pageAlign, blockAlign
    );

    uint64_t a0, a1, a2, a3;

    RT_CHECK(allocator->allocate(128, &a0));
    RT_CHECK(allocator->release(a0));

    RT_CHECK(allocator->allocate(1, &a0));
    RT_CHECK(allocator->allocate(1, &a1));
    RT_CHECK(allocator->allocate(1, &a2));
    RT_CHECK(allocator->release(a1));
    RT_CHECK(allocator->allocate(1, &a3));
    RT_CHECK(allocator->release(a0));
    RT_CHECK(allocator->release(a2));
    RT_CHECK(allocator->release(a3));

    RT_CHECK(allocator->allocate(5878, &a0));
    RT_CHECK(allocator->allocate(4095, &a1));
    RT_CHECK(allocator->allocate(1, &a2));
    RT_CHECK(allocator->allocate(1, &a3));
    RT_CHECK(allocator->release(a0));
    RT_CHECK(allocator->release(a1));
    RT_CHECK(allocator->release(a2));
    RT_CHECK(allocator->release(a3));

    delete allocator;

    if (int errors = test_reservations()) {
        printf("FAILED: %d errors\n", errors);
        return 1;
    }

    printf("PASSED!\n");

    return 0;
}
