#include "fn/model/kv_pool.h"

#ifndef FNFL_KV_POOL_STANDALONE
#include "fn/model/model.h"
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace fn::model {

namespace {

bool fail(std::string & err, const std::string & what) {
    err = what;
    return false;
}

// the driver's VMM calls through the runtime's entry points (no driver link, as target.cpp's node query)
struct vmm_api {
    CUresult (*granularity)(size_t *, const CUmemAllocationProp *, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*create)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *,
                       unsigned long long) = nullptr;
    CUresult (*release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*reserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*set_access)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t) = nullptr;
    bool ok = false;
};

template <typename F> bool entry(const char * name, F & out) {
    void * fn = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || fn == nullptr) {
        cudaGetLastError();
        return false;
    }
    // reason: the entry point is returned untyped; its type is the driver's declaration
    out = reinterpret_cast<F>(fn);
    return true;
}

#ifdef FNFL_HIP
namespace {
CUresult hip_vmm_reserve(CUdeviceptr * p, size_t sz, size_t al, CUdeviceptr addr, unsigned long long fl) {
    void * vp = nullptr;
    CUresult r = hipMemAddressReserve(&vp, sz, al, reinterpret_cast<void *>(addr), fl);
    if (r == hipSuccess && p) *p = reinterpret_cast<CUdeviceptr>(vp);
    return r;
}
CUresult hip_vmm_free(CUdeviceptr p, size_t sz) { return hipMemAddressFree(reinterpret_cast<void *>(p), sz); }
CUresult hip_vmm_map(CUdeviceptr p, size_t sz, size_t off, CUmemGenericAllocationHandle h, unsigned long long fl) {
    return hipMemMap(reinterpret_cast<void *>(p), sz, off, h, fl);
}
CUresult hip_vmm_unmap(CUdeviceptr p, size_t sz) { return hipMemUnmap(reinterpret_cast<void *>(p), sz); }
CUresult hip_vmm_access(CUdeviceptr p, size_t sz, const CUmemAccessDesc * d, size_t n) {
    return hipMemSetAccess(reinterpret_cast<void *>(p), sz, d, n);
}
} // namespace
#endif

const vmm_api & vmm() {
    static const vmm_api api = [] {
        vmm_api a;
#ifdef FNFL_HIP
        a.granularity  = &hipMemGetAllocationGranularity;
        a.create       = &hipMemCreate;
        a.release      = &hipMemRelease;
        a.reserve      = &hip_vmm_reserve;
        a.address_free = &hip_vmm_free;
        a.map          = &hip_vmm_map;
        a.unmap        = &hip_vmm_unmap;
        a.set_access   = &hip_vmm_access;
        a.ok           = true;
#else
        a.ok = entry("cuMemGetAllocationGranularity", a.granularity) && entry("cuMemCreate", a.create) &&
               entry("cuMemRelease", a.release) && entry("cuMemAddressReserve", a.reserve) &&
               entry("cuMemAddressFree", a.address_free) && entry("cuMemMap", a.map) && entry("cuMemUnmap", a.unmap) &&
               entry("cuMemSetAccess", a.set_access);
#endif
        return a;
    }();
    return api;
}

bool cu_ok(CUresult r, const char * what, std::string & err) {
    if (r != CUDA_SUCCESS) {
        err = std::string("KV pool: ") + what + ": CUresult " + std::to_string(static_cast<int32_t>(r)) +
              " (hint: pass -np 1 to bypass CUDA VMM)";
        return false;
    }
    return true;
}

CUmemAllocationProp prop_of(int32_t device) {
    CUmemAllocationProp p = {};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = device;
    return p;
}

int64_t round_up(int64_t n, int64_t g) {
    return (n + g - 1) / g * g;
}

} // namespace

// ---- kv_pages ----

void kv_pages::init(int32_t n_slots, int32_t n_pages) {
    n_pages_ = std::max(0, n_pages);
    map_.assign(size_t(std::max(0, n_slots)), {});
    free_.clear();
    for (int32_t p = 0; p < n_pages_; ++p) {
        free_.push_back(p);
    }
    refcount_.assign(size_t(n_pages_), 0);
}

int32_t kv_pages::mapped(int32_t slot) const {
    return slot < 0 || slot >= n_slots() ? 0 : static_cast<int32_t>(map_[size_t(slot)].size());
}

int32_t kv_pages::physical(int32_t slot, int32_t logical) const {
    if (slot < 0 || slot >= n_slots() || logical < 0 || logical >= mapped(slot)) {
        return -1;
    }
    return map_[size_t(slot)][size_t(logical)];
}

int32_t kv_pages::pages_for(int64_t cells, int32_t page_cells, int32_t n_pages) {
    if (cells <= 0 || page_cells <= 0) {
        return 0;
    }
    return static_cast<int32_t>(std::min<int64_t>(n_pages, (cells + page_cells - 1) / page_cells));
}

bool kv_pages::take(int32_t slot, int32_t want, std::vector<int32_t> & taken) {
    taken.clear();
    if (slot < 0 || slot >= n_slots() || want > n_pages_) {
        return false;
    }
    const int32_t need = want - mapped(slot);
    if (need <= 0) {
        return true;
    }
    if (need > free_pages()) {
        return false;
    }
    taken.assign(free_.begin(), free_.begin() + need);
    free_.erase(free_.begin(), free_.begin() + need);
    for (const int32_t p : taken) {
        refcount_[size_t(p)] = 1;
    }
    std::vector<int32_t> & m = map_[size_t(slot)];
    m.insert(m.end(), taken.begin(), taken.end());
    return true;
}

void kv_pages::release_page(int32_t phys, std::vector<int32_t> * freed) {
    int32_t & r = refcount_[size_t(phys)];
    if (r > 0 && --r == 0) {
        free_.insert(std::lower_bound(free_.begin(), free_.end(), phys), phys);
        if (freed != nullptr) {
            freed->push_back(phys);
        }
    }
}

void kv_pages::give(int32_t slot, int32_t keep, std::vector<int32_t> & out, std::vector<int32_t> * freed) {
    out.clear();
    if (freed != nullptr) {
        freed->clear();
    }
    if (slot < 0 || slot >= n_slots()) {
        return;
    }
    std::vector<int32_t> & m = map_[size_t(slot)];
    keep = std::max(0, keep);
    while (static_cast<int32_t>(m.size()) > keep) {
        out.push_back(m.back());
        m.pop_back();
        release_page(out.back(), freed);
    }
}

int32_t kv_pages::refcount(int32_t phys) const {
    return phys < 0 || phys >= n_pages_ ? -1 : refcount_[size_t(phys)];
}

bool kv_pages::is_shared(int32_t slot, int32_t logical) const {
    const int32_t p = physical(slot, logical);
    return p >= 0 && refcount_[size_t(p)] > 1;
}

bool kv_pages::fork(int32_t src_slot, int32_t dst_slot, int32_t n_shared_pages, std::vector<int32_t> & aliased) {
    aliased.clear();
    if (src_slot < 0 || src_slot >= n_slots() || dst_slot < 0 || dst_slot >= n_slots() || src_slot == dst_slot ||
        mapped(dst_slot) != 0 || n_shared_pages < 0 || n_shared_pages > mapped(src_slot)) {
        return false;
    }
    const std::vector<int32_t> & src = map_[size_t(src_slot)];
    aliased.assign(src.begin(), src.begin() + n_shared_pages);
    for (const int32_t p : aliased) {
        ++refcount_[size_t(p)];
    }
    map_[size_t(dst_slot)] = aliased;
    return true;
}

bool kv_pages::cow_replace(int32_t slot, int32_t logical, int32_t & old_phys, int32_t & new_phys) {
    old_phys = physical(slot, logical);
    new_phys = -1;
    if (old_phys < 0 || free_.empty()) {
        return false;
    }
    new_phys = free_.front();
    free_.erase(free_.begin());
    refcount_[size_t(new_phys)] = 1;
    map_[size_t(slot)][size_t(logical)] = new_phys;
    release_page(old_phys, nullptr);
    return true;
}

void kv_pages::cow_revert(int32_t slot, int32_t logical, int32_t old_phys, int32_t new_phys) {
    if (physical(slot, logical) != new_phys || old_phys < 0 || old_phys >= n_pages_) {
        return;
    }
    if (refcount_[size_t(old_phys)] == 0) {
        free_.erase(std::lower_bound(free_.begin(), free_.end(), old_phys)); // freed by the replace: held again
    }
    ++refcount_[size_t(old_phys)];
    map_[size_t(slot)][size_t(logical)] = old_phys;
    release_page(new_phys, nullptr);
}

bool kv_pages::other_holder(int32_t phys, int32_t slot, int32_t & holder, int32_t & logical) const {
    for (int32_t s = 0; s < n_slots(); ++s) {
        if (s == slot) {
            continue;
        }
        const std::vector<int32_t> & m = map_[size_t(s)];
        for (int32_t l = 0; l < static_cast<int32_t>(m.size()); ++l) {
            if (m[size_t(l)] == phys) {
                holder = s;
                logical = l;
                return true;
            }
        }
    }
    return false;
}

int32_t kv_pages::private_pages(int32_t slot) const {
    int32_t n = 0;
    for (int32_t l = 0; l < mapped(slot); ++l) {
        n += refcount_[size_t(map_[size_t(slot)][size_t(l)])] == 1 ? 1 : 0;
    }
    return n;
}

int32_t kv_pages::shared_pages(int32_t slot) const {
    return mapped(slot) - private_pages(slot);
}

int32_t kv_pages::logical_pages() const {
    int32_t n = 0;
    for (const std::vector<int32_t> & m : map_) {
        n += static_cast<int32_t>(m.size());
    }
    return n;
}

int32_t kv_reclaim_victim(const std::vector<kv_slot_view> & s, int32_t for_slot) {
    int32_t victim = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(s.size()); ++i) {
        const kv_slot_view & y = s[size_t(i)];
        if (i == for_slot || y.active || y.pages == 0) {
            continue;
        }
        if (victim < 0 || y.released < s[size_t(victim)].released) {
            victim = i;
        }
    }
    return victim;
}

int32_t kv_reclaim_victim_private(const std::vector<kv_slot_view> & s, int32_t for_slot) {
    int32_t victim = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(s.size()); ++i) {
        const kv_slot_view & y = s[size_t(i)];
        const int32_t gain = y.private_pages < 0 ? y.pages : y.private_pages;
        if (i == for_slot || y.active || y.pages == 0 || gain == 0) {
            continue;
        }
        if (victim < 0 || y.released < s[size_t(victim)].released) {
            victim = i;
        }
    }
    return victim;
}

void kv_fill_views(const kv_pages & p, std::vector<kv_slot_view> & s) {
    s.resize(size_t(p.n_slots()));
    for (int32_t i = 0; i < p.n_slots(); ++i) {
        s[size_t(i)].pages = p.mapped(i);
        s[size_t(i)].private_pages = p.private_pages(i);
    }
}

// ---- kv_pool ----

kv_pool::~kv_pool() {
    release_all();
}

void kv_pool::release_all() {
    const vmm_api & a = vmm();
    if (!live_ || !a.ok) {
        return;
    }
    std::string e;
    for (int32_t s = 0; s < n_slots_; ++s) {
        for (int32_t l = pages_.mapped(s) - 1; l >= 0; --l) {
            unmap_page(s, l, e);
        }
        std::vector<int32_t> out;
        pages_.give(s, 0, out);
    }
    const size_t nc = cls_.size();
    for (int32_t c = 0; c < 2; ++c) {
        cudaSetDevice(dev_[c]);
        for (int32_t s = 0; s < n_slots_; ++s) {
            for (size_t k = 0; k < nc; ++k) {
                const size_t i = size_t(s) * nc + k;
                const pclass & pc = cls_[k];
#ifdef FNFL_HIP
                if (i < tail_chunks_[c].size() && !tail_chunks_[c][i].empty()) {
                    const int64_t g = gran_[c];
                    for (size_t j = 0; j < tail_chunks_[c][i].size(); ++j) {
                        const CUdeviceptr at =
                            CUdeviceptr(va_[c][i]) + CUdeviceptr(pc.tail_off[c] + int64_t(j) * g);
                        (void)a.unmap(at, size_t(g));
                        (void)a.release(CUmemGenericAllocationHandle(tail_chunks_[c][i][j]));
                        (void)hipGetLastError();
                    }
                    tail_chunks_[c][i].clear();
                }
#else
                if (i < tail_handle_[c].size() && tail_handle_[c][i] != 0) {
                    a.unmap(CUdeviceptr(va_[c][i]) + CUdeviceptr(pc.tail_off[c]), size_t(pc.tail[c]));
                    a.release(CUmemGenericAllocationHandle(tail_handle_[c][i]));
                    tail_handle_[c][i] = 0;
                }
#endif
                if (i < va_[c].size() && va_[c][i] != 0) {
                    a.address_free(CUdeviceptr(va_[c][i]), size_t(pc.range[c]));
                    va_[c][i] = 0;
                }
            }
        }
        for (uint64_t & h : page_handle_[c]) {
            if (h != 0) {
                a.release(CUmemGenericAllocationHandle(h));
                h = 0;
            }
        }
    }
    live_ = false;
}

#ifndef FNFL_KV_POOL_STANDALONE
bool kv_pool::init(const model & m, const std::vector<buffer_class> & full, const std::vector<buffer_class> & half,
                   int32_t n_slots, int32_t n_cells, int32_t page_cells, std::string & err, int32_t pool_cells) {
    if (full.size() != half.size()) {
        return fail(err, "KV pool: 2 .. 4 slots and a capacity that is a multiple of " + std::to_string(page_cells) +
                             " cells (" + std::to_string(n_cells) + " a slot, " + std::to_string(pool_cells) +
                             " in the pool, at least a slot's)");
    }
    std::vector<kv_pool_class> classes;
    for (size_t k = 0; k < full.size(); ++k) {
        const buffer_class & f = full[k];
        const buffer_class & h = half[k];
        if (f.name != h.name || f.parts.size() != h.parts.size()) {
            return fail(err, "KV pool: the half-capacity plan of " + f.name + " differs in its parts");
        }
        kv_pool_class pc;
        pc.name = f.name;
        for (int32_t p = 0; p < static_cast<int32_t>(f.parts.size()); ++p) {
            pc.part.push_back(f.parts[size_t(p)].name);
            for (int32_t c = 0; c < 2; ++c) {
                pc.off[c].push_back(f.offset(p, c));
                pc.full[c].push_back(f.parts[size_t(p)].bytes[c]);
                pc.half[c].push_back(h.parts[size_t(p)].bytes[c]);
            }
        }
        for (int32_t c = 0; c < 2; ++c) {
            pc.alloc[c] = f.allocation(c);
        }
        classes.push_back(pc);
    }
    return init_impl(m.device[0], m.device[1], m.single, classes, n_slots, n_cells, page_cells, err, pool_cells);
}
#endif

bool kv_pool::init_layout(int32_t device0, int32_t device1, const std::vector<kv_pool_class> & classes,
                          int32_t n_slots, int32_t n_cells, int32_t page_cells, std::string & err, int32_t pool_cells) {
    return init_impl(device0, device1, device0 == device1, classes, n_slots, n_cells, page_cells, err, pool_cells);
}

bool kv_pool::init_impl(int32_t device0, int32_t device1, bool single, const std::vector<kv_pool_class> & classes,
                        int32_t n_slots, int32_t n_cells, int32_t page_cells, std::string & err, int32_t pool_cells) {
    const vmm_api & a = vmm();
    if (!a.ok) {
        return fail(err, "KV pool: the driver's virtual memory calls are not available");
    }
    if (pool_cells == 0) {
        pool_cells = n_cells;
    }
    if (n_slots < 2 || page_cells < 1 || n_cells < page_cells || n_cells % page_cells != 0 || pool_cells < n_cells ||
        pool_cells % page_cells != 0) {
        return fail(err, "KV pool: 2 .. 4 slots and a capacity that is a multiple of " +
                             std::to_string(page_cells) + " cells (" + std::to_string(n_cells) + " a slot, " +
                             std::to_string(pool_cells) + " in the pool, at least a slot's)");
    }
    live_ = true;
    dev_[0] = device0;
    dev_[1] = device1;
    single_ = single;
    n_slots_ = n_slots;
    page_cells_ = page_cells;
    n_cells_ = n_cells;
    // n_pages: a slot's logical pages, which divide each per-cell part into page slices; n_phys: the physical pages
    const int32_t n_pages = n_cells / page_cells;
    const int32_t n_phys = pool_cells / page_cells;
    for (int32_t c = 0; c < 2; ++c) {
        const CUmemAllocationProp p = prop_of(dev_[c]);
        size_t g = 0;
        if (!cu_ok(a.granularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity", err)) {
            live_ = false;
            return false;
        }
#ifdef FNFL_HIP
        // ROCm reports 4 KiB minimum granularity, but KFD VMM sub-range access checks require 2 MiB alignment (matching CUDA).
        if (g < (size_t(2) << 20)) {
            g = size_t(2) << 20;
        }
#endif
        gran_[c] = static_cast<int64_t>(g);
    }
    // the layout: per-cell parts on the granularity with page slices on it, the fixed parts after them
    cls_.clear();
    for (int32_t c = 0; c < 2; ++c) {
        slices_[c].clear();
        page_bytes_[c] = 0;
    }
    for (size_t k = 0; k < classes.size(); ++k) {
        const kv_pool_class & f = classes[k];
        const size_t n_parts = f.part.size();
        for (int32_t c = 0; c < 2; ++c) {
            if (f.off[c].size() != n_parts || f.full[c].size() != n_parts || f.half[c].size() != n_parts) {
                live_ = false;
                return fail(err, "KV pool: the half-capacity plan of " + f.name + " differs in its parts");
            }
        }
        pclass pc;
        pc.name = f.name;
        pc.per_cell.assign(n_parts, 0);
        for (int32_t c = 0; c < 2; ++c) {
            const int64_t g = gran_[c];
            pc.alloc[c] = f.alloc[c];
            pc.range[c] = round_up(pc.alloc[c], g);
            int64_t cell_end = 0, fixed_start = -1;
            for (int32_t p = 0; p < static_cast<int32_t>(n_parts); ++p) {
                const int64_t b = f.full[c][size_t(p)], bh = f.half[c][size_t(p)];
                if (b == 0) {
                    continue;
                }
                const int64_t off = f.off[c][size_t(p)];
                if (b == 2 * bh) {
                    const int64_t sl = b / n_pages;
                    if (b % n_pages != 0 || sl % g != 0 || off % g != 0 || (fixed_start >= 0 && off >= fixed_start)) {
                        live_ = false;
                        return fail(err, "KV pool: " + f.name + " / " + f.part[size_t(p)] + " on card " +
                                             std::to_string(c) + ": offset " + std::to_string(off) + ", " +
                                             std::to_string(b) + " bytes: not page slices on the " + std::to_string(g) +
                                             "-byte granularity, or after a fixed part");
                    }
                    pc.per_cell[size_t(p)] = 1;
#ifdef FNFL_HIP
                    // ROCm's hipMemSetAccess requires uniform chunk size across all mappings in a VA reservation.
                    for (int64_t sub = 0; sub < sl; sub += g) {
                        slice s;
                        s.cls = static_cast<int32_t>(k);
                        s.part = p;
                        s.off = off + sub;
                        s.bytes = g;
                        s.stride = sl;
                        s.at = page_bytes_[c];
                        page_bytes_[c] += g;
                        slices_[c].push_back(s);
                    }
#else
                    slice s;
                    s.cls = static_cast<int32_t>(k);
                    s.part = p;
                    s.off = off;
                    s.bytes = sl;
                    s.stride = sl;
                    s.at = page_bytes_[c];
                    page_bytes_[c] += sl;
                    slices_[c].push_back(s);
#endif
                    cell_end = std::max(cell_end, off + b);
                } else if (b == bh) {
                    fixed_start = fixed_start < 0 ? off : std::min(fixed_start, off);
                } else {
                    live_ = false;
                    return fail(err, "KV pool: " + f.name + " / " + f.part[size_t(p)] + " is neither per cell nor fixed");
                }
            }
            if (fixed_start >= 0 && fixed_start < cell_end) {
                live_ = false;
                return fail(err, "KV pool: " + f.name + "'s fixed parts are not after its per-cell parts");
            }
            pc.tail_off[c] = fixed_start < 0 ? pc.range[c] : round_up(cell_end, g);
            if (fixed_start >= 0 && fixed_start < pc.tail_off[c]) {
                pc.tail_off[c] = fixed_start / g * g;
                if (pc.tail_off[c] < cell_end) {
                    live_ = false;
                    return fail(err, "KV pool: " + f.name + "'s fixed tail shares a granule with a per-cell part");
                }
            }
            pc.tail[c] = fixed_start < 0 ? 0 : pc.range[c] - pc.tail_off[c];
        }
        cls_.push_back(pc);
    }
    pages_.init(n_slots, n_phys);
    const size_t nc = cls_.size();
    for (int32_t c = 0; c < 2; ++c) {
        va_[c].assign(size_t(n_slots) * nc, 0);
        tail_handle_[c].assign(size_t(n_slots) * nc, 0);
#ifdef FNFL_HIP
        tail_chunks_[c].assign(size_t(n_slots) * nc, {});
#endif
        page_handle_[c].clear();
    }
    const auto undo = [&](bool r) {
        if (!r) {
            release_all();
        }
        return r;
    };
    for (int32_t c = 0; c < 2; ++c) {
        if (cudaSetDevice(dev_[c]) != cudaSuccess) {
            return undo(fail(err, "KV pool: cudaSetDevice"));
        }
        const CUmemAllocationProp p = prop_of(dev_[c]);
        CUmemAccessDesc acc[2] = {};
        const int32_t n_acc = single_ ? 1 : 2; // MS1: one descriptor when both logical cards are one device
        for (int32_t d = 0; d < 2; ++d) {
            acc[d].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            acc[d].location.id = dev_[d];
            acc[d].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            for (size_t k = 0; k < nc; ++k) {
                const pclass & pc = cls_[k];
                const size_t i = size_t(s) * nc + k;
                if (pc.range[c] == 0) {
                    continue;
                }
                CUdeviceptr v = 0;
                if (!cu_ok(a.reserve(&v, size_t(pc.range[c]), size_t(gran_[c]), 0, 0), "address reserve", err)) {
                    return undo(false);
                }
                va_[c][i] = uint64_t(v);
                if (pc.tail[c] > 0) {
#ifdef FNFL_HIP
                    const int64_t g = gran_[c];
                    for (int64_t sub = 0; sub < pc.tail[c]; sub += g) {
                        CUmemGenericAllocationHandle th = 0;
                        if (!cu_ok(a.create(&th, size_t(g), &p, 0), "fixed tail create", err)) {
                            return undo(false);
                        }
                        tail_chunks_[c][i].push_back(uint64_t(th));
                        const CUdeviceptr at = v + CUdeviceptr(pc.tail_off[c] + sub);
                        if (!cu_ok(a.map(at, size_t(g), 0, th, 0), "fixed tail map", err) ||
                            !cu_ok(a.set_access(at, size_t(g), acc, size_t(n_acc)), "fixed tail access", err)) {
                            return undo(false);
                        }
                    }
                    const CUdeviceptr tail_at = v + CUdeviceptr(pc.tail_off[c]);
                    if (cudaMemset(reinterpret_cast<void *>(tail_at), 0, size_t(pc.tail[c])) != cudaSuccess) {
                        return undo(fail(err, "KV pool: fixed tail zero"));
                    }
#else
                    CUmemGenericAllocationHandle th = 0;
                    if (!cu_ok(a.create(&th, size_t(pc.tail[c]), &p, 0), "fixed tail create", err)) {
                        return undo(false);
                    }
                    tail_handle_[c][i] = uint64_t(th);
                    const CUdeviceptr at = v + CUdeviceptr(pc.tail_off[c]);
                    if (!cu_ok(a.map(at, size_t(pc.tail[c]), 0, th, 0), "fixed tail map", err) ||
                        !cu_ok(a.set_access(at, size_t(pc.tail[c]), acc, size_t(n_acc)), "fixed tail access", err) ||
                        cudaMemset(reinterpret_cast<void *>(at), 0, size_t(pc.tail[c])) != cudaSuccess) {
                        return undo(err.empty() ? fail(err, "KV pool: fixed tail zero") : false);
                    }
#endif
                }
            }
        }
        // a page is one allocation a slice (cuMemMap maps a whole allocation: its offset must be 0, CUDA 12.8)
        const size_t ns = slices_[c].size();
        page_handle_[c].assign(size_t(n_phys) * ns, 0);
        for (int32_t pg = 0; pg < n_phys; ++pg) {
            for (size_t k = 0; k < ns; ++k) {
                CUmemGenericAllocationHandle ph = 0;
                if (!cu_ok(a.create(&ph, size_t(slices_[c][k].bytes), &p, 0), "page create", err)) {
                    err += " (page " + std::to_string(pg) + " of " + std::to_string(n_phys) + ", slice " +
                           std::to_string(k) + " on card " + std::to_string(c) + ")";
                    return undo(false);
                }
                page_handle_[c][size_t(pg) * ns + k] = uint64_t(ph);
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return undo(fail(err, "KV pool: synchronize"));
        }
    }
    return true;
}

uint8_t * kv_pool::base(int32_t slot, const std::string & name, int32_t card) const {
    if (!live_ || slot < 0 || slot >= n_slots_ || card < 0 || card > 1) {
        return nullptr;
    }
    for (size_t k = 0; k < cls_.size(); ++k) {
        if (cls_[k].name == name) {
            // reason: a device virtual address is an integer; the class's views hold it as a byte pointer
            return reinterpret_cast<uint8_t *>(va_[card][size_t(slot) * cls_.size() + k]);
        }
    }
    return nullptr;
}

bool kv_pool::map_page(int32_t slot, int32_t logical, int32_t phys, std::string & err) {
    const vmm_api & a = vmm();
    const size_t nc = cls_.size();
    for (int32_t c = 0; c < 2; ++c) {
        if (cudaSetDevice(dev_[c]) != cudaSuccess) {
            return fail(err, "KV pool: cudaSetDevice");
        }
        CUmemAccessDesc acc[2] = {};
        const int32_t n_acc = single_ ? 1 : 2; // MS1: one descriptor when both logical cards are one device
        for (int32_t d = 0; d < 2; ++d) {
            acc[d].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            acc[d].location.id = dev_[d];
            acc[d].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        const size_t ns = slices_[c].size();
        int32_t n_mapped = 0;
        for (size_t k = 0; k < ns; ++k) {
            const slice & s = slices_[c][k];
            if (c == fail_card_ && n_mapped++ == fail_after_) {
                fail_card_ = fail_after_ = -1;
                return fail(err, "KV pool: page map (TEST: an injected failure on card " + std::to_string(c) + ")");
            }
            const CUmemGenericAllocationHandle h = CUmemGenericAllocationHandle(page_handle_[c][size_t(phys) * ns + k]);
            const CUdeviceptr at = CUdeviceptr(va_[c][size_t(slot) * nc + size_t(s.cls)]) +
                                   CUdeviceptr(s.off + int64_t(logical) * s.stride);
            if (!cu_ok(a.map(at, size_t(s.bytes), 0, h, 0), "page map", err)) {
                return false;
            }
            if (!cu_ok(a.set_access(at, size_t(s.bytes), acc, size_t(n_acc)), "page access", err)) {
                a.unmap(at, size_t(s.bytes));
                return false;
            }
        }
    }
    return true;
}

bool kv_pool::unmap_page(int32_t slot, int32_t logical, std::string & err) {
    const vmm_api & a = vmm();
    const size_t nc = cls_.size();
    bool ok = true;
    for (int32_t c = 0; c < 2; ++c) {
        cudaSetDevice(dev_[c]);
        for (const slice & s : slices_[c]) {
            const CUdeviceptr at = CUdeviceptr(va_[c][size_t(slot) * nc + size_t(s.cls)]) +
                                   CUdeviceptr(s.off + int64_t(logical) * s.stride);
            // a slice of a partly mapped page (a failed map) is not mapped: its unmap fails, harmlessly
            ok = a.unmap(at, size_t(s.bytes)) == CUDA_SUCCESS && ok;
#ifdef FNFL_HIP
            (void)hipGetLastError();
#endif
        }
    }
    if (!ok) {
        err = "KV pool: page unmap";
    }
    return ok;
}

bool kv_pool::ensure(int32_t slot, int64_t cells, std::string & err, bool * capacity) {
    if (capacity != nullptr) {
        *capacity = false;
    }
    if (!live_ || slot < 0 || slot >= n_slots_) {
        return fail(err, "KV pool: no slot " + std::to_string(slot));
    }
    const int32_t first = pages_.mapped(slot);
    const int32_t want = kv_pages::pages_for(std::min<int64_t>(cells, n_cells_), page_cells_, pages_.n_pages());
    if (want <= first) {
        return true;
    }
    std::vector<int32_t> taken;
    if (!pages_.take(slot, want, taken)) {
        if (capacity != nullptr) {
            *capacity = true;
        }
        return fail(err, "KV pool: slot " + std::to_string(slot) + " needs " + std::to_string(want - first) +
                             " more pages of " + std::to_string(page_cells_) + " cells for " + std::to_string(cells) +
                             " cells; " + std::to_string(pages_.free_pages()) + " of " +
                             std::to_string(pages_.n_pages()) + " are free");
    }
    for (int32_t j = 0; j < static_cast<int32_t>(taken.size()); ++j) {
        std::string e2;
        if (!map_page(slot, first + j, taken[size_t(j)], err)) {
            // the transaction undone: this call's pages unmapped (the failed one partly) and returned
            for (int32_t u = j; u >= 0; --u) {
                unmap_page(slot, first + u, e2);
            }
            std::vector<int32_t> back;
            pages_.give(slot, first, back);
            return false;
        }
    }
    const auto rollback_new = [&]() {
        std::string e2;
        for (int32_t j = 0; j < static_cast<int32_t>(taken.size()); ++j) {
            unmap_page(slot, first + j, e2);
        }
        std::vector<int32_t> back;
        pages_.give(slot, first, back);
    };
    const size_t nc = cls_.size();
    for (int32_t c = 0; c < 2; ++c) {
        if (cudaSetDevice(dev_[c]) != cudaSuccess) {
            rollback_new();
            return fail(err, "KV pool: cudaSetDevice");
        }
        for (int32_t j = 0; j < static_cast<int32_t>(taken.size()); ++j) {
            for (const slice & s : slices_[c]) {
                const uint64_t at =
                    va_[c][size_t(slot) * nc + size_t(s.cls)] + uint64_t(s.off + int64_t(first + j) * s.stride);
                // reason: the mapped virtual address as the runtime's pointer
                if (cudaMemset(reinterpret_cast<void *>(at), 0, size_t(s.bytes)) != cudaSuccess) {
                    rollback_new();
                    return fail(err, "KV pool: zeroing a new page");
                }
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            rollback_new();
            return fail(err, "KV pool: zeroing a new page");
        }
    }
    return true;
}

bool kv_pool::trim(int32_t slot, int64_t keep_cells, std::string & err) {
    if (!live_ || slot < 0 || slot >= n_slots_) {
        return fail(err, "KV pool: no slot " + std::to_string(slot));
    }
    const int32_t keep = kv_pages::pages_for(keep_cells, page_cells_, pages_.n_pages());
    bool ok = true;
    for (int32_t l = pages_.mapped(slot) - 1; l >= keep; --l) {
        ok = unmap_page(slot, l, err) && ok;
    }
    std::vector<int32_t> out;
    pages_.give(slot, keep, out);
    return ok;
}

// ---- COW: forkable slots ----

bool kv_pool::probe_vmm_aliasing(int32_t device, std::string & detail) {
    const vmm_api & a = vmm();
    if (!a.ok) {
        detail = "no driver VMM entry points";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        detail = "cudaSetDevice failed";
        return false;
    }
    const CUmemAllocationProp p = prop_of(device);
    size_t g = 0;
    if (a.granularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) {
        detail = "granularity query failed";
        return false;
    }
#ifdef FNFL_HIP
    if (g < (size_t(2) << 20)) {
        g = size_t(2) << 20; // the pool's own chunk (KFD sub-range access checks want 2 MiB)
    }
#endif
    CUmemGenericAllocationHandle h = 0;
    CUdeviceptr v[2] = {0, 0};
    bool mapped[2] = {false, false};
    bool ok = true;
    char b[256];
    CUresult rc = CUDA_SUCCESS;
    std::string what;
    if ((rc = a.create(&h, g, &p, 0)) != CUDA_SUCCESS) {
        ok = false;
        what = "create";
    }
    for (int32_t i = 0; ok && i < 2; ++i) {
        if ((rc = a.reserve(&v[i], g, g, 0, 0)) != CUDA_SUCCESS) {
            ok = false;
            what = i == 0 ? "reserve #1" : "reserve #2";
        }
    }
    CUmemAccessDesc acc = {};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = device;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (int32_t i = 0; ok && i < 2; ++i) {
        if ((rc = a.map(v[i], g, 0, h, 0)) != CUDA_SUCCESS) {
            ok = false;
            what = i == 0 ? "map #1" : "map #2 (the same handle at a second range)";
            break;
        }
        mapped[i] = true;
        if ((rc = a.set_access(v[i], g, &acc, 1)) != CUDA_SUCCESS) {
            ok = false;
            what = i == 0 ? "access #1" : "access #2";
        }
    }
    bool seen12 = false, seen21 = false;
    if (ok) {
        // a pattern through range 1, read through range 2; another through range 2, read through range 1
        std::vector<uint32_t> w(g / 4), r(g / 4);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = uint32_t(i * 2654435761u) ^ 0x5a5a1234u;
        }
        // reason: device virtual addresses as the runtime's pointers
        void * p1 = reinterpret_cast<void *>(v[0]);
        void * p2 = reinterpret_cast<void *>(v[1]);
        if (cudaMemcpy(p1, w.data(), g, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(r.data(), p2, g, cudaMemcpyDeviceToHost) == cudaSuccess) {
            seen12 = std::memcmp(w.data(), r.data(), g) == 0;
        }
        if (cudaMemset(p2, 0xc3, g) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(r.data(), p1, g, cudaMemcpyDeviceToHost) == cudaSuccess) {
            seen21 = true;
            for (size_t i = 0; i < r.size() && seen21; ++i) {
                seen21 = r[i] == 0xc3c3c3c3u;
            }
        }
        (void)cudaGetLastError();
        ok = seen12 && seen21;
        if (!ok) {
            what = "visibility";
        }
    }
    for (int32_t i = 1; i >= 0; --i) {
        if (mapped[i]) {
            (void)a.unmap(v[i], g);
        }
        if (v[i] != 0) {
            (void)a.address_free(v[i], g);
        }
    }
    if (h != 0) {
        (void)a.release(h);
    }
    (void)cudaGetLastError();
    if (ok) {
        snprintf(b, sizeof b, "one %zu-byte handle mapped at two ranges on device %d: writes through each seen through "
                 "the other", g, device);
    } else {
        snprintf(b, sizeof b, "device %d: %s failed (CUresult %d; range 1 -> 2 %s, 2 -> 1 %s)", device, what.c_str(),
                 static_cast<int32_t>(rc), seen12 ? "seen" : "not seen", seen21 ? "seen" : "not seen");
    }
    detail = b;
    return ok;
}

bool kv_pool::copy_page(int32_t from, int32_t from_l, int32_t to, int32_t to_l, std::string & err) {
    const size_t nc = cls_.size();
    for (int32_t c = 0; c < 2; ++c) {
        if (cudaSetDevice(dev_[c]) != cudaSuccess) {
            return fail(err, "KV pool: cudaSetDevice");
        }
        for (const slice & s : slices_[c]) {
            const uint64_t src = va_[c][size_t(from) * nc + size_t(s.cls)] + uint64_t(s.off + int64_t(from_l) * s.stride);
            const uint64_t dst = va_[c][size_t(to) * nc + size_t(s.cls)] + uint64_t(s.off + int64_t(to_l) * s.stride);
            // reason: the mapped virtual addresses as the runtime's pointers
            if (cudaMemcpyAsync(reinterpret_cast<void *>(dst), reinterpret_cast<const void *>(src), size_t(s.bytes),
                                cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
                return fail(err, "KV pool: page copy");
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return fail(err, "KV pool: page copy");
        }
    }
    return true;
}

bool kv_pool::fork_slot(int32_t src_slot, int32_t dst_slot, int64_t keep_cells, std::string & err) {
    if (!live_ || src_slot < 0 || src_slot >= n_slots_ || dst_slot < 0 || dst_slot >= n_slots_ ||
        src_slot == dst_slot) {
        return fail(err, "KV pool: fork of slot " + std::to_string(src_slot) + " into slot " +
                             std::to_string(dst_slot));
    }
    if (pages_.mapped(dst_slot) > 0 && !trim(dst_slot, 0, err)) {
        return false;
    }
    keep_cells = std::max<int64_t>(0, std::min<int64_t>(keep_cells, mapped_cells(src_slot)));
    const int32_t n_full = static_cast<int32_t>(keep_cells / page_cells_);
    const int32_t want = kv_pages::pages_for(keep_cells, page_cells_, pages_.n_pages());
    if (want == 0) {
        return true;
    }
    if (aliasing_ < 0) {
        std::string d0, d1;
        const bool a0 = probe_vmm_aliasing(dev_[0], d0);
        const bool a1 = single_ || dev_[1] == dev_[0] ? a0 : probe_vmm_aliasing(dev_[1], d1);
        aliasing_ = a0 && a1 ? 1 : 0;
    }
    std::string e2;
    const auto undo = [&]() {
        for (int32_t l = pages_.mapped(dst_slot) - 1; l >= 0; --l) {
            unmap_page(dst_slot, l, e2); // a page not mapped yet fails its unmap, harmlessly
        }
        std::vector<int32_t> back;
        pages_.give(dst_slot, 0, back);
        return false;
    };
    int32_t first = 0; // the first logical page a copy fills
    if (aliasing_ == 1 && n_full > 0) {
        std::vector<int32_t> aliased;
        if (!pages_.fork(src_slot, dst_slot, n_full, aliased)) {
            return fail(err, "KV pool: fork bookkeeping");
        }
        for (int32_t l = 0; l < n_full; ++l) {
            if (!map_page(dst_slot, l, aliased[size_t(l)], err)) {
                return undo();
            }
        }
        first = n_full;
    }
    if (first < want) {
        std::vector<int32_t> taken;
        if (!pages_.take(dst_slot, want, taken)) {
            err = "KV pool: fork of slot " + std::to_string(src_slot) + " needs " + std::to_string(want - first) +
                  " free pages; " + std::to_string(pages_.free_pages()) + " are free";
            return undo();
        }
        for (int32_t l = first; l < want; ++l) {
            if (!map_page(dst_slot, l, pages_.physical(dst_slot, l), err)) {
                return undo();
            }
        }
        for (int32_t l = first; l < want; ++l) {
            if (!copy_page(src_slot, l, dst_slot, l, err)) {
                return undo();
            }
        }
    }
    return true;
}

bool kv_pool::cow_break(int32_t slot, int64_t cell, std::string & err) {
    if (!live_ || slot < 0 || slot >= n_slots_ || cell < 0) {
        return fail(err, "KV pool: no slot " + std::to_string(slot));
    }
    const int32_t l = static_cast<int32_t>(cell / page_cells_);
    if (l >= pages_.mapped(slot)) {
        return fail(err, "KV pool: cell " + std::to_string(cell) + " of slot " + std::to_string(slot) +
                             " is not mapped");
    }
    if (!pages_.is_shared(slot, l)) {
        return true;
    }
    int32_t holder = -1, hl = -1;
    if (!pages_.other_holder(pages_.physical(slot, l), slot, holder, hl)) {
        return fail(err, "KV pool: a shared page without another holder");
    }
    int32_t old_phys = -1, new_phys = -1;
    if (!pages_.cow_replace(slot, l, old_phys, new_phys)) {
        return fail(err, "KV pool: copy-on-write of slot " + std::to_string(slot) + " page " + std::to_string(l) +
                             ": no free page");
    }
    std::string e2;
    if (!unmap_page(slot, l, err)) {
        map_page(slot, l, old_phys, e2); // restore any partially unmapped card
        pages_.cow_revert(slot, l, old_phys, new_phys);
        return false;
    }
    if (!map_page(slot, l, new_phys, err) || !copy_page(holder, hl, slot, l, err)) {
        unmap_page(slot, l, e2);
        map_page(slot, l, old_phys, e2); // back on the shared page the holder still maps
        pages_.cow_revert(slot, l, old_phys, new_phys);
        return false;
    }
    return true;
}

uint8_t * kv_pool::part_base(int32_t slot, const std::string & name, int32_t part, int32_t card) const {
    if (!live_ || slot < 0 || slot >= n_slots_ || card < 0 || card > 1) {
        return nullptr;
    }
    const size_t nc = cls_.size();
    for (const slice & s : slices_[card]) {
        if (cls_[size_t(s.cls)].name == name && s.part == part) {
            // reason: a device virtual address is an integer; the caller reads it as a byte pointer
            return reinterpret_cast<uint8_t *>(va_[card][size_t(slot) * nc + size_t(s.cls)] + uint64_t(s.off));
        }
    }
    return nullptr;
}

int64_t kv_pool::shared_saved_bytes(int32_t card) const {
    if (card < 0 || card > 1) {
        return 0;
    }
    return int64_t(pages_.logical_pages() - pages_.used_pages()) * page_bytes_[card];
}

int64_t kv_pool::live_bytes(int32_t slot, const std::string & name, int32_t part, int32_t card) const {
    for (const pclass & pc : cls_) {
        if (pc.name != name || part < 0 || part >= static_cast<int32_t>(pc.per_cell.size())) {
            continue;
        }
        if (pc.per_cell[size_t(part)] == 0) {
            return -1; // the caller's plan bytes (fixed)
        }
        for (const slice & s : slices_[card]) {
            if (cls_[size_t(s.cls)].name == name && s.part == part) {
                return int64_t(pages_.mapped(slot)) * s.stride;
            }
        }
    }
    return -1;
}

int64_t kv_pool::range_bytes(const std::string & name, int32_t card) const {
    for (const pclass & pc : cls_) {
        if (pc.name == name && card >= 0 && card < 2) {
            return pc.range[card];
        }
    }
    return 0;
}

std::vector<std::string> kv_pool::ledger() const {
    std::vector<std::string> out;
    char b[512];
    snprintf(b, sizeof b,
             "KV pool (MU1): %d pages of %d cells (%lld cells, the whole capacity, shared by %d slots; each slot's "
             "logical range is %lld cells); page %lld / %lld bytes on cards 0 / 1 (granularity %lld / %lld); "
             "physical %.3f / %.3f GiB",
             pages_.n_pages(), page_cells_, (long long)capacity_cells(), n_slots_, (long long)n_cells_,
             (long long)page_bytes_[0], (long long)page_bytes_[1], (long long)gran_[0], (long long)gran_[1],
             double(page_bytes_[0]) * pages_.n_pages() / 1073741824.0,
             double(page_bytes_[1]) * pages_.n_pages() / 1073741824.0);
    out.push_back(b);
    int64_t va[2] = {0, 0}, tail[2] = {0, 0};
    for (const pclass & pc : cls_) {
        for (int32_t c = 0; c < 2; ++c) {
            va[c] += pc.range[c] * n_slots_;
            tail[c] += pc.tail[c] * n_slots_;
        }
    }
    snprintf(b, sizeof b,
             "KV pool (MU1): virtual %.3f / %.3f GiB reserved (%d slots x %zu classes); fixed tails mapped %.2f / %.2f "
             "MiB; slices a page %zu / %zu",
             double(va[0]) / 1073741824.0, double(va[1]) / 1073741824.0, n_slots_, cls_.size(),
             double(tail[0]) / 1048576.0, double(tail[1]) / 1048576.0, slices_[0].size(), slices_[1].size());
    out.push_back(b);
    return out;
}

} // namespace fn::model
