// PoC Stream F: the persistent NVMe cartridge store (see fn/runtime/cartridge_store.h). POSIX only.
#include "fn/runtime/cartridge_store.h"

#include "fn/runtime/state_blob.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fn::runtime {

static_assert(sizeof(cart_head) <= size_t(cart_payload_off), "the header fits its region");
static_assert(offsetof(cart_head, head_sum) + sizeof(uint64_t) == sizeof(cart_head), "head_sum is the last field");

// ---- XXH64 ----

namespace {
constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
inline uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t rd64(const uint8_t * p) { uint64_t v; std::memcpy(&v, p, 8); return v; }  // little-endian hosts
inline uint32_t rd32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t round1(uint64_t acc, uint64_t in) { acc += in * P2; acc = rotl(acc, 31); return acc * P1; }
inline uint64_t merge1(uint64_t acc, uint64_t v) { acc ^= round1(0, v); return acc * P1 + P4; }

uint64_t tail_avalanche(uint64_t h, const uint8_t * p, size_t n) {
    while (n >= 8) { h ^= round1(0, rd64(p)); h = rotl(h, 27) * P1 + P4; p += 8; n -= 8; }
    if (n >= 4) { h ^= uint64_t(rd32(p)) * P1; h = rotl(h, 23) * P2 + P3; p += 4; n -= 4; }
    while (n > 0) { h ^= uint64_t(*p) * P5; h = rotl(h, 11) * P1; ++p; --n; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}
}  // namespace

void xxh64_reset(xxh64_state & s, uint64_t seed) {
    s = xxh64_state{};
    s.seed = seed;
    s.v[0] = seed + P1 + P2;
    s.v[1] = seed + P2;
    s.v[2] = seed;
    s.v[3] = seed - P1;
}

void xxh64_update(xxh64_state & s, const void * data, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    s.total += n;
    if (s.buf_n + n < 32) {
        std::memcpy(s.buf + s.buf_n, p, n);
        s.buf_n += uint32_t(n);
        return;
    }
    if (s.buf_n > 0) {
        const size_t fill = 32 - s.buf_n;
        std::memcpy(s.buf + s.buf_n, p, fill);
        for (int i = 0; i < 4; ++i) s.v[i] = round1(s.v[i], rd64(s.buf + 8 * i));
        p += fill;
        n -= fill;
        s.buf_n = 0;
    }
    uint64_t v0 = s.v[0], v1 = s.v[1], v2 = s.v[2], v3 = s.v[3];
    while (n >= 32) {
        v0 = round1(v0, rd64(p));
        v1 = round1(v1, rd64(p + 8));
        v2 = round1(v2, rd64(p + 16));
        v3 = round1(v3, rd64(p + 24));
        p += 32;
        n -= 32;
    }
    s.v[0] = v0; s.v[1] = v1; s.v[2] = v2; s.v[3] = v3;
    if (n > 0) {
        std::memcpy(s.buf, p, n);
        s.buf_n = uint32_t(n);
    }
}

uint64_t xxh64_digest(const xxh64_state & s) {
    uint64_t h;
    if (s.total >= 32) {
        h = rotl(s.v[0], 1) + rotl(s.v[1], 7) + rotl(s.v[2], 12) + rotl(s.v[3], 18);
        for (int i = 0; i < 4; ++i) h = merge1(h, s.v[i]);
    } else {
        h = s.seed + P5;
    }
    h += s.total;
    return tail_avalanche(h, s.buf, s.buf_n);
}

uint64_t xxh64(const void * data, size_t n, uint64_t seed) {
    xxh64_state s;
    xxh64_reset(s, seed);
    xxh64_update(s, data, n);
    return xxh64_digest(s);
}

// ---- header ----

uint64_t cart_head_sum(const cart_head & h) {
    return xxh64(&h, offsetof(cart_head, head_sum));
}

bool cart_head_check(const cart_head & h, int64_t file_bytes, std::string & err) {
    if (h.magic != cart_magic || h.version != cart_version) {
        err = "cartridge: bad magic/version";
        return false;
    }
    if (h.head_bytes != sizeof(cart_head) || h.payload_off != cart_payload_off) {
        err = "cartridge: header shape";
        return false;
    }
    if (cart_head_sum(h) != h.head_sum) {
        err = "cartridge: header checksum";
        return false;
    }
    if (h.payload_bytes < 0 || file_bytes != h.payload_off + h.payload_bytes) {
        err = "cartridge: file length " + std::to_string(file_bytes) + " != header's " +
              std::to_string(h.payload_off + h.payload_bytes) + " (truncated or extended)";
        return false;
    }
    if (h.key.n_tokens < 0) {
        err = "cartridge: negative n_tokens";
        return false;
    }
    return true;
}

namespace {
int64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

bool write_all(int fd, const void * data, int64_t n, xxh64_state * sum) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    constexpr int64_t kChunk = int64_t(8) << 20;  // sum and write in 8 MiB pieces: the sum stays cache-hot
    while (n > 0) {
        const int64_t c = std::min(n, kChunk);
        if (sum) xxh64_update(*sum, p, size_t(c));
        int64_t done = 0;
        while (done < c) {
            const ssize_t w = ::write(fd, p + done, size_t(c - done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            done += w;
        }
        p += c;
        n -= c;
    }
    return true;
}

bool parse_name(const char * name, cart_key & k) {
    unsigned long long a = 0, b = 0;
    long long          n = 0;
    int                used = 0;
    if (std::sscanf(name, "%16llx-%16llx-%lld.fnc%n", &a, &b, &n, &used) != 3 || name[used] != '\0' || n < 0) {
        return false;
    }
    char canon[96];
    std::snprintf(canon, sizeof canon, "%016llx-%016llx-%lld.fnc", a, b, n);
    if (std::strcmp(name, canon) != 0) {
        return false;
    }
    k.model_fp = a;
    k.prefix_hash = b;
    k.n_tokens = n;
    return true;
}

// read-only open that leaves atime alone (the store sets it itself): a strictatime mount would otherwise stamp every
// scanned header "used" and flatten the LRU order. O_NOATIME needs the file's owner; fall back without it.
int open_ro(const std::string & path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOATIME);
    if (fd < 0 && errno == EPERM) fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    return fd;
}

bool fsync_dir(const std::string & dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
}
}  // namespace

// ---- mapped_cartridge ----

mapped_cartridge::~mapped_cartridge() { reset(); }

mapped_cartridge::mapped_cartridge(mapped_cartridge && o) noexcept
    : map_(o.map_), map_len_(o.map_len_), head_(o.head_) {
    o.map_ = nullptr;
    o.map_len_ = 0;
}

mapped_cartridge & mapped_cartridge::operator=(mapped_cartridge && o) noexcept {
    if (this != &o) {
        reset();
        map_ = o.map_;
        map_len_ = o.map_len_;
        head_ = o.head_;
        o.map_ = nullptr;
        o.map_len_ = 0;
    }
    return *this;
}

void mapped_cartridge::reset() {
    if (map_) {
        ::munmap(const_cast<uint8_t *>(map_), map_len_);
    }
    map_ = nullptr;
    map_len_ = 0;
    head_ = cart_head{};
}

bool mapped_cartridge::blob(ctx_blob_head & head, std::vector<ctx_blob_sec> & secs, std::string & err) const {
    if (!map_) {
        err = "cartridge: not mapped";
        return false;
    }
    return ctx_blob_read(data(), size(), head, secs, err);
}

// ---- cartridge_store ----

std::string cartridge_store::path_for(const cart_key & key) const {
    char name[80];
    std::snprintf(name, sizeof name, "%016" PRIx64 "-%016" PRIx64 "-%" PRId64 ".fnc", key.model_fp, key.prefix_hash,
                  key.n_tokens);
    return cfg_.dir + "/" + name;
}

bool cartridge_store::init(const cartridge_store_cfg & cfg, std::string & err) {
    cfg_ = cfg;
    while (cfg_.dir.size() > 1 && cfg_.dir.back() == '/') cfg_.dir.pop_back();
    if (cfg_.dir.empty()) {
        err = "cartridge store: empty dir";
        return false;
    }
    if (::mkdir(cfg_.dir.c_str(), 0700) != 0 && errno != EEXIST) {
        err = "cartridge store: mkdir " + cfg_.dir + ": " + std::strerror(errno);
        return false;
    }
    return scan(err);
}

int32_t cartridge_store::find(const cart_key & key) const {
    for (size_t i = 0; i < idx_.size(); ++i) {
        if (idx_[i].key == key) return int32_t(i);
    }
    return -1;
}

void cartridge_store::drop(size_t i, bool unlink_file) {
    if (unlink_file) ::unlink(idx_[i].path.c_str());
    used_ -= uint64_t(idx_[i].size_bytes);
    idx_.erase(idx_.begin() + ptrdiff_t(i));
}

void cartridge_store::quarantine(const std::string & path) {
    ::unlink(path.c_str());
    ++st_.n_quarantined;
}

void cartridge_store::touch(cart_entry & e) {
    e.last_used_ns = std::max(now_ns(), e.last_used_ns + 1);  // strictly increasing: LRU order stays total
    timespec ts[2];
    ts[0].tv_sec = e.last_used_ns / 1000000000;
    ts[0].tv_nsec = e.last_used_ns % 1000000000;
    ts[1].tv_sec = 0;
    ts[1].tv_nsec = UTIME_OMIT;  // mtime stays the write time
    ::utimensat(AT_FDCWD, e.path.c_str(), ts, 0);
}

bool cartridge_store::scan(std::string & err) {
    idx_.clear();
    used_ = 0;
    DIR * d = ::opendir(cfg_.dir.c_str());
    if (!d) {
        err = "cartridge store: opendir " + cfg_.dir + ": " + std::strerror(errno);
        return false;
    }
    std::vector<std::string> names;
    while (dirent * de = ::readdir(d)) {
        names.emplace_back(de->d_name);
    }
    ::closedir(d);
    std::sort(names.begin(), names.end());
    for (const std::string & name : names) {
        const std::string path = cfg_.dir + "/" + name;
        if (name.rfind(".tmp-", 0) == 0) {
            // a writer that died before rename(2); a live writer in another process would lose its temp file, so
            // a store directory belongs to one process at a time (the server's)
            if (::unlink(path.c_str()) == 0) ++st_.n_tmp_removed;
            continue;
        }
        cart_key nk;
        if (!parse_name(name.c_str(), nk)) continue;  // not ours
        const int fd = open_ro(path);
        if (fd < 0) continue;
        struct stat sb {};
        cart_head h;
        std::string why;
        bool ok = ::fstat(fd, &sb) == 0;
        if (ok && sb.st_size < int64_t(sizeof h)) {
            why = "cartridge: shorter than its header";
            ok = false;
        } else if (ok) {
            ok = ::pread(fd, &h, sizeof h, 0) == ssize_t(sizeof h) && cart_head_check(h, sb.st_size, why);
            if (ok && !(h.key == nk)) {
                why = "cartridge: name disagrees with its key";
                ok = false;
            }
        }
        ::close(fd);
        if (!ok) {
            std::fprintf(stderr, "cartridge store: quarantine %s: %s\n", name.c_str(), why.c_str());
            quarantine(path);
            continue;
        }
        cart_entry e;
        e.key = h.key;
        e.payload_bytes = h.payload_bytes;
        e.size_bytes = sb.st_size;
        e.last_used_ns = int64_t(sb.st_atim.tv_sec) * 1000000000 + sb.st_atim.tv_nsec;
        e.path = path;
        used_ += uint64_t(e.size_bytes);
        idx_.push_back(std::move(e));
    }
    evict_to(0);
    return true;
}

void cartridge_store::evict_to(uint64_t incoming) {
    if (cfg_.quota_bytes == 0) return;
    while (!idx_.empty() && used_ + incoming > cfg_.quota_bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < idx_.size(); ++i) {
            if (idx_[i].last_used_ns < idx_[lru].last_used_ns) lru = i;
        }
        ++st_.n_evicted;
        st_.bytes_evicted += idx_[lru].size_bytes;
        drop(lru, true);
    }
}

bool cartridge_store::erase(const cart_key & key) {
    const int32_t i = find(key);
    if (i < 0) return false;
    drop(size_t(i), true);
    return true;
}

bool cartridge_store::put(const cart_key & key, const void * payload, int64_t bytes, std::string & err) {
    if (bytes < 0 || (bytes > 0 && payload == nullptr) || key.n_tokens < 0) {
        err = "cartridge: bad put arguments";
        return false;
    }
    const uint64_t file_bytes = uint64_t(cart_payload_off + bytes);
    if (cfg_.quota_bytes != 0 && file_bytes > cfg_.quota_bytes) {
        err = "cartridge: " + std::to_string(file_bytes) + " bytes exceed the quota " + std::to_string(cfg_.quota_bytes);
        return false;
    }
    if (cfg_.require_fsb1) {
        ctx_blob_head bh;
        std::vector<ctx_blob_sec> bs;
        if (!ctx_blob_read(static_cast<const uint8_t *>(payload), bytes, bh, bs, err)) {
            err = "cartridge: payload is not a state blob: " + err;
            return false;
        }
        if (ctx_blob_extent(bh, bs) > bytes) {
            err = "cartridge: blob extends past the payload";
            return false;
        }
    }
    // replacing a key: its old bytes leave the quota before eviction picks victims
    const int32_t old = find(key);
    cart_entry    prev;
    const bool    had_prev = old >= 0;
    if (had_prev) {
        prev = idx_[size_t(old)];
        drop(size_t(old), false);  // rename(2) replaces the file itself
    }
    auto restore_prev = [&]() {
        if (had_prev) {
            // no rename happened: the old file is untouched (it left the index, so eviction never unlinked it)
            used_ += uint64_t(prev.size_bytes);
            idx_.push_back(std::move(prev));
        }
    };
    evict_to(file_bytes);

    const std::string tmp = cfg_.dir + "/.tmp-" + std::to_string(::getpid()) + "-" + std::to_string(tmp_seq_++);
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cartridge: create " + tmp + ": " + std::strerror(errno);
        restore_prev();
        return false;
    }
    cart_head h;
    h.key = key;
    h.payload_bytes = bytes;
    h.created_ns = now_ns();
    // the payload first (summing as it goes), the header region last: a reader never sees a valid header over a
    // partial payload even without the rename (and the rename makes it moot)
    xxh64_state sum;
    xxh64_reset(sum);
    bool ok = ::lseek(fd, cart_payload_off, SEEK_SET) == cart_payload_off && write_all(fd, payload, bytes, &sum);
    if (ok) {
        h.payload_sum = xxh64_digest(sum);
        h.head_sum = cart_head_sum(h);
        uint8_t region[cart_payload_off] = {};
        std::memcpy(region, &h, sizeof h);
        ok = ::pwrite(fd, region, sizeof region, 0) == ssize_t(sizeof region);
    }
    if (ok && cfg_.durable) ok = ::fsync(fd) == 0;
    int saved = ok ? 0 : errno;
    ::close(fd);
    const std::string path = path_for(key);
    if (ok) {
        ok = ::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) saved = errno;
    }
    if (!ok) {
        err = "cartridge: write " + tmp + ": " + std::strerror(saved);
        ::unlink(tmp.c_str());
        restore_prev();
        return false;
    }
    if (cfg_.durable) fsync_dir(cfg_.dir);
    cart_entry e;
    e.key = key;
    e.payload_bytes = bytes;
    e.size_bytes = int64_t(file_bytes);
    e.path = path;
    used_ += file_bytes;
    idx_.push_back(std::move(e));
    touch(idx_.back());
    ++st_.n_put;
    return true;
}

bool cartridge_store::open(const cart_key & key, mapped_cartridge & out, bool verify, std::string & err) {
    out.reset();
    const int32_t i = find(key);
    if (i < 0) {
        ++st_.n_miss;
        err = "cartridge: miss";
        return false;
    }
    cart_entry & e = idx_[size_t(i)];
    const int fd = open_ro(e.path);
    if (fd < 0) {
        err = "cartridge: open " + e.path + ": " + std::strerror(errno);
        drop(size_t(i), false);
        ++st_.n_miss;
        return false;
    }
    struct stat sb {};
    std::string why;
    bool ok = ::fstat(fd, &sb) == 0;
    if (ok && sb.st_size < cart_payload_off) {
        why = "cartridge: shorter than its header region";
        ok = false;
    }
    void * m = MAP_FAILED;
    if (ok) {
        m = ::mmap(nullptr, size_t(sb.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ok = m != MAP_FAILED;
        if (!ok) why = std::string("cartridge: mmap: ") + std::strerror(errno);
    }
    ::close(fd);  // the mapping holds the file
    if (ok) {
        ::madvise(m, size_t(sb.st_size), MADV_SEQUENTIAL);
        ::madvise(m, size_t(sb.st_size), MADV_WILLNEED);
        out.map_ = static_cast<const uint8_t *>(m);
        out.map_len_ = size_t(sb.st_size);
        std::memcpy(&out.head_, out.map_, sizeof(cart_head));
        ok = cart_head_check(out.head_, sb.st_size, why);
        if (ok && !(out.head_.key == key)) {
            why = "cartridge: key mismatch";
            ok = false;
        }
        if (ok && verify && xxh64(out.data(), size_t(out.size())) != out.head_.payload_sum) {
            why = "cartridge: payload checksum";
            ok = false;
        }
        if (ok && cfg_.require_fsb1) {
            ctx_blob_head bh;
            std::vector<ctx_blob_sec> bs;
            ok = out.blob(bh, bs, why) && ctx_blob_extent(bh, bs) <= out.size();
            if (ok == false && why.empty()) why = "cartridge: blob extends past the payload";
        }
    }
    if (!ok) {
        out.reset();
        std::fprintf(stderr, "cartridge store: quarantine %s: %s\n", e.path.c_str(), why.c_str());
        err = why;
        const std::string path = e.path;
        drop(size_t(i), false);
        quarantine(path);
        ++st_.n_miss;
        return false;
    }
    touch(e);
    ++st_.n_hit;
    return true;
}

int32_t cartridge_store::best_prefix(uint64_t model_fp,
                                     const std::vector<std::pair<int64_t, uint64_t>> & candidates) const {
    int32_t best = -1;
    for (size_t c = 0; c < candidates.size(); ++c) {
        const cart_key k{model_fp, candidates[c].second, candidates[c].first};
        if (find(k) >= 0 && (best < 0 || candidates[c].first > candidates[size_t(best)].first)) {
            best = int32_t(c);
        }
    }
    return best;
}

}  // namespace fn::runtime
