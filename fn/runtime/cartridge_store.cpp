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
#include <sys/file.h>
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
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NOATIME);
    if (fd < 0 && errno == EPERM) fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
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

cartridge_store::~cartridge_store() { close(); }

void cartridge_store::close() {
    if (lock_fd_ >= 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
}

std::string cartridge_store::path_for(const cart_key & key) const {
    char name[80];
    std::snprintf(name, sizeof name, "%016" PRIx64 "-%016" PRIx64 "-%" PRId64 ".fnc", key.model_fp, key.prefix_hash,
                  key.n_tokens);
    return cfg_.dir + "/" + name;
}

bool cartridge_store::init(const cartridge_store_cfg & cfg, std::string & err) {
    close();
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
    struct stat dsb {};
    if (cfg_.exclusive_lock) {
        if (::lstat(cfg_.dir.c_str(), &dsb) != 0 || !S_ISDIR(dsb.st_mode)) {
            err = "cartridge store: not a real directory (symlinks refused): " + cfg_.dir;
            return false;
        }
        if (dsb.st_uid != ::geteuid()) {
            err = "cartridge store: directory not owned by current user: " + cfg_.dir;
            return false;
        }
        if ((dsb.st_mode & 0022) != 0) {
            err = "cartridge store: directory must not be group- or world-writable (use chmod 0700): " + cfg_.dir;
            return false;
        }
        const std::string lpath = cfg_.dir + "/.lock";
        const int lfd = ::open(lpath.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (lfd < 0) {
            err = "cartridge store: open lock " + lpath + ": " + std::strerror(errno);
            return false;
        }
        if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
            const int saved = errno;
            ::close(lfd);
            err = "cartridge store: directory already locked by another process (" + lpath + "): " +
                  std::strerror(saved);
            return false;
        }
        lock_fd_ = lfd;
    } else if (::stat(cfg_.dir.c_str(), &dsb) != 0 || !S_ISDIR(dsb.st_mode)) {
        err = "cartridge store: not a directory: " + cfg_.dir;
        return false;
    }
    if (!scan(err)) {
        close();
        return false;
    }
    return true;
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
        e.created_ns = h.created_ns;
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

bool cartridge_store::prepare_put(const cart_key & key, const void * payload, int64_t bytes, cart_staged & out,
                                  std::string & err) {
    out = cart_staged{};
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
    const uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp = cfg_.dir + "/.tmp-" + std::to_string(::getpid()) + "-" + std::to_string(seq);
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "cartridge: create " + tmp + ": " + std::strerror(errno);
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
    const int saved = ok ? 0 : errno;
    ::close(fd);
    if (!ok) {
        err = "cartridge: write " + tmp + ": " + std::strerror(saved);
        ::unlink(tmp.c_str());
        return false;
    }
    out.key = key;
    out.tmp_path = tmp;
    out.payload_bytes = bytes;
    out.file_bytes = file_bytes;
    out.created_ns = h.created_ns;
    return true;
}

bool cartridge_store::commit_put_locked(cart_staged & staged, std::vector<std::string> & victims_out,
                                        std::string & path_out, int64_t & atime_ns_out, std::string & err) {
    victims_out.clear();
    path_out.clear();
    atime_ns_out = 0;
    if (staged.tmp_path.empty()) {
        err = "cartridge: empty staged file";
        return false;
    }
    // replacing a key: its old bytes leave the quota before eviction picks victims
    const int32_t old = find(staged.key);
    cart_entry    prev;
    const bool    had_prev = old >= 0;
    if (had_prev) {
        prev = idx_[size_t(old)];
        drop(size_t(old), false);  // rename(2) replaces the file itself
    }
    auto restore_prev = [&]() {
        if (had_prev) {
            used_ += uint64_t(prev.size_bytes);
            idx_.push_back(std::move(prev));
        }
    };
    // Pick eviction victims from idx_ without unlinking yet (unlink runs outside lock in finish_put).
    std::vector<cart_entry> evicted_entries;
    if (cfg_.quota_bytes != 0) {
        while (!idx_.empty() && used_ + staged.file_bytes > cfg_.quota_bytes) {
            size_t lru = 0;
            for (size_t i = 1; i < idx_.size(); ++i) {
                if (idx_[i].last_used_ns < idx_[lru].last_used_ns) lru = i;
            }
            evicted_entries.push_back(idx_[lru]);
            used_ -= uint64_t(idx_[lru].size_bytes);
            idx_.erase(idx_.begin() + ptrdiff_t(lru));
        }
    }

    const std::string path = path_for(staged.key);
    if (::rename(staged.tmp_path.c_str(), path.c_str()) != 0) {
        const int saved = errno;
        err = "cartridge: rename " + staged.tmp_path + ": " + std::strerror(saved);
        ::unlink(staged.tmp_path.c_str());
        staged.tmp_path.clear();
        for (auto & ev : evicted_entries) {
            used_ += uint64_t(ev.size_bytes);
            idx_.push_back(std::move(ev));
        }
        restore_prev();
        return false;
    }
    staged.tmp_path.clear();
    for (const auto & ev : evicted_entries) {
        ++st_.n_evicted;
        st_.bytes_evicted += ev.size_bytes;
        victims_out.push_back(ev.path);
    }
    cart_entry e;
    e.key = staged.key;
    e.payload_bytes = staged.payload_bytes;
    e.size_bytes = int64_t(staged.file_bytes);
    e.created_ns = staged.created_ns;
    e.last_used_ns = now_ns();
    e.path = path;
    used_ += staged.file_bytes;
    idx_.push_back(std::move(e));
    ++st_.n_put;
    path_out = path;
    atime_ns_out = idx_.back().last_used_ns;
    return true;
}

void cartridge_store::finish_put(const std::vector<std::string> & victims, const std::string & committed_path,
                                 int64_t atime_ns) const {
    for (const std::string & v : victims) {
        ::unlink(v.c_str());
    }
    if (cfg_.durable) {
        fsync_dir(cfg_.dir);
    }
    if (!committed_path.empty() && atime_ns > 0) {
        timespec ts[2];
        ts[0].tv_sec = atime_ns / 1000000000;
        ts[0].tv_nsec = atime_ns % 1000000000;
        ts[1].tv_sec = 0;
        ts[1].tv_nsec = UTIME_OMIT;
        ::utimensat(AT_FDCWD, committed_path.c_str(), ts, 0);
    }
}

bool cartridge_store::commit_put(cart_staged & staged, std::string & err) {
    std::vector<std::string> victims;
    std::string              path;
    int64_t                  atime_ns = 0;
    if (!commit_put_locked(staged, victims, path, atime_ns, err)) {
        return false;
    }
    finish_put(victims, path, atime_ns);
    return true;
}

bool cartridge_store::put(const cart_key & key, const void * payload, int64_t bytes, std::string & err) {
    cart_staged staged;
    if (!prepare_put(key, payload, bytes, staged, err)) {
        return false;
    }
    return commit_put(staged, err);
}

bool cartridge_store::touch_key(const cart_key & key) {
    const int32_t i = find(key);
    if (i < 0) return false;
    touch(idx_[size_t(i)]);
    return true;
}

bool cartridge_store::open_mapped(const cart_key & key, mapped_cartridge & out, std::string & err) {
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

bool cartridge_store::verify_mapped(const mapped_cartridge & m, std::string & err) const {
    if (!m.valid()) {
        err = "cartridge: not mapped";
        return false;
    }
    if (xxh64(m.data(), size_t(m.size())) != m.head().payload_sum) {
        err = "cartridge: payload checksum";
        return false;
    }
    if (cfg_.require_fsb1) {
        ctx_blob_head bh;
        std::vector<ctx_blob_sec> bs;
        if (!m.blob(bh, bs, err)) {
            return false;
        }
        if (ctx_blob_extent(bh, bs) > m.size()) {
            err = "cartridge: blob extends past the payload";
            return false;
        }
    }
    return true;
}

bool cartridge_store::quarantine_entry(const cart_key & key, int64_t expected_created_ns, bool adjust_hit_to_miss) {
    if (adjust_hit_to_miss) {
        if (st_.n_hit > 0) --st_.n_hit;
        ++st_.n_miss;
    }
    const int32_t i = find(key);
    if (i < 0) return false;
    if (expected_created_ns != 0 && idx_[size_t(i)].created_ns != expected_created_ns) {
        return false; // replaced by a newer write since open_mapped()
    }
    const std::string path = idx_[size_t(i)].path;
    drop(size_t(i), false);
    quarantine(path);
    return true;
}

bool cartridge_store::open(const cart_key & key, mapped_cartridge & out, bool verify, std::string & err) {
    if (!open_mapped(key, out, err)) {
        return false;
    }
    std::string why;
    bool ok = true;
    if (verify) {
        ok = verify_mapped(out, why);
    } else if (cfg_.require_fsb1) {
        ctx_blob_head bh;
        std::vector<ctx_blob_sec> bs;
        ok = out.blob(bh, bs, why) && ctx_blob_extent(bh, bs) <= out.size();
        if (!ok && why.empty()) why = "cartridge: blob extends past the payload";
    }
    if (!ok) {
        const int64_t created_ns = out.head().created_ns;
        const std::string path = path_for(key);
        out.reset();
        std::fprintf(stderr, "cartridge store: quarantine %s: %s\n", path.c_str(), why.c_str());
        err = why;
        quarantine_entry(key, created_ns, /*adjust_hit_to_miss=*/true);
        return false;
    }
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

bool cartridge_store_self_test(std::string & report) {
    int32_t    failed = 0;
    const auto line   = [&](const char * name, bool ok, const std::string & detail = "") {
        report += std::string("cartridge-store-test: ") + name + ": " + (ok ? "PASS" : "FAIL") +
                  (detail.empty() ? "" : " (" + detail + ")") + "\n";
        fputs(report.c_str(), stdout);
        fflush(stdout);
        report.clear();
        failed += ok ? 0 : 1;
    };

    const std::string dir = "/tmp/chinook-cart-self-test-" + std::to_string(::getpid());
    auto cleanup = [&]() {
        DIR * d = ::opendir(dir.c_str());
        if (d) {
            while (dirent * de = ::readdir(d)) {
                if (std::strcmp(de->d_name, ".") != 0 && std::strcmp(de->d_name, "..") != 0) {
                    ::unlink((dir + "/" + de->d_name).c_str());
                }
            }
            ::closedir(d);
            ::rmdir(dir.c_str());
        }
    };
    cleanup();

    auto make_blob = [](uint64_t seed, int64_t n_tok, const uint8_t fp[ctx_fp_bytes]) {
        std::vector<ctx_blob_sec> secs(1);
        const int64_t off = int64_t(ctx_blob_align(ctx_blob_table_bytes(1)));
        secs[0] = ctx_blob_sec{ctx_cls_state, 0, 0, 128, 128, off};
        std::vector<uint8_t> b(size_t(off + 128), 0);
        for (size_t i = size_t(off); i < b.size(); ++i) {
            b[i] = uint8_t((seed + i * 31) & 0xffu);
        }
        ctx_blob_head h;
        h.fmt         = int32_t(ctx_kv_fmt::resident_q8);
        h.cells       = 4096;
        h.n           = n_tok;
        h.key         = seed;
        h.tok_xxh64   = seed ^ 0xa5a5a5a5a5a5a5a5ull;
        h.state_bytes = 128;
        std::memcpy(h.engine_fp, fp, ctx_fp_bytes);
        ctx_blob_write(b.data(), h, secs);
        return b;
    };

    uint8_t fp[ctx_fp_bytes] = {};
    for (size_t i = 0; i < ctx_fp_bytes; ++i) fp[i] = uint8_t(0x40 + i);
    const uint64_t fp64 = ctx_fp_u64(fp);
    std::string err;

    // 1. exclusive_lock prevents second process/instance from opening same dir simultaneously, releases on close()
    {
        cartridge_store s1, s2;
        cartridge_store_cfg cfg;
        cfg.dir            = dir;
        cfg.quota_bytes    = 1 << 20;
        cfg.durable        = false;
        cfg.exclusive_lock = true;
        const bool ok1 = s1.init(cfg, err);
        std::string err2;
        const bool blocked = !s2.init(cfg, err2);
        s1.close();
        const bool ok2 = s2.init(cfg, err2);
        line("exclusive_lock blocks concurrent open and releases on close", ok1 && blocked && ok2,
             (ok1 && blocked && ok2) ? "" : err2);
    }

    // 1b. exclusive_lock refuses group/world-writable directory permissions
    if (::geteuid() != 0) {
        cartridge_store s_perm;
        cartridge_store_cfg cfg;
        cfg.dir            = dir;
        cfg.quota_bytes    = 1 << 20;
        cfg.durable        = false;
        cfg.exclusive_lock = true;
        (void)::chmod(dir.c_str(), 0777);
        std::string perr;
        const bool refused = !s_perm.init(cfg, perr);
        (void)::chmod(dir.c_str(), 0700);
        line("exclusive_lock refuses group/world-writable directory", refused, refused ? "" : "accepted 0777 dir");
    }

    // 2. split prepare_put / commit_put + split open_mapped / verify_mapped + reload across restart
    {
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir            = dir;
        cfg.quota_bytes    = 1 << 20;
        cfg.durable        = false;
        cfg.exclusive_lock = true;
        bool ok = s.init(cfg, err);
        const auto b1 = make_blob(0x1111, 1024, fp);
        const auto b2 = make_blob(0x2222, 2048, fp);
        const cart_key k1{fp64, 0x1111, 1024}, k2{fp64, 0x2222, 2048};
        cart_staged st1, st2;
        ok = ok && s.prepare_put(k1, b1.data(), int64_t(b1.size()), st1, err) && s.commit_put(st1, err);
        ok = ok && s.prepare_put(k2, b2.data(), int64_t(b2.size()), st2, err) && s.commit_put(st2, err);
        ok = ok && s.touch_key(k1);
        s.close();

        cartridge_store s_reloaded;
        ok = ok && s_reloaded.init(cfg, err) && s_reloaded.entries().size() == 2;
        mapped_cartridge m;
        ctx_blob_head bh;
        std::vector<ctx_blob_sec> bs;
        ok = ok && s_reloaded.open_mapped(k2, m, err) && s_reloaded.verify_mapped(m, err) && m.blob(bh, bs, err) &&
             std::memcmp(bh.engine_fp, fp, ctx_fp_bytes) == 0 && bh.tok_xxh64 == (0x2222ull ^ 0xa5a5a5a5a5a5a5a5ull);
        line("split put/open + reload preserves v2 fingerprint and tok_xxh64", ok, err);
    }

    // 3. corruption quarantined without touching concurrently replaced entry
    {
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir            = dir;
        cfg.quota_bytes    = 1 << 20;
        cfg.durable        = false;
        cfg.exclusive_lock = true;
        bool ok = s.init(cfg, err);
        const cart_key k1{fp64, 0x1111, 1024};
        mapped_cartridge m;
        ok = ok && s.open_mapped(k1, m, err);
        const int64_t old_created = m.head().created_ns;
        // corrupt file on disk and verify open() quarantines it
        const std::string p = s.path_for(k1);
        const int fd = ::open(p.c_str(), O_RDWR);
        uint8_t byte = 0;
        if (fd >= 0 && ::pread(fd, &byte, 1, cart_payload_off + 16) == 1) {
            byte ^= 0xff;
            (void)!::pwrite(fd, &byte, 1, cart_payload_off + 16);
        }
        if (fd >= 0) ::close(fd);
        // stale created_ns must not quarantine a different generation
        const bool wrong_gen = !s.quarantine_entry(k1, old_created + 1);
        mapped_cartridge m2;
        const bool rej = !s.open(k1, m2, true, err) && !s.contains(k1) && s.stats().n_quarantined >= 1;
        line("corruption quarantined; stale generation guard protects replacements", ok && wrong_gen && rej, err);
    }

    cleanup();
    report += std::string("cartridge-store-test: ") + (failed ? "FAIL " : "PASS ") + std::to_string(failed) +
              " failure(s)\n";
    return failed == 0;
}

}  // namespace fn::runtime
