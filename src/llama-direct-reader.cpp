#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include "llama-direct-reader.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <malloc.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <sys/types.h>
#    include <unistd.h>
#endif

namespace {

std::string str_format(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

bool   is_pow2(size_t x)              { return x != 0 && (x & (x - 1)) == 0; }
size_t align_down(size_t x, size_t a) { return x & ~(a - 1); }
size_t align_up(size_t x, size_t a)   { return (x + a - 1) & ~(a - 1); }

void * alloc_aligned(size_t size, size_t align) {
#if defined(_WIN32)
    return _aligned_malloc(size, align);
#else
    void * p = nullptr;
    return posix_memalign(&p, align, size) == 0 ? p : nullptr;
#endif
}

void free_aligned(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#if defined(_WIN32)
std::string win_error(DWORD err) {
    LPSTR buf = nullptr;
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR) &buf, 0, nullptr);
    std::string s = n ? std::string(buf, n) : str_format("Win32 error %lu", (unsigned long) err);
    if (buf) {
        LocalFree(buf);
    }
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    return s;
}

std::wstring utf8_to_wide(const char * s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, &w[0], n);
    w.resize((size_t) n - 1);
    return w;
}
#endif

struct span {
    size_t off;
    size_t len;
};

struct piece {
    size_t off;
    size_t len;
    char * direct; // non-null: aligned read straight into the destination (zero-copy)
};

} // namespace

struct llama_direct_reader::impl {
    std::string         path;
    params              prm;
    size_t              file_size = 0;
    size_t              align     = 4096;
    bool                direct    = false;
    std::vector<void *> staging; // one buffer per worker
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif

    impl(const char * p, const params & pr) : path(p), prm(pr) {
        if (prm.chunk_size == 0 || prm.queue_depth < 1) {
            throw std::invalid_argument("llama_direct_reader: chunk_size and queue_depth must be positive");
        }
        open_file();
        prm.chunk_size = align_up(prm.chunk_size, align);
        prm.direct_chunk = align_up(std::max(prm.direct_chunk, prm.chunk_size), align);
        try {
            for (int i = 0; i < prm.queue_depth; ++i) {
                void * b = alloc_aligned(prm.chunk_size, align);
                if (!b) {
                    throw std::bad_alloc();
                }
                staging.push_back(b);
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~impl() { release(); }

    void release() {
        for (void * b : staging) {
            free_aligned(b);
        }
        staging.clear();
#if defined(_WIN32)
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
#else
        if (fd != -1) {
            ::close(fd);
            fd = -1;
        }
#endif
    }

#if defined(_WIN32)
    void open_file() {
        const std::wstring wpath = utf8_to_wide(path.c_str());
        const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        h = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        direct = h != INVALID_HANDLE_VALUE;
        if (!direct) {
            h = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        }
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(str_format("failed to open %s: %s", path.c_str(), win_error(GetLastError()).c_str()));
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(h, &sz)) {
            const DWORD err = GetLastError();
            release();
            throw std::runtime_error(str_format("failed to get the size of %s: %s", path.c_str(), win_error(err).c_str()));
        }
        file_size = (size_t) sz.QuadPart;
#if _WIN32_WINNT >= 0x0602
        FILE_STORAGE_INFO si{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof(si))) {
            const size_t a = std::max<size_t>({ (size_t) si.LogicalBytesPerSector,
                                                (size_t) si.PhysicalBytesPerSectorForAtomicity,
                                                (size_t) si.PhysicalBytesPerSectorForPerformance,
                                                (size_t) si.FileSystemEffectivePhysicalBytesPerSectorForAtomicity });
            if (is_pow2(a) && a > align) {
                align = a;
            }
        }
#endif
    }

    // positional read; returns bytes read (short only at end of file)
    size_t read_at(void * buf, size_t len, size_t off, HANDLE ev) const {
        OVERLAPPED ov{};
        ov.Offset     = (DWORD) ((unsigned long long) off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD) ((unsigned long long) off >> 32);
        ov.hEvent     = ev;
        if (!ReadFile(h, buf, (DWORD) len, nullptr, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                return 0;
            }
            if (err != ERROR_IO_PENDING) {
                throw std::runtime_error(str_format("read of %zu bytes at offset %zu failed: %s", len, off, win_error(err).c_str()));
            }
        }
        DWORD got = 0;
        if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
            const DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                return 0;
            }
            throw std::runtime_error(str_format("read of %zu bytes at offset %zu failed: %s", len, off, win_error(err).c_str()));
        }
        return got;
    }
#else
    void open_file() {
        int flags = O_RDONLY;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
#if defined(__linux__) && defined(O_DIRECT)
        fd = ::open(path.c_str(), flags | O_DIRECT);
        direct = fd != -1;
#endif
        if (fd == -1) {
            fd = ::open(path.c_str(), flags);
            if (fd == -1) {
                throw std::runtime_error(str_format("failed to open %s: %s", path.c_str(), strerror(errno)));
            }
#if defined(__APPLE__)
            direct = fcntl(fd, F_NOCACHE, 1) != -1;
#endif
        }
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            const int err = errno;
            release();
            throw std::runtime_error(str_format("fstat failed for %s: %s", path.c_str(), strerror(err)));
        }
        file_size = (size_t) st.st_size;
        if (st.st_blksize > 0 && is_pow2((size_t) st.st_blksize) && (size_t) st.st_blksize > align && st.st_blksize <= 65536) {
            align = (size_t) st.st_blksize;
        }
#if defined(__linux__) && defined(O_DIRECT)
        // some file systems accept O_DIRECT in open() but reject the reads
        if (direct && file_size > 0) {
            void * probe = alloc_aligned(align, align);
            const ssize_t r = probe ? ::pread(fd, probe, align, 0) : -1;
            const int err = errno;
            free_aligned(probe);
            if (r < 0 && err == EINVAL) {
                ::close(fd);
                fd = ::open(path.c_str(), flags);
                direct = false;
                if (fd == -1) {
                    throw std::runtime_error(str_format("failed to reopen %s: %s", path.c_str(), strerror(errno)));
                }
            }
        }
#endif
    }

    // positional read; returns bytes read (short only at end of file)
    size_t read_at(void * buf, size_t len, size_t off) const {
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd, (char *) buf + done, len - done, (off_t) (off + done));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(str_format("read of %zu bytes at offset %zu failed: %s", len, off, strerror(errno)));
            }
            if (r == 0) {
                break;
            }
            done += (size_t) r;
            if ((done & (align - 1)) != 0) {
                break; // short read: end of file
            }
        }
        return done;
    }
#endif

    size_t read(const llama_dio_request * reqs, size_t n) {
        // Split each request: when dst and the file offset have the same alignment, the aligned middle is read
        // straight into dst; the unaligned head/tail (and all other requests) go through the staging buffers.
        std::vector<llama_dio_request> bounce;
        bounce.reserve(2 * n + 1); // no reallocation below: 'order' points into this vector
        std::vector<piece> pieces;
        for (size_t i = 0; i < n; ++i) {
            const llama_dio_request & r = reqs[i];
            if (r.size == 0) {
                continue;
            }
            if (r.offset > file_size || r.size > file_size - r.offset) {
                throw std::runtime_error(str_format("read of %zu bytes at offset %zu is outside %s (%zu bytes)",
                                                    r.size, r.offset, path.c_str(), file_size));
            }
            if (r.dst == nullptr) {
                throw std::invalid_argument("llama_direct_reader: null destination");
            }
            const size_t end   = r.offset + r.size;
            const size_t mid_b = align_up(r.offset, align);
            const size_t mid_e = align_down(end, align);
            const bool   co_aligned = (((uintptr_t) r.dst - (uintptr_t) r.offset) & (uintptr_t) (align - 1)) == 0;
            if (co_aligned && mid_e > mid_b) {
                if (mid_b > r.offset) {
                    bounce.push_back({ r.offset, mid_b - r.offset, r.dst });
                }
                for (size_t o = mid_b; o < mid_e; o += prm.direct_chunk) {
                    pieces.push_back({ o, std::min(prm.direct_chunk, mid_e - o), (char *) r.dst + (o - r.offset) });
                }
                if (end > mid_e) {
                    bounce.push_back({ mid_e, end - mid_e, (char *) r.dst + (mid_e - r.offset) });
                }
            } else {
                bounce.push_back(r);
            }
        }

        std::vector<const llama_dio_request *> order;
        order.reserve(bounce.size());
        for (const auto & r : bounce) {
            order.push_back(&r);
        }
        std::sort(order.begin(), order.end(), [](const llama_dio_request * x, const llama_dio_request * y) {
            return x->offset < y->offset;
        });

        // merge staged requests into aligned spans, then cut the spans into chunk-sized reads
        std::vector<span> spans;
        for (const auto * r : order) {
            const size_t b = align_down(r->offset, align);
            const size_t e = align_up(r->offset + r->size, align);
            if (!spans.empty() && b <= spans.back().off + spans.back().len + prm.merge_gap) {
                spans.back().len = std::max(spans.back().off + spans.back().len, e) - spans.back().off;
            } else {
                spans.push_back({ b, e - b });
            }
        }
        for (const auto & s : spans) {
            for (size_t o = 0; o < s.len; o += prm.chunk_size) {
                pieces.push_back({ s.off + o, std::min(prm.chunk_size, s.len - o), nullptr });
            }
        }
        if (pieces.empty()) {
            return 0;
        }
        std::sort(pieces.begin(), pieces.end(), [](const piece & x, const piece & y) { return x.off < y.off; });

        std::atomic<size_t> next{0};
        std::atomic<size_t> total{0};
        std::atomic<bool>   failed{false};
        std::mutex          err_mutex;
        std::string         err_msg;

        auto worker = [&](size_t w) {
            char * buf = (char *) staging[w];
#if defined(_WIN32)
            HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
#endif
            try {
#if defined(_WIN32)
                if (!ev) {
                    throw std::runtime_error("CreateEvent failed: " + win_error(GetLastError()));
                }
#endif
                size_t lo = 0; // this worker's pieces come in increasing offset order
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const size_t i = next.fetch_add(1);
                    if (i >= pieces.size()) {
                        break;
                    }
                    const piece & pc = pieces[i];
                    char * target = pc.direct ? pc.direct : buf;
#if defined(_WIN32)
                    const size_t got = read_at(target, pc.len, pc.off, ev);
#else
                    const size_t got = read_at(target, pc.len, pc.off);
#endif
                    total.fetch_add(got);
                    if (pc.direct) {
                        if (got != pc.len) {
                            throw std::runtime_error(str_format("short read at offset %zu in %s", pc.off, path.c_str()));
                        }
                        continue;
                    }
                    const size_t valid_end = pc.off + got;
                    const size_t pc_end    = pc.off + pc.len;
                    while (lo < order.size() && order[lo]->offset + order[lo]->size <= pc.off) {
                        ++lo;
                    }
                    for (size_t k = lo; k < order.size() && order[k]->offset < pc_end; ++k) {
                        const llama_dio_request * r = order[k];
                        const size_t a = std::max(r->offset, pc.off);
                        const size_t b = std::min(r->offset + r->size, pc_end);
                        if (a >= b) {
                            continue;
                        }
                        if (b > valid_end) {
                            throw std::runtime_error(str_format("short read at offset %zu in %s", a, path.c_str()));
                        }
                        memcpy((char *) r->dst + (a - r->offset), buf + (a - pc.off), b - a);
                    }
                }
            } catch (const std::exception & e) {
                std::lock_guard<std::mutex> lock(err_mutex);
                if (err_msg.empty()) {
                    err_msg = e.what();
                }
                failed = true;
            }
#if defined(_WIN32)
            if (ev) {
                CloseHandle(ev);
            }
#endif
        };

        const size_t n_workers = std::min(staging.size(), pieces.size());
        std::vector<std::thread> threads;
        threads.reserve(n_workers > 0 ? n_workers - 1 : 0);
        for (size_t w = 1; w < n_workers; ++w) {
            try {
                threads.emplace_back(worker, w);
            } catch (...) {
                break; // fewer workers is still correct, just slower
            }
        }
        worker(0);
        for (auto & t : threads) {
            t.join();
        }

        if (!err_msg.empty()) {
            throw std::runtime_error(err_msg);
        }
        return total.load();
    }
};

llama_direct_reader::llama_direct_reader(const char * path, const params & prm) : pimpl(std::make_unique<impl>(path, prm)) {}
llama_direct_reader::llama_direct_reader(const char * path) : llama_direct_reader(path, params{}) {}
llama_direct_reader::~llama_direct_reader() = default;

bool   llama_direct_reader::is_direct() const { return pimpl->direct; }
size_t llama_direct_reader::alignment() const { return pimpl->align; }
size_t llama_direct_reader::size()      const { return pimpl->file_size; }

size_t llama_direct_reader::read(const llama_dio_request * reqs, size_t n) { return pimpl->read(reqs, n); }