#pragma once

// llama_direct_reader: reads byte ranges of one model file with uncached I/O
// (Windows: FILE_FLAG_NO_BUFFERING + overlapped reads, Linux: O_DIRECT + pread, macOS: F_NOCACHE + pread),
// queue_depth reads of chunk_size bytes in flight, through sector-aligned staging buffers.
// Requests may have any offset, size and destination alignment; they are sorted and merged internally.
// If uncached I/O is not available it falls back to buffered positional reads (is_direct() == false).
// Not thread-safe: one read() at a time per instance.

#include <cstddef>
#include <memory>

struct llama_dio_request {
    size_t offset; // byte offset in the file
    size_t size;   // number of bytes
    void * dst;    // where to copy them (any alignment)
};

class llama_direct_reader {
public:
    struct params {
        size_t chunk_size  = 1024 * 1024; // bytes per read (rounded up to the alignment)
        int    queue_depth = 4;           // reads in flight
        size_t merge_gap   = 256 * 1024;  // read through gaps up to this size instead of splitting
        size_t direct_chunk = 64 * 1024 * 1024; // max bytes per zero-copy read into the destination (the OS splits it further)
    };

    llama_direct_reader(const char * path, const params & prm);
    explicit llama_direct_reader(const char * path);
    ~llama_direct_reader();

    llama_direct_reader(const llama_direct_reader &) = delete;
    llama_direct_reader & operator=(const llama_direct_reader &) = delete;

    bool   is_direct() const; // true if the OS page cache is bypassed
    size_t alignment() const; // offset/length/buffer alignment used for every read
    size_t size()      const; // file size in bytes

    // reads all requests; returns bytes read from storage (includes alignment padding and merged gaps)
    // throws std::runtime_error on I/O errors or ranges outside the file
    size_t read(const llama_dio_request * reqs, size_t n);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};