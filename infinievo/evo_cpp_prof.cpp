// Userspace Async-Signal-Safe C++ SIGPROF + Large-Allocation Profiler (LD_PRELOAD)
// Zero root privileges (works with perf_event_paranoid=4), zero target source modifications.
// Controlled by environment variable EVO_CPP_PROF_OUT=<json_output_path>.
// Only activates when EVO_CPP_PROF_OUT is non-empty.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <cerrno>
#include <unistd.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include <algorithm>

namespace {

constexpr size_t kMaxSamples = 65536;
constexpr size_t kLargeAllocThreshold = 4 * 1024 * 1024; // 4 MiB

// Pure POD BSS globals (zero C++ dynamic constructors -> never overwritten after __attribute__((constructor)))
uintptr_t g_sample_pcs[kMaxSamples];
volatile size_t g_sample_count = 0;
volatile sig_atomic_t g_sample_active = 0;
char g_out_path[512] = {0};
char g_repo_prefix[512] = {0};
volatile sig_atomic_t g_enabled = 0;
volatile sig_atomic_t g_stop_sampler = 0;
pthread_t g_main_tid;
pthread_t g_sampler_tid;
int g_sampler_started = 0;

// Large allocation tracking (thread-safe, recursion-guarded; zero dladdr inside mmap hook)
struct AllocRec {
    size_t bytes = 0;
    size_t count = 0;
    size_t freed_bytes = 0;
};

struct StackKey {
    uintptr_t frames[6] = {0, 0, 0, 0, 0, 0};
    bool operator==(const StackKey& o) const { return std::memcmp(frames, o.frames, sizeof(frames)) == 0; }
};
struct StackKeyHash {
    size_t operator()(const StackKey& k) const {
        size_t h = 1469598103934665603ULL;
        for (int i = 0; i < 6; ++i) {
            h ^= static_cast<size_t>(k.frames[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

std::mutex g_alloc_mu;
std::unordered_map<StackKey, AllocRec, StackKeyHash> g_alloc_by_stack;
std::unordered_map<void*, std::pair<StackKey, size_t>> g_live_ptrs;
std::atomic<size_t> g_total_large_mmap_bytes{0};
std::atomic<size_t> g_total_large_munmap_bytes{0};
thread_local bool tl_in_hook = false;

using mmap_fn_t = void* (*)(void*, size_t, int, int, int, off_t);
using munmap_fn_t = int (*)(void*, size_t);
mmap_fn_t g_real_mmap = nullptr;
munmap_fn_t g_real_munmap = nullptr;

// Pure async-signal-safe SIGUSR2 handler: reads PC from ucontext only (no malloc, no locks, preserves errno)
void sigprof_handler(int /*sig*/, siginfo_t* /*si*/, void* uctx_void) {
    int saved_errno = errno;
    if (g_sample_active) {
        size_t idx = __atomic_fetch_add(&g_sample_count, 1, __ATOMIC_RELAXED);
        if (idx < kMaxSamples) {
            uintptr_t pc = 0;
#if defined(__x86_64__)
            auto* uc = reinterpret_cast<ucontext_t*>(uctx_void);
            pc = static_cast<uintptr_t>(uc->uc_mcontext.gregs[REG_RIP]);
#elif defined(__aarch64__)
            auto* uc = reinterpret_cast<ucontext_t*>(uctx_void);
            pc = static_cast<uintptr_t>(uc->uc_mcontext.pc);
#endif
            g_sample_pcs[idx] = pc;
        }
    }
    errno = saved_errno;
}

void* sampler_thread_fn(void*) {
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 2000000; // 2 ms (500 Hz)
    while (!g_stop_sampler) {
        nanosleep(&ts, nullptr);
        if (g_stop_sampler) break;
        pthread_kill(g_main_tid, SIGUSR2);
    }
    return nullptr;
}

std::string demangle(const char* name) {
    if (!name) return "(unknown)";
    int status = 0;
    char* dem = abi::__cxa_demangle(name, nullptr, nullptr, &status);
    std::string out = (status == 0 && dem) ? std::string(dem) : std::string(name);
    if (dem) std::free(dem);
    if (out.size() > 140) out = out.substr(0, 140) + "...";
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c < 0x20) out += ' ';
        else out += static_cast<char>(c);
    }
    return out;
}

const char* base_so(const char* path) {
    if (!path) return "(unknown)";
    const char* sl = std::strrchr(path, '/');
    return sl ? (sl + 1) : path;
}

bool is_target_so(const char* fname) {
    if (!fname || g_repo_prefix[0] == '\0') return false;
    return std::strncmp(fname, g_repo_prefix, std::strlen(g_repo_prefix)) == 0;
}

__attribute__((constructor))
void evo_prof_init() {
    g_real_mmap = reinterpret_cast<mmap_fn_t>(dlsym(RTLD_NEXT, "mmap"));
    g_real_munmap = reinterpret_cast<munmap_fn_t>(dlsym(RTLD_NEXT, "munmap"));

    const char* out = std::getenv("EVO_CPP_PROF_OUT");
    if (!out || out[0] == '\0') return;
    std::snprintf(g_out_path, sizeof(g_out_path), "%s", out);
    const char* repo = std::getenv("EVO_CPP_PROF_REPO");
    if (repo && repo[0] != '\0') {
        std::snprintf(g_repo_prefix, sizeof(g_repo_prefix), "%s", repo);
    }
    g_enabled = 1;
}

__attribute__((destructor))
void evo_prof_fini() {
    if (!g_enabled) return;
    g_enabled = 0;

    // mmap/munmap allocation attribution is active; PC sampling stays disabled (n_samp = 0) to keep zero runtime skew.
    size_t n_samp = 0;
    std::unordered_map<std::string, size_t> all_hits;
    std::unordered_map<std::string, size_t> target_hits;
    std::unordered_map<uintptr_t, std::pair<std::string, bool>> sym_cache;

    for (size_t i = 0; i < n_samp; ++i) {
        uintptr_t pc = g_sample_pcs[i];
        if (!pc) continue;
        auto itc = sym_cache.find(pc);
        if (itc == sym_cache.end()) {
            Dl_info info;
            std::memset(&info, 0, sizeof(info));
            std::string label;
            bool tgt = false;
            if (dladdr(reinterpret_cast<void*>(pc), &info) && info.dli_fname) {
                tgt = is_target_so(info.dli_fname);
                label = std::string(base_so(info.dli_fname)) + " :: " + demangle(info.dli_sname);
            } else {
                label = "(unmapped)";
            }
            itc = sym_cache.emplace(pc, std::make_pair(std::move(label), tgt)).first;
        }
        all_hits[itc->second.first] += 1;
        if (itc->second.second) {
            target_hits[itc->second.first] += 1;
        }
    }

    auto to_sorted = [](const std::unordered_map<std::string, size_t>& m, size_t limit) {
        std::vector<std::pair<std::string, size_t>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        if (v.size() > limit) v.resize(limit);
        return v;
    };

    auto top_all = to_sorted(all_hits, 15);
    auto top_tgt = to_sorted(target_hits, 20);

    // Resolve large mmap callers
    struct AllocSummary {
        std::string caller;
        size_t alloc_bytes;
        size_t retained_bytes;
        size_t count;
    };
    std::vector<AllocSummary> alloc_rows;
    std::unordered_map<std::string, AllocRec> alloc_by_sym;
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        for (const auto& kv : g_alloc_by_stack) {
            std::string lbl = "(unknown)";
            // Prefer first frame inside target .so, else first resolvable frame
            for (int i = 0; i < 6; ++i) {
                if (!kv.first.frames[i]) break;
                Dl_info info;
                std::memset(&info, 0, sizeof(info));
                if (dladdr(reinterpret_cast<void*>(kv.first.frames[i]), &info) && info.dli_fname) {
                    std::string cand = std::string(base_so(info.dli_fname)) + " :: " + demangle(info.dli_sname);
                    if (lbl == "(unknown)") lbl = cand;
                    if (is_target_so(info.dli_fname)) {
                        lbl = cand;
                        break;
                    }
                }
            }
            auto& agg = alloc_by_sym[lbl];
            agg.bytes += kv.second.bytes;
            agg.freed_bytes += kv.second.freed_bytes;
            agg.count += kv.second.count;
        }
    }
    for (const auto& kv : alloc_by_sym) {
        size_t ret = kv.second.bytes > kv.second.freed_bytes ? (kv.second.bytes - kv.second.freed_bytes) : 0;
        alloc_rows.push_back({kv.first, kv.second.bytes, ret, kv.second.count});
    }
    std::sort(alloc_rows.begin(), alloc_rows.end(), [](const auto& a, const auto& b) {
        return a.retained_bytes != b.retained_bytes ? a.retained_bytes > b.retained_bytes : a.alloc_bytes > b.alloc_bytes;
    });
    if (alloc_rows.size() > 12) alloc_rows.resize(12);

    FILE* fp = std::fopen(g_out_path, "w");
    if (!fp) return;
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"total_samples\": %zu,\n", n_samp);
    std::fprintf(fp, "  \"large_mmap_total_mib\": %.1f,\n", g_total_large_mmap_bytes.load() / (1024.0 * 1024.0));
    std::fprintf(fp, "  \"large_munmap_total_mib\": %.1f,\n", g_total_large_munmap_bytes.load() / (1024.0 * 1024.0));
    std::fprintf(fp, "  \"top_target_cpp\": [\n");
    for (size_t i = 0; i < top_tgt.size(); ++i) {
        double pct = n_samp ? (100.0 * top_tgt[i].second / n_samp) : 0.0;
        std::fprintf(fp, "    {\"symbol\": \"%s\", \"samples\": %zu, \"pct\": %.2f}%s\n",
                     json_escape(top_tgt[i].first).c_str(), top_tgt[i].second, pct,
                     (i + 1 < top_tgt.size() ? "," : ""));
    }
    std::fprintf(fp, "  ],\n");
    std::fprintf(fp, "  \"top_all_cpp\": [\n");
    for (size_t i = 0; i < top_all.size(); ++i) {
        double pct = n_samp ? (100.0 * top_all[i].second / n_samp) : 0.0;
        std::fprintf(fp, "    {\"symbol\": \"%s\", \"samples\": %zu, \"pct\": %.2f}%s\n",
                     json_escape(top_all[i].first).c_str(), top_all[i].second, pct,
                     (i + 1 < top_all.size() ? "," : ""));
    }
    std::fprintf(fp, "  ],\n");
    std::fprintf(fp, "  \"large_mmap_callers\": [\n");
    for (size_t i = 0; i < alloc_rows.size(); ++i) {
        std::fprintf(fp, "    {\"caller\": \"%s\", \"alloc_mib\": %.1f, \"retained_mib\": %.1f, \"count\": %zu}%s\n",
                     json_escape(alloc_rows[i].caller).c_str(),
                     alloc_rows[i].alloc_bytes / (1024.0 * 1024.0),
                     alloc_rows[i].retained_bytes / (1024.0 * 1024.0),
                     alloc_rows[i].count,
                     (i + 1 < alloc_rows.size() ? "," : ""));
    }
    std::fprintf(fp, "  ]\n}\n");
    std::fclose(fp);
}

} // namespace

extern "C" void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
    if (!g_real_mmap) g_real_mmap = reinterpret_cast<mmap_fn_t>(dlsym(RTLD_NEXT, "mmap"));
    void* res = g_real_mmap(addr, length, prot, flags, fd, offset);
    if (res != MAP_FAILED && length >= kLargeAllocThreshold && g_enabled && !tl_in_hook) {
        tl_in_hook = true;
        g_total_large_mmap_bytes.fetch_add(length, std::memory_order_relaxed);
        void* bt[8];
        int n = backtrace(bt, 8);
        StackKey sk;
        for (int i = 1; i < n && i <= 6; ++i) {
            sk.frames[i - 1] = reinterpret_cast<uintptr_t>(bt[i]);
        }
        {
            std::lock_guard<std::mutex> lk(g_alloc_mu);
            auto& rec = g_alloc_by_stack[sk];
            rec.bytes += length;
            rec.count += 1;
            g_live_ptrs[res] = {sk, length};
        }
        tl_in_hook = false;
    }
    return res;
}

extern "C" int munmap(void* addr, size_t length) {
    if (!g_real_munmap) g_real_munmap = reinterpret_cast<munmap_fn_t>(dlsym(RTLD_NEXT, "munmap"));
    int rc = g_real_munmap(addr, length);
    if (rc == 0 && length >= kLargeAllocThreshold && g_enabled && !tl_in_hook) {
        tl_in_hook = true;
        g_total_large_munmap_bytes.fetch_add(length, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(g_alloc_mu);
            auto it = g_live_ptrs.find(addr);
            if (it != g_live_ptrs.end()) {
                g_alloc_by_stack[it->second.first].freed_bytes += it->second.second;
                g_live_ptrs.erase(it);
            }
        }
        tl_in_hook = false;
    }
    return rc;
}
