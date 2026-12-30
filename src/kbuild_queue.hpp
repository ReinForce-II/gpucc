#pragma once

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <memory>

// Included by main.cu after the normal client protocol. A Kbuild request is
// one already-preprocessed TU; only the client (in the originating make job)
// assembles and commits the output. Ordinary daemon requests are barriers.
namespace {
constexpr uint32_t DCMD_KBUILD = 3;
using Clock = std::chrono::steady_clock;

struct Request {
    int fd = -1;
    uint32_t cmd = 0;
    std::string cwd;
    std::vector<std::pair<std::string, std::string>> env;
    std::vector<std::string> args;
    size_t bytes = 0;
    Clock::time_point received;

    ~Request() { if (fd >= 0) ::close(fd); }

    bool receive() {
        uint32_t magic, n;
        if (!read_u32_fd(fd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(fd, cmd)) return false;
        if (cmd == DCMD_STOP) return true;
        if ((cmd != DCMD_COMPILE && cmd != DCMD_KBUILD) || !read_str_fd(fd, cwd) ||
            !read_u32_fd(fd, n) || n > 64) return false;
        env.resize(n);
        for (auto& kv : env)
            if (!read_str_fd(fd, kv.first) || !read_str_fd(fd, kv.second)) return false;
        if (!read_u32_fd(fd, n) || !n || n > (1u << 20)) return false;
        args.resize(n);
        for (auto& arg : args) if (!read_str_fd(fd, arg)) return false;
        received = Clock::now();
        return true;
    }

    void reply(int status, const std::string& out, const std::string& err) const {
        // Same little-endian framing as the normal client; do not copy an
        // entire assembly file into a second response buffer.
        uint32_t hdr[] = {uint32_t(status), uint32_t(out.size())};
        uint32_t n = uint32_t(err.size());
        if (write_all_fd(fd, hdr, sizeof(hdr)) && write_all_fd(fd, out.data(), out.size()) &&
            write_all_fd(fd, &n, sizeof(n))) write_all_fd(fd, err.data(), err.size());
    }

    // Only the last two arguments (object, private .i) may differ. In
    // particular don't combine -O0, PIC or mitigation overrides with -O2.
    bool compatible(const Request& other) const {
        return other.cmd == DCMD_KBUILD && cwd == other.cwd && env == other.env &&
               args.size() == other.args.size() &&
               std::equal(args.begin(), args.end() - 2, other.args.begin());
    }

    bool input_size() {
        size_t n = args.size();
        struct stat st;
        if (n < 6 || args[n-4] != "-c" || args[n-3] != "-o" ||
            !has_suffix(args.back(), ".i") || args.back()[0] != '/' ||
            ::stat(args.back().c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size >= (1<<30)-4096) {
            reply(1, {}, "gpucc: invalid Kbuild input: " + args.back() + "\n");
            return false;
        }
        bytes = size_t(st.st_size) + 2;
        return true;
    }
};

using Job = std::unique_ptr<Request>;
using Wave = std::vector<Job>;

class Inbox {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Job> queue;
    bool closed = false;
    static constexpr size_t limit = 16;
public:
    void receive(int srv) {
        for (;;) {
            auto job = std::make_unique<Request>();
            job->fd = ::accept4(srv, nullptr, nullptr, SOCK_CLOEXEC);
            if (job->fd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            // Bound the lifetime of an incomplete local IPC frame. No
            // timeout is applied to compilation or to a waiting client.
            timeval tv{5, 0};
            ::setsockopt(job->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            if (!job->receive() || (job->cmd == DCMD_KBUILD && !job->input_size())) continue;
            bool stop = job->cmd == DCMD_STOP;
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait(lock, [&] { return queue.size() < 64; });
            queue.push_back(std::move(job));
            changed.notify_all();
            if (stop) break;
        }
        std::lock_guard<std::mutex> lock(mutex);
        closed = true;
        changed.notify_all();
    }

    Wave take(size_t capacity) {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return closed || !queue.empty(); });
        Wave wave;
        if (queue.empty()) return wave;
        auto& first = *queue.front();
        wave.push_back(std::move(queue.front()));
        queue.pop_front();
        if (first.cmd == DCMD_KBUILD) {
            size_t bytes = first.bytes;
            // A lone incremental build pays no batching latency. Under
            // load take the backlog plus at most 2 ms from first arrival.
            auto deadline = first.received + std::chrono::milliseconds(2);
            while (wave.size() < limit) {
                auto it = queue.begin();
                while (it != queue.end() && (*it)->cmd == DCMD_KBUILD) {
                    if (!first.compatible(**it)) { ++it; continue; }
                    if (bytes + (*it)->bytes > capacity) break;
                    bytes += (*it)->bytes;
                    wave.push_back(std::move(*it));
                    it = queue.erase(it);
                    if (wave.size() == limit) break;
                }
                if (it != queue.end() || closed || wave.size() == 1 || wave.size() == limit ||
                    changed.wait_until(lock, deadline) == std::cv_status::timeout) break;
            }
        }
        changed.notify_all();
        return wave;
    }
};

// At most two generations coexist. The GPU owner never mutates cwd or the
// process environment on a writer's behalf. Writers only read owned data.
class GasReplies {
    std::vector<std::thread> workers;
public:
    void drain() {
        for (auto& worker : workers) worker.join();
        workers.clear();
    }
    void start(Wave jobs, std::function<bool(uint32_t, std::string&)> emit, std::string log) {
        drain();
        auto data = std::make_shared<Wave>(std::move(jobs));
        auto next = std::make_shared<std::atomic<unsigned>>(0u);
        for (size_t k = 0; k < std::min<size_t>(data->size(), 4); ++k) {
            workers.emplace_back([data, next, emit, log] {
                for (;;) {
                    unsigned i = next->fetch_add(1);
                    if (i >= data->size()) break;
                    auto job = std::move((*data)[i]);
                    std::string text;
                    if (emit(i, text)) job->reply(0, text, i == 0 ? log : std::string());
                    else job->reply(1, {}, text + ": " + job->args.back() + "\n");
                }
            });
        }
    }
};

// gcc -E -P still emits #pragma (including expansions of _Pragma).
// Match the native preprocessor: only pack is input to the declaration
// parser. Turn other pragma lines into comments *before* the lexical DFA
// chooses chunk boundaries. Never touch hashes in strings or change offsets.
static void normalize_pragmas(char* begin, char* end) {
    for (char* pos = begin; pos < end;) {
        auto* hash = static_cast<char*>(memchr(pos, '#', end - pos));
        if (!hash) break;
        pos = hash + 1;
        auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\f' || c == '\v'; };
        char* left = hash;
        while (left > begin && blank(left[-1])) --left;
        if (left != begin && left[-1] != '\n') continue;
        while (pos < end && blank(*pos)) ++pos;
        if (end - pos < 7 || memcmp(pos, "pragma", 6) ||
            (!blank(pos[6]) && pos[6] != '\n' && pos[6] != '\r')) continue;
        pos += 6;
        while (pos < end && blank(*pos)) ++pos;
        if (end - pos >= 5 && !memcmp(pos, "pack", 4) &&
            (blank(pos[4]) || pos[4] == '(' || pos[4] == '\n' || pos[4] == '\r')) continue;
        hash[0] = hash[1] = '/';
    }
}

static bool prepare_inputs(Wave& jobs, char* input, std::vector<TuDesc>& tus, uint32_t& used) {
    used = 0;
    auto end = std::remove_if(jobs.begin(), jobs.end(), [&](const Job& job) {
        const auto& name = job->args.back();
        int fd = ::open(name.c_str(), O_RDONLY | O_CLOEXEC);
        uint32_t size = uint32_t(job->bytes - 2);
        char* dst = input + used;
        bool ok = fd >= 0 && read_all_fd(fd, dst, size) && !memchr(dst, 0, size);
        if (fd >= 0) ::close(fd);
        if (!ok) {
            job->reply(1, {}, "gpucc: cannot read preprocessed source: " + name + "\n");
            return true;
        }
        if (!size || dst[size-1] != '\n') dst[size++] = '\n';
        normalize_pragmas(dst, dst + size);
        dst[size] = 0;
        TuDesc td{};
        td.tu_id = uint32_t(tus.size());
        td.vfs_file_id = int32_t(td.tu_id);
        td.pp_off = used;
        td.pp_len = size;
        tus.push_back(td);
        used += size + 1;
        return false;
    });
    jobs.erase(end, jobs.end());
    return !jobs.empty();
}

static void run_kbuild(Wave& jobs, const CliOpts& opt, DaemonState& daemon,
                       CompiledObjResult& result, unsigned slot, FILE* stats) {
    auto start = Clock::now();
    // The preprocessed input reuses the daemon's idle ELF staging slab.
    // If a single TU exceeds it, use an exact allocation for this job.
    size_t capacity = jobs.front()->bytes;
    char* input = reinterpret_cast<char*>(daemon.h_pinned[slot]);
    std::unique_ptr<char[]> extra;
    if (capacity > daemon.h_pinned_cap) {
        extra.reset(new char[capacity]);
        input = extra.get();
    }
    std::vector<TuDesc> tus;
    tus.reserve(jobs.size());
    uint32_t used;
    if (!prepare_inputs(jobs, input, tus, used)) return;
    unsigned count = uint32_t(jobs.size());
    TuDesc* device = daemon.ensure_d_tus(count);
    CUDA_CHECK(cudaMemcpy(device, tus.data(), count * sizeof(TuDesc), cudaMemcpyHostToDevice));
    CompileProfile prof{};
    auto loaded = Clock::now();
    gpu_run_preprocessed(input, used, device, count, daemon.ts, prof);
    gpu_run_backend_arch_d(daemon.ts, device, count, prof, result, opt.compile_flags,
                           nullptr, nullptr, extra ? nullptr : input);
    if (stats) {
        auto ms = [](auto t) { return std::chrono::duration<double, std::milli>(t).count(); };
        fprintf(stats, "%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", count, used,
            ms(start - jobs.front()->received), ms(loaded - start),
            prof.gpu_lex_dfa_ms + prof.gpu_lex_tok_ms + prof.gpu_struct_idx_ms,
            prof.gpu_decl_pass_ms, prof.gpu_func_parse_ir_ms, prof.gpu_ir_opt_regalloc_ms,
            prof.d2h_ms, ms(Clock::now() - start));
        fflush(stats);
    }
}
} // namespace
