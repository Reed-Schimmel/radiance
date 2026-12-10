/* selftest_util.h -- shared helpers for libr4d/r4d_selftest.cpp and libr3d/r3d_selftest.cpp.
 *
 * Factors the harness machinery duplicated across the plugin selftests:
 *   - deterministic PRNGs (splitmix64, LCG32, xorshift64);
 *   - RadTensor / RadParam constructors;
 *   - canonical weight Planes + stored() / restores() layout round-trip helpers;
 *   - relative L2 error statistics;
 *   - RAII HIP device buffer / scope wrappers (StDevBuf, StDevScope) and st_launch();
 *   - MoeIqrShape, the shared base shapes, and st_moe_iqr_case();
 *   - posix_spawn child-process isolation helpers.
 */
#ifndef RAD_TESTS_SELFTEST_UTIL_H
#define RAD_TESTS_SELFTEST_UTIL_H

#include "rad_abi.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#ifdef RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#ifdef __noinline__
#undef __noinline__
#endif
#endif

/* posix_spawn's environment; declared here rather than relying on unistd.h's _GNU_SOURCE guard. */
extern char** environ;

/* ------------------------------------------------------------------ deterministic PRNGs */

struct StSplitMix64 {
    uint64_t z;
    explicit StSplitMix64(uint64_t seed) : z(seed) {}
    uint64_t operator()() {
        z += 0x9E3779B97F4A7C15ull;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    float next_f32_sym(float scale = 1.0f) {
        return ((float)(((*this)() >> 40) & 0xffffffu) / 8388608.0f - 1.0f) * scale;
    }
    uint16_t next_bf16(float scale = 1.0f) { return rad_f32_to_bf16(next_f32_sym(scale)); }
};

inline void st_fill_rand_bf16(std::vector<uint16_t>& v, StSplitMix64& rng, float scale = 1.0f) {
    for (uint16_t& x : v) x = rng.next_bf16(scale);
}

inline void st_fill_rand_f32(std::vector<float>& v, StSplitMix64& rng, float scale = 1.0f) {
    for (float& x : v) x = rng.next_f32_sym(scale);
}

inline void st_fill_rand_i8(std::vector<int8_t>& v, StSplitMix64& rng) {
    for (int8_t& x : v) x = (int8_t)((int)(rng() % 255) - 127);
}

struct StLcg32 {
    uint32_t s;
    explicit StLcg32(uint32_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 1664525u + 1013904223u;
        return s;
    }
    uint32_t next_hi24() { return next_u32() >> 8; }
    uint32_t next_u16() { return (next_u32() >> 8) & 0xffffu; }
    uint32_t next_u8() { return (next_u32() >> 8) & 0xffu; }
    float next_sym(float span = 1.0f) {
        return ((float)(next_u32() >> 8) / 16777216.0f * 2.0f - 1.0f) * span;
    }
    float next_u16_sym(float scale = 1.0f) {
        return (((next_u32() >> 8) & 0xffffu) / 65536.0f - 0.5f) * scale;
    }
    uint16_t next_bf16(float scale = 1.0f) { return rad_f32_to_bf16(next_u16_sym(scale)); }
};

struct StXorShift32 {
    uint32_t s;
    explicit StXorShift32(uint32_t seed) : s(seed) {}
    uint32_t operator()() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

struct StXorShift64 {
    uint64_t s;
    explicit StXorShift64(uint64_t seed) : s(seed) {}
    uint64_t operator()() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

/* ------------------------------------------------------------------ tensor & param helpers */

inline RadTensor st_tensor(void* d, uint32_t dt, const std::vector<int64_t>& shape) {
    RadTensor t;
    std::memset(&t, 0, sizeof(t));
    t.data = d;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.stride[i] = acc;
        acc *= shape[(size_t)i];
    }
    return t;
}

inline void st_absent(RadTensor& t) {
    t.data = nullptr;
    t.rank = 0;
}

inline RadParam st_pi(const char* k, long long v) {
    RadParam p;
    std::memset(&p, 0, sizeof(p));
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

inline RadParam st_ps(const char* k, const char* v) {
    RadParam p;
    std::memset(&p, 0, sizeof(p));
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

inline RadParam st_pf(const char* k, double v) {
    RadParam p;
    std::memset(&p, 0, sizeof(p));
    p.key = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

/* ------------------------------------------------------------------ weight planes & layout */

struct Planes {
    RadEncoding enc{};
    std::vector<std::vector<uint8_t>> data;   /* one per plane of `enc` */
    std::vector<int64_t> rows, cols;          /* each plane's extents, in its own elements */

    int find(const char* role) const { return rad_enc_find(&enc, role); }
    RadTensor t(int i) const {
        RadTensor x;
        std::memset(&x, 0, sizeof(x));
        x.data = const_cast<uint8_t*>(data[(size_t)i].data());
        x.dtype = enc.plane[i].dtype;
        x.rank = 2;
        x.shape[0] = rows[(size_t)i];
        x.shape[1] = cols[(size_t)i];
        rad_tensor_pack(&x);
        return x;
    }
    int64_t row_bytes(int i) const {
        return rad_enc_row_bytes(enc.plane[i].dtype, cols[(size_t)i]);
    }
    /* Size every plane for a [n, k] weight, zeroed. */
    void size(int64_t n, int64_t k) {
        data.assign((size_t)enc.n_planes, {});
        rows.assign((size_t)enc.n_planes, 0);
        cols.assign((size_t)enc.n_planes, 0);
        for (int i = 0; i < enc.n_planes; ++i) {
            rad_enc_plane_dims(&enc.plane[i], n, k, &rows[(size_t)i], &cols[(size_t)i]);
            data[(size_t)i].assign((size_t)(rows[(size_t)i] * row_bytes(i)), 0);
        }
    }
};

inline int stored(const RadKernelInfo* r, const std::vector<RadParam>& lp, int operand,
                  const Planes& p, std::initializer_list<const char*> roles,
                  std::vector<uint8_t>* out, RadLayout* lay = nullptr) {
    int sel[RAD_ENC_MAX_PLANES];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    int n = 0;
    for (const char* role : roles) {
        if (n >= RAD_ENC_MAX_PLANES) return RAD_E_INVAL;
        sel[n] = p.find(role);
        if (sel[n] < 0) return RAD_E_SHAPE;
        pt[n] = p.t(sel[n]);
        ++n;
    }
    RadLayout L;
    std::memset(&L, 0, sizeof(L));
    const int rc = r->layout ? r->layout(lp.data(), (int)lp.size(), operand, &p.enc, sel, pt, n, &L)
                             : RAD_E_UNSUPPORTED;
    if (lay) *lay = L;
    if (rc == RAD_E_UNSUPPORTED) {
        if (n != 1) return RAD_E_SHAPE;
        *out = p.data[(size_t)sel[0]];
        return RAD_E_UNSUPPORTED;
    }
    if (rc != RAD_OK) return rc;
    if (!r->relayout || L.bytes <= 0) return RAD_E_STATE;
    out->assign((size_t)L.bytes, 0);
    return r->relayout(lp.data(), (int)lp.size(), operand, &p.enc, sel, pt, n, out->data(),
                       L.bytes);
}

/* The row's inverse of `stored`, which must give back exactly the planes it was handed. `why`
 * says what differed, or that the row has no inverse. */
inline bool restores(const RadKernelInfo* r, const std::vector<RadParam>& lp, int operand,
                     const Planes& p, std::initializer_list<const char*> roles,
                     const std::vector<uint8_t>& bytes, std::string* why) {
    if (!r->unrelayout) { *why = "the row publishes no inverse"; return false; }
    int sel[RAD_ENC_MAX_PLANES];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    std::vector<std::vector<uint8_t>> back;
    int n = 0;
    for (const char* role : roles) {
        if (n >= RAD_ENC_MAX_PLANES) return false;
        sel[n] = p.find(role);
        if (sel[n] < 0) { *why = std::string("no plane '") + role + "'"; return false; }
        back.emplace_back(p.data[(size_t)sel[n]].size(), 0xA5);
        ++n;
    }
    for (int i = 0; i < n; ++i) {
        pt[i] = p.t(sel[i]);
        pt[i].data = back[(size_t)i].data();
    }
    const int rc = r->unrelayout(lp.data(), (int)lp.size(), operand, &p.enc, sel, bytes.data(),
                                 (int64_t)bytes.size(), pt, n);
    if (rc != RAD_OK) { *why = "unrelayout rc=" + std::to_string(rc); return false; }
    for (int i = 0; i < n; ++i)
        if (back[(size_t)i] != p.data[(size_t)sel[i]]) {
            *why = std::string("plane '") + p.enc.plane[sel[i]].role + "' differs";
            return false;
        }
    return true;
}

/* ------------------------------------------------------------------ error-comparison helpers */

struct StL2Stats {
    double rel = 0.0;
    double max_abs = 0.0;
    double worst_zero = 0.0;
};

inline StL2Stats st_l2_rel_bf16(const std::vector<double>& ref, const std::vector<uint16_t>& y) {
    double num = 0.0, den = 0.0;
    StL2Stats s;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double v = rad_bf16_to_f32(y[i]);
        const double d = std::fabs(v - ref[i]);
        num += (v - ref[i]) * (v - ref[i]);
        den += ref[i] * ref[i];
        if (d > s.max_abs) s.max_abs = d;
        if (ref[i] == 0.0 && std::fabs(v) > s.worst_zero) s.worst_zero = std::fabs(v);
    }
    s.rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

/* ------------------------------------------------------------------ posix_spawn runner helpers */

/* Spawn `<exe> <plugin> --case <case_name>` via posix_spawn (not fork, because the HIP runtime's
 * threads are already up and only exec resets them). If `hip_visible_devices` is non-null, the
 * child's environment has HIP_VISIBLE_DEVICES set to it (and CUDA_VISIBLE_DEVICES stripped).
 * If `out_fd >= 0`, stdout and stderr are redirected to `out_fd`. */
inline bool st_spawn_case(const char* exe, const char* plugin, const char* case_name,
                          const std::string* hip_visible_devices, int out_fd, pid_t* pid) {
    char* const argv[] = { const_cast<char*>(exe), const_cast<char*>(plugin),
                           const_cast<char*>("--case"), const_cast<char*>(case_name), nullptr };
    std::vector<std::string> env_s;
    std::vector<char*> env;
    char** envp = environ;
    if (hip_visible_devices) {
        for (char** e = environ; *e; ++e)
            if (std::strncmp(*e, "HIP_VISIBLE_DEVICES=", 20) &&
                std::strncmp(*e, "CUDA_VISIBLE_DEVICES=", 21))
                env_s.emplace_back(*e);
        env_s.push_back("HIP_VISIBLE_DEVICES=" + *hip_visible_devices);
        for (std::string& v : env_s) env.push_back(v.data());
        env.push_back(nullptr);
        envp = env.data();
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (out_fd >= 0) {
        posix_spawn_file_actions_adddup2(&fa, out_fd, 1);
        posix_spawn_file_actions_adddup2(&fa, out_fd, 2);
    }
    const int rc = posix_spawn(pid, exe, &fa, nullptr, argv, envp);
    posix_spawn_file_actions_destroy(&fa);
    return rc == 0;
}

inline pid_t st_wait_child(pid_t pid, int* status) {
    pid_t w;
    while ((w = waitpid(pid, status, 0)) < 0 && errno == EINTR) {}
    return w;
}

/* ------------------------------------------------------------------ HIP RAII & launch helpers */

#ifdef RAD_HAVE_HIP

struct StDevBuf {
    void* p = nullptr;
    StDevBuf() = default;
    explicit StDevBuf(size_t bytes, bool zero = true) { alloc(bytes, zero); }
    ~StDevBuf() { reset(); }
    StDevBuf(const StDevBuf&) = delete;
    StDevBuf& operator=(const StDevBuf&) = delete;
    StDevBuf(StDevBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
    StDevBuf& operator=(StDevBuf&& o) noexcept {
        if (this != &o) { reset(); p = o.p; o.p = nullptr; }
        return *this;
    }
    void reset() { if (p) { (void)hipFree(p); p = nullptr; } }
    void* alloc(size_t bytes, bool zero = true) {
        reset();
        const size_t n = bytes ? bytes : 4;
        if (hipMalloc(&p, n) != hipSuccess) { p = nullptr; return nullptr; }
        if (zero) (void)hipMemset(p, 0, n);
        return p;
    }
    void* put(const void* h, size_t bytes) {
        if (!alloc(bytes, !h || !bytes)) return nullptr;
        if (h && bytes) (void)hipMemcpy(p, h, bytes, hipMemcpyHostToDevice);
        return p;
    }
    template <class T>
    void* put_vec(const std::vector<T>& v) { return put(v.data(), v.size() * sizeof(T)); }
    template <class T>
    void get_into(std::vector<T>& v) const {
        if (p && !v.empty()) (void)hipMemcpy(v.data(), p, v.size() * sizeof(T), hipMemcpyDeviceToHost);
    }
    explicit operator bool() const { return p != nullptr; }
};

struct StDevScope {
    std::vector<void*> p;
    StDevScope() = default;
    ~StDevScope() { clear(); }
    StDevScope(const StDevScope&) = delete;
    StDevScope& operator=(const StDevScope&) = delete;

    void clear() {
        for (void* x : p) (void)hipFree(x);
        p.clear();
    }
    void* put(const void* h, size_t n) {
        void* d = nullptr;
        if (hipMalloc(&d, n ? n : 4) != hipSuccess) return nullptr;
        p.push_back(d);
        if (h && n) (void)hipMemcpy(d, h, n, hipMemcpyHostToDevice);
        else (void)hipMemset(d, 0, n ? n : 4);
        return d;
    }
    void* alloc(size_t n) { return put(nullptr, n); }
    template <class T>
    void* put_vec(const std::vector<T>& v) { return put(v.data(), v.size() * sizeof(T)); }
    template <class T>
    static std::vector<T> get_vec(const void* d, size_t n) {
        std::vector<T> v(n);
        if (d && n) (void)hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost);
        return v;
    }
    template <class T>
    static void get_into(const void* d, std::vector<T>& v) {
        if (d && !v.empty())
            (void)hipMemcpy(v.data(), d, v.size() * sizeof(T), hipMemcpyDeviceToHost);
    }
};

/* Launch a kernel row with optional scratch allocation (tracked in `sc` if non-null, else freed on
 * return) and stream/device synchronization. Returns RAD_OK on success, or the kernel's rc / -1. */
inline int st_launch(const RadKernelInfo* k, std::vector<RadTensor>& ts,
                     const std::vector<RadParam>& ps, StDevScope* sc = nullptr,
                     void* instance = nullptr, hipStream_t stream = nullptr) {
    RadArgs a;
    std::memset(&a, 0, sizeof(a));
    a.t = ts.data();
    a.n_t = (int)ts.size();
    a.p = ps.data();
    a.n_p = (int)ps.size();
    a.world_size = 1;
    a.instance = instance;
    StDevBuf tmp_scratch;
    if (k->scratch) {
        const int64_t need = k->scratch(&a);
        if (need < 0) return (int)need;
        if (need > 0) {
            a.scratch = sc ? sc->alloc((size_t)need) : tmp_scratch.alloc((size_t)need);
            if (!a.scratch) return RAD_E_NOMEM;
            a.scratch_bytes = need;
        }
    }
    const int rc = k->launch(&a, (RadStream)stream);
    const hipError_t he = stream ? hipStreamSynchronize(stream) : hipDeviceSynchronize();
    return (rc == RAD_OK && he == hipSuccess) ? RAD_OK : (rc ? rc : -1);
}

/* ------------------------------------------------------------------ shared moe_gemm_iqr test */

/* moe_gemm_iqr against the dense IQR GEMM over the same expert buffers. Every expert is an IQR
 * weight (the computed trellis under one f32 scale a row, `run` rows a trellis run), in two classes
 * of their own rows and K; the routing is random with `drop` trailing dropped slots. The grouped
 * kernel's rows are compared with the dense IQR row's over each run's activation rows, sixteen at a
 * time: both are the product within f32 rounding. A class narrower than the output leaves zeros
 * past its width in every part, and a dropped slot's row is zero. */
struct MoeIqrShape {
    const char* what;
    int B, L;
    int64_t run, E, top_k, Mtok, n0, n1, k0, k1, parts;
    bool sorted;
    int64_t drop;
};

inline const std::vector<MoeIqrShape>& st_moe_iqr_base_shapes() {
    static const std::vector<MoeIqrShape> kBase = {
        /* the (tile, run) grid: a decode step's rows */
        { "decode gate/up", 4, 16, 128, 64, 4, 3, 768, 512, 2560, 2560, 2, false, 0 },
        { "decode gate/up, a dropped slot", 4, 16, 128, 64, 4, 3, 768, 512, 2560, 2560, 2, false, 1 },
        { "decode down", 4, 16, 256, 64, 4, 3, 2560, 2560, 512, 256, 1, true, 0 },
        { "verify gate/up, runs of several rows", 4, 16, 128, 16, 4, 6, 768, 512, 2560, 2560, 2, false, 2 },
        { "verify down", 3, 16, 256, 16, 4, 6, 2560, 2560, 512, 256, 1, true, 2 },
        /* the run map: a prefill chunk's rows */
        { "prefill gate/up", 4, 16, 128, 32, 4, 64, 768, 512, 2560, 2560, 2, false, 0 },
        { "prefill gate/up, dropped slots", 3, 16, 128, 32, 4, 64, 768, 512, 2560, 2560, 2, false, 37 },
        { "prefill down", 4, 16, 256, 32, 4, 64, 2560, 2560, 512, 256, 1, true, 5 },
        /* runs past one token tile, and past one block's four */
        { "prefill gate/up, long runs", 4, 16, 128, 8, 2, 200, 768, 512, 2560, 2560, 2, false, 3 },
        { "prefill down, long runs", 4, 16, 256, 8, 2, 200, 2560, 2560, 512, 256, 1, true, 3 },
        /* every width */
        { "decode gate/up", 2, 15, 128, 32, 4, 2, 256, 256, 1280, 1280, 2, false, 0 },
        { "decode gate/up", 2, 16, 128, 32, 4, 2, 256, 256, 1280, 1280, 2, false, 0 },
        { "decode gate/up", 3, 16, 128, 32, 4, 2, 256, 256, 1280, 1280, 2, false, 0 },
        { "decode gate/up", 5, 16, 128, 32, 4, 2, 256, 256, 1280, 1280, 2, false, 0 },
        { "decode gate/up", 6, 16, 128, 32, 4, 2, 256, 256, 1280, 1280, 2, false, 0 },
        { "prefill down", 6, 16, 256, 8, 2, 96, 512, 512, 256, 256, 1, true, 0 },
        { "prefill down", 2, 15, 256, 8, 2, 96, 512, 512, 256, 256, 1, true, 0 },
    };
    return kBase;
}

template <class FindFn, class ReportFn>
inline void st_moe_iqr_case(const MoeIqrShape& sh, const char* dense_row,
                            FindFn&& find_row, ReportFn&& report_ok) {
    char nm[240];
    std::snprintf(nm, sizeof nm, "moe_gemm_iqr %s B=%d L=%d run=%lld E=%lld T=%lld N=%lld:%lld "
                  "K=%lld:%lld", sh.what, sh.B, sh.L, (long long)sh.run, (long long)sh.E,
                  (long long)(sh.Mtok * sh.top_k), (long long)sh.n0, (long long)sh.n1,
                  (long long)sh.k0, (long long)sh.k1);
    const RadKernelInfo* r = find_row("moe_gemm_iqr");
    const RadKernelInfo* rd = find_row(dense_row);
    if (!r || !rd || !r->layout || !r->relayout) {
        report_ok(nm, false, "rows or hooks absent");
        return;
    }
    StSplitMix64 rnd(0x9E3779B97F4A7C15ull *
                     (uint64_t)(sh.B * 131 + sh.L * 7 + sh.E + sh.Mtok * 977 + sh.k1));
    static const uint32_t kU[] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7 };
    const int64_t E = sh.E, top_k = sh.top_k, Tr = sh.Mtok * top_k;
    const int64_t Nc[2] = { sh.n0, sh.n1 }, Kc[2] = { sh.k0, sh.k1 };
    const int64_t N = std::max(sh.n0, sh.n1), K = std::max(sh.k0, sh.k1), nkb = K / 128;

    /* The routing: top_k distinct experts a token, the last `drop` slots dropped. */
    std::vector<std::vector<int32_t>> rows_of((size_t)E);
    for (int64_t t = 0; t < sh.Mtok; ++t) {
        std::vector<int64_t> used;
        for (int64_t k = 0; k < top_k; ++k) {
            const int64_t flat = t * top_k + k;
            if (flat >= Tr - sh.drop) continue;
            int64_t e;
            do { e = (int64_t)(rnd() % (uint64_t)E); }
            while (std::find(used.begin(), used.end(), e) != used.end());
            used.push_back(e);
            rows_of[(size_t)e].push_back((int32_t)flat);
        }
    }
    std::vector<int32_t> sorted((size_t)Tr, -1), off((size_t)E + 1, 0);
    {
        int64_t o = 0;
        for (int64_t e = 0; e < E; ++e) {
            off[(size_t)e] = (int32_t)o;
            for (int32_t f : rows_of[(size_t)e]) sorted[(size_t)o++] = f;
        }
        off[(size_t)E] = (int32_t)o;
    }

    StDevScope dv;
    std::vector<RadParam> lp = { st_pi("N", Nc[0]), st_pi("K", Kc[0]), st_pi("N_odd", Nc[1]),
                                 st_pi("K_odd", Kc[1]), st_pi("group", 128), st_ps("dtype", "i8a8h"),
                                 st_pi("parts", sh.parts) };
    std::vector<void*> d_w((size_t)E), d_s((size_t)E);
    RadLayout lw[2], ls[2];
    for (int64_t e = 0; e < E; ++e) {
        const int q = (int)(e & 1);
        const int64_t n = Nc[q], k = Kc[q];
        Planes p;
        rad_enc_clear(&p.enc);
        rad_enc_copy_str(p.enc.scheme, "trellis");
        rad_enc_add_plane(&p.enc, "codes", kU[sh.B], 1, 1);
        rad_enc_add_plane(&p.enc, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&p.enc, "trellis", RAD_I8, (int64_t)1 << sh.L, 1);
        p.enc.plane[t].block[0] = sh.run;
        p.enc.plane[t].block[1] = 0;
        rad_enc_add_table(&p.enc, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&p.enc, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(p.enc.transform, "fwht128");
        p.size(n, k);
        const int ic = p.find("codes"), is = p.find("scale"), ia = p.find("trellis");
        for (int64_t i = 0; i < n; ++i)
            for (int64_t c = 0; c < k; ++c)
                rad_store_bits(p.data[(size_t)ic].data() + i * p.row_bytes(ic), sh.B, c,
                               (uint32_t)(rnd() & ((1ull << sh.B) - 1)));
        const uint32_t A = (uint32_t)(rnd() & 0xFFFFFFu) | 1u, Bc = (uint32_t)rnd();
        uint32_t* ab = (uint32_t*)p.data[(size_t)p.find("trellis.mad")].data();
        ab[0] = A;
        ab[1] = Bc;
        for (uint32_t st = 0; st < (1u << sh.L); ++st) {
            const uint32_t h = ((st & 0xFFFFFFu) * A + Bc) & 0x3F3F3F3Fu;
            p.data[(size_t)ia][st] = (uint8_t)(int8_t)((int)((h & 0xFFu) + ((h >> 8) & 0xFFu) +
                                                             ((h >> 16) & 0xFFu) + (h >> 24)) - 126);
        }
        for (int64_t i = 0; i < n; ++i)
            ((float*)p.data[(size_t)is].data())[i] =
                std::ldexp(1.0f + (float)(rnd() % 64) / 64.0f, -9 - (int)(rnd() % 4));
        float* cfp = (float*)p.data[(size_t)p.find("scale.col")].data();
        for (int64_t g = 0; g < k / 128; ++g) cfp[g] = std::ldexp(1.0f, (int)(rnd() % 4) - 1);
        std::vector<uint8_t> wq, wsc;
        const int rw = stored(r, lp, q ? 6 : 2, p, { "codes", "trellis", "trellis.mad" }, &wq, &lw[q]);
        const int rs = stored(r, lp, q ? 7 : 3, p, { "scale", "scale.col" }, &wsc, &ls[q]);
        if (rw != RAD_OK || rs != RAD_OK) {
            report_ok(nm, false, "relayout rc " + std::to_string(rw) + "/" + std::to_string(rs));
            return;
        }
        if (e < 2) {
            std::string why;
            const bool back = restores(r, lp, q ? 6 : 2, p, { "codes", "trellis", "trellis.mad" }, wq, &why) &&
                              restores(r, lp, q ? 7 : 3, p, { "scale", "scale.col" }, wsc, &why);
            report_ok((std::string(nm) + ": class " + std::to_string(q) + "'s stored planes invert").c_str(),
                      back, why);
        }
        d_w[(size_t)e] = dv.put_vec(wq);
        d_s[(size_t)e] = dv.put_vec(wsc);
        if (!d_w[(size_t)e] || !d_s[(size_t)e]) { report_ok(nm, false, "hipMalloc failed"); return; }
    }
    void* wt[2];
    void* stb[2];
    for (int q = 0; q < 2; ++q) {
        std::vector<const void*> wp, sp;
        for (int64_t e = q; e < E; e += 2) { wp.push_back(d_w[(size_t)e]); sp.push_back(d_s[(size_t)e]); }
        wt[q] = dv.put_vec(wp);
        stb[q] = dv.put_vec(sp);
        if (!wt[q] || !stb[q]) { report_ok(nm, false, "pointer table allocation failed"); return; }
    }

    /* The activation: a row a token (gate_up gathers) or a row a sorted slot (down). */
    const int64_t Ma = sh.sorted ? Tr : sh.Mtok;
    std::vector<int8_t> ha((size_t)(Ma * K));
    std::vector<float> has((size_t)(Ma * nkb));
    for (auto& v : ha) v = (int8_t)((int)(rnd() % 255) - 127);
    for (auto& v : has) v = std::ldexp(1.0f + (float)(rnd() % 256) / 256.0f, -7);
    std::vector<uint16_t> poison((size_t)(Tr * N), rad_f32_to_bf16(123.0f));
    void* d_a = dv.put_vec(ha);
    void* d_as = dv.put_vec(has);
    void* d_so = dv.put_vec(sorted);
    void* d_of = dv.put_vec(off);
    void* d_y = dv.put_vec(poison);
    if (!d_a || !d_as || !d_so || !d_of || !d_y) { report_ok(nm, false, "hipMalloc failed"); return; }

    std::vector<RadTensor> ts = {
        st_tensor(d_a, RAD_I8, { Ma, K }), st_tensor(d_as, RAD_F32, { Ma, nkb }),
        st_tensor(wt[0], lw[0].dtype, { (E + 1) / 2, Nc[0], Kc[0] }),
        st_tensor(stb[0], ls[0].dtype, { (E + 1) / 2, Nc[0], Kc[0] / 128 }),
        st_tensor(d_so, RAD_I32, { Tr }), st_tensor(d_of, RAD_I32, { E + 1 }),
        st_tensor(wt[1], lw[1].dtype, { E / 2, Nc[1], Kc[1] }),
        st_tensor(stb[1], ls[1].dtype, { E / 2, Nc[1], Kc[1] / 128 }),
        st_tensor(d_y, RAD_BF16, { Tr, N }) };
    for (int i : { 2, 3, 6, 7 }) ts[(size_t)i].stride[0] = 0;
    std::vector<RadParam> ps = { st_pi("M", sh.Mtok), st_pi("N", Nc[0]), st_pi("K", Kc[0]),
        st_pi("n_expert", E), st_pi("top_k", top_k), st_pi("group", 128),
        st_ps("a_order", sh.sorted ? "sorted" : "token"), st_ps("dtype", "i8a8h"),
        st_pi("N_odd", Nc[1]), st_pi("K_odd", Kc[1]), st_pi("parts", sh.parts),
        st_pi("a_group", 128) };
    const int rq = st_launch(r, ts, ps, &dv);
    if (rq != RAD_OK) { report_ok(nm, false, "rc " + std::to_string(rq)); return; }
    std::vector<uint16_t> y = StDevScope::get_vec<uint16_t>(d_y, (size_t)(Tr * N));

    /* The reference, a run's rows at a time through the dense row over the same buffers. */
    std::vector<float> want((size_t)(Tr * N), 0.0f);
    std::vector<uint8_t> live((size_t)(Tr * N), 0);   /* 0: a padding column or a dropped row */
    void* d_ga = dv.alloc((size_t)(16 * K));
    void* d_gs = dv.alloc((size_t)(16 * nkb) * 4);
    void* d_gy = dv.alloc((size_t)(16 * N) * 2);
    if (!d_ga || !d_gs || !d_gy) { report_ok(nm, false, "hipMalloc failed"); return; }
    for (int64_t e = 0; e < E; ++e) {
        const int q = (int)(e & 1);
        const int64_t n = Nc[q], k = Kc[q], kb = k / 128, fy = N / sh.parts, fc = n / sh.parts;
        for (int64_t i0 = off[(size_t)e]; i0 < off[(size_t)e + 1]; i0 += 16) {
            const int64_t m = std::min<int64_t>(16, off[(size_t)e + 1] - i0);
            std::vector<int8_t> ga((size_t)(m * k));
            std::vector<float> gs((size_t)(m * kb));
            for (int64_t j = 0; j < m; ++j) {
                const int64_t row = sh.sorted ? i0 + j : sorted[(size_t)(i0 + j)] / top_k;
                std::memcpy(&ga[(size_t)(j * k)], &ha[(size_t)(row * K)], (size_t)k);
                for (int64_t g = 0; g < kb; ++g)
                    gs[(size_t)(j * kb + g)] = has[(size_t)(row * nkb + g)];
            }
            (void)hipMemcpy(d_ga, ga.data(), ga.size(), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_gs, gs.data(), gs.size() * 4, hipMemcpyHostToDevice);
            std::vector<RadTensor> td = {
                st_tensor(d_ga, RAD_I8, { m, k }), st_tensor(d_gs, RAD_F32, { m, kb }),
                st_tensor(d_w[(size_t)e], lw[q].dtype, { n, k }),
                st_tensor(d_s[(size_t)e], ls[q].dtype, { n, kb }),
                st_tensor(d_gy, RAD_BF16, { m, n }),
                st_tensor(nullptr, RAD_F32, { 1 }), st_tensor(nullptr, RAD_U8, { 1 }) };
            st_absent(td[5]);
            st_absent(td[6]);
            std::vector<RadParam> pd = { st_pi("M", m), st_pi("N", n), st_pi("K", k),
                                         st_pi("group", 128), st_ps("dtype", "i8a8h") };
            const int rr = st_launch(rd, td, pd, &dv);
            if (rr != RAD_OK) {
                report_ok(nm, false, "dense reference rc " + std::to_string(rr));
                return;
            }
            std::vector<uint16_t> gy = StDevScope::get_vec<uint16_t>(d_gy, (size_t)(m * n));
            for (int64_t j = 0; j < m; ++j)
                for (int64_t pp = 0; pp < sh.parts; ++pp)
                    for (int64_t c = 0; c < fc; ++c) {
                        want[(size_t)((i0 + j) * N + pp * fy + c)] =
                            rad_bf16_to_f32(gy[(size_t)(j * n + pp * fc + c)]);
                        live[(size_t)((i0 + j) * N + pp * fy + c)] = 1;
                    }
        }
    }
    double r2 = 0.0, e2 = 0.0;
    for (size_t i = 0; i < y.size(); ++i) r2 += (double)want[i] * want[i];
    const float rms = (float)std::sqrt(r2 / (double)std::max<size_t>(1, y.size()));
    int64_t bad = 0, first = -1;
    for (size_t i = 0; i < y.size(); ++i) {
        const float a = rad_bf16_to_f32(y[i]), b = want[i];
        e2 += (double)(a - b) * (a - b);
        /* a padding column and a dropped row are exactly zero */
        const bool offv = !live[i] ? y[i] != 0
                                   : !(std::fabs(a - b) <= std::ldexp(std::fabs(b), -7) +
                                       std::ldexp(rms, -8));
        if (offv) { if (first < 0) first = (int64_t)i; ++bad; }
    }
    const double rel = std::sqrt(e2 / (r2 > 0 ? r2 : 1.0));
    report_ok(nm, bad == 0, bad ? std::to_string(bad) + " of " + std::to_string(y.size()) +
                                      " outputs differ from the dense row's, first [" +
                                      std::to_string(first / N) + "][" + std::to_string(first % N) +
                                      "] " + std::to_string(rad_bf16_to_f32(y[(size_t)first])) +
                                      " vs " + std::to_string(want[(size_t)first]) + ", rms " +
                                      std::to_string(rms)
                                : "the dense row's to a rounding, rel_l2 " + std::to_string(rel));
}

#endif  /* RAD_HAVE_HIP */

#endif  /* RAD_TESTS_SELFTEST_UTIL_H */
