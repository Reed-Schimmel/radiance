#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(int status, const char* operation) {
    if (status != RAD_OK) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

using DeviceBuffer = RadDevVec;
inline RadTensor matrix(void* data, uint32_t dtype, int rows, int columns, int pitch = 0) {
    return rad_tensor_2d(data, dtype, rows, columns, pitch);
}

/* The vocabulary-weighted head: one width class (4 bits) of 512 computed-trellis rows, its rows'
 * vocabulary ids a permutation of 0..511 and `vrow` their inverse. The activation is the bold
 * sixteen-bit rotation the kernel makes from bf16 x, and the logits are compared against the same
 * decode done in double. M <= 32 stores through the staging plane, above it at each row's id. */
void vocab_case(const RadKernelInfo& row, RadStream stream, int M) {
    constexpr int N = 512, V = 512, K = 256, B = 4, nkb = K / 128;
    std::mt19937 random(5 + M);
    const uint32_t dtype = RAD_U4;
    RadEncoding enc{};
    rad_enc_copy_str(enc.scheme, "trellis");
    rad_enc_copy_str(enc.transform, "fwht128");
    const int code_id = rad_enc_add_plane(&enc, "codes", dtype, 1, 1);
    const int scale_id = rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    const int table_id = rad_enc_add_table(&enc, "trellis", RAD_I8, 65536, 1);
    enc.plane[table_id].block[0] = 256; enc.plane[table_id].block[1] = 1;
    const int mad_id = rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    const int col_id = rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

    std::vector<uint8_t> symbols((size_t)N * K), codes(symbols.size() * B / 8);
    for (size_t index = 0; index < symbols.size(); ++index) {
        symbols[index] = uint8_t(random() % (1u << B));
        for (unsigned bit = 0; bit < B; ++bit)
            if ((symbols[index] >> bit) & 1u) codes[(index * B + bit) / 8] |= 1u << ((index * B + bit) % 8);
    }
    uint32_t coefficients[]{0x9e3779b9u, 0x7f4a7c15u};
    std::vector<int8_t> table(65536);
    for (unsigned state = 0; state < table.size(); ++state) {
        uint32_t word = state * (coefficients[0] & 0xffffffu) + coefficients[1];
        int value = -126;
        for (int byte = 0; byte < 4; ++byte, word >>= 8) value += int(word & 63);
        table[state] = int8_t(value);
    }
    std::vector<float> rs(N), cf(nkb);
    for (auto& r : rs) r = std::ldexp(1.0f + float(random() % 1000) / 1000.0f, -9 - int(random() % 3));
    for (auto& c : cf) c = 0.5f + float(random() % 1000) / 1000.0f;

    std::vector<RadParam> gp{RAD_INT("M", M),     RAD_INT("n_vocab", V), RAD_INT("n_embd", K),
                             RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", 0),
                             RAD_INT("rows0", N)};
    RadTensor w_planes[]{matrix(codes.data(), dtype, N, K), matrix(table.data(), RAD_I8, 65536, 1),
                         matrix(coefficients, RAD_U32, 2, 1)};
    const int w_ids[]{code_id, table_id, mad_id};
    RadTensor s_planes[]{matrix(rs.data(), RAD_F32, N, 1), matrix(cf.data(), RAD_F32, 1, nkb)};
    const int s_ids[]{scale_id, col_id};
    RadLayout layW{}, layS{};
    auto pack = [&](int operand, const int* ids, const RadTensor* planes, int count, RadLayout& lay) {
        check(row.layout(gp.data(), (int)gp.size(), operand, &enc, ids, planes, count, &lay), "layout");
        std::vector<uint8_t> result((size_t)lay.bytes);
        check(row.relayout(gp.data(), (int)gp.size(), operand, &enc, ids, planes, count,
                           result.data(), lay.bytes), "relayout");
        return result;
    };
    const std::vector<uint8_t> packed_w = pack(1, w_ids, w_planes, 3, layW);
    const std::vector<uint8_t> packed_s = pack(2, s_ids, s_planes, 2, layS);

    /* The round trip: the stored bytes back to the planes they were read from. */
    const std::vector<uint8_t> codes_copy = codes;
    const std::vector<int8_t> table_copy = table;
    const uint32_t coef_copy[]{coefficients[0], coefficients[1]};
    const std::vector<float> rs_copy = rs, cf_copy = cf;
    std::fill(codes.begin(), codes.end(), 0);
    std::fill(table.begin(), table.end(), 0);
    coefficients[0] = coefficients[1] = 0;
    std::fill(rs.begin(), rs.end(), 0.0f);
    std::fill(cf.begin(), cf.end(), 0.0f);
    check(row.unrelayout(gp.data(), (int)gp.size(), 1, &enc, w_ids, packed_w.data(), layW.bytes,
                         w_planes, 3), "unrelayout weight");
    check(row.unrelayout(gp.data(), (int)gp.size(), 2, &enc, s_ids, packed_s.data(), layS.bytes,
                         s_planes, 2), "unrelayout scales");
    if (codes != codes_copy || table != table_copy || coefficients[0] != coef_copy[0] ||
        coefficients[1] != coef_copy[1] || rs != rs_copy || cf != cf_copy)
        throw std::runtime_error("logits_gemm_vocab_iqr round trip");

    /* The head's rows as the trellis decodes them, in vocabulary order. */
    std::vector<int32_t> ids(N), vrow_map(V);
    for (int n = 0; n < N; ++n) ids[n] = (n * 37 + 5) % V;
    for (int n = 0; n < N; ++n) vrow_map[ids[n]] = int32_t((4u << 28) | unsigned(n));
    std::vector<double> weight((size_t)V * K);
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
        uint32_t st = 0;
        for (int j = 3; j >= 0; --j) {
            const int r = n / 256 * 256 + (n % 256 - j + 256) % 256;
            st = ((st << 4) | symbols[(size_t)r * K + k]) & 0xFFFFu;
        }
        weight[(size_t)ids[n] * K + k] = double(table[st]) * rs[n] * cf[k / 128];
    }

    std::vector<uint16_t> hx((size_t)M * K);
    for (auto& v : hx) v = rad_f32_to_bf16(float(int(random() % 20001) - 10000) / 4000.0f);
    std::vector<float> logits((size_t)M * V, std::nanf(""));
    DeviceBuffer dx(hx, stream), dw(packed_w, stream), ds(packed_s, stream), dids(ids, stream),
        dvrow(vrow_map, stream), dy(logits, stream);
    RadTensor t[15] = {};
    t[0] = matrix(dx.data, RAD_BF16, M, K);
    t[1] = matrix(dw.data, layW.dtype, N, K);
    t[2] = matrix(ds.data, layS.dtype, N, nkb);
    t[3] = matrix(dids.data, RAD_I32, 1, N);
    t[13] = matrix(dvrow.data, RAD_I32, 1, V);
    t[14] = matrix(dy.data, RAD_F32, M, V);
    RadArgs args{};
    args.t = t; args.n_t = 15; args.p = gp.data(); args.n_p = (int)gp.size(); args.world_size = 1;
    const int64_t need = row.scratch(&args);
    void* scratch = rad_dev_alloc(need, RAD_MEM_DEVICE);
    if (!scratch) throw std::bad_alloc();
    args.scratch = scratch; args.scratch_bytes = need;
    check(row.launch(&args, stream), "launch");
    check(rad_memcpy_async(logits.data(), dy.data, logits.size() * sizeof(float), stream), "download");
    check(rad_stream_sync(stream), "sync");
    rad_dev_free(scratch, RAD_MEM_DEVICE);

    /* The activation as the kernel holds it: the unnormalised Hadamard a 128-K block, then
     * sixteen bits under one scale a (token, 128). */
    std::vector<double> xr((size_t)M * K);
    for (int m = 0; m < M; ++m)
        for (int g = 0; g < nkb; ++g) {
            float v[128];
            for (int j = 0; j < 128; ++j) v[j] = rad_bf16_to_f32(hx[(size_t)(m * K + g * 128 + j)]);
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        const float a = v[i + j], b = v[i + j + len];
                        v[i + j] = a + b;
                        v[i + j + len] = a - b;
                    }
            float amax = 0.0f;
            for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
            const float inv = amax > 0.0f ? 16256.0f / amax : 0.0f;
            for (int j = 0; j < 128; ++j) {
                const float q = std::fmin(std::fmax(rintf(v[j] * inv), -16256.0f), 16256.0f);
                xr[(size_t)(m * K + g * 128 + j)] = (double)q * (double)(amax / 16256.0f);
            }
        }
    std::vector<double> ref((size_t)M * V);
    double r2 = 0.0;
    for (int m = 0; m < M; ++m)
        for (int v = 0; v < V; ++v) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += weight[(size_t)v * K + k] * xr[(size_t)m * K + k];
            ref[(size_t)m * V + v] = s;
            r2 += s * s;
        }
    const double rms = std::sqrt(r2 / (double)(M * V)), tol = std::ldexp(rms, -18);
    for (int m = 0; m < M; ++m)
        for (int v = 0; v < V; ++v) {
            const float got = logits[(size_t)m * V + v];
            const double want = ref[(size_t)m * V + v];
            if (std::isnan(got) || std::fabs(double(got) - want) > tol) {
                std::fprintf(stderr, "M=%d m=%d v=%d: got %.9g expected %.9g rms %.9g\n", M, m, v, double(got),
                             want, rms);
                throw std::runtime_error("logits_gemm_vocab_iqr mismatch");
            }
        }
    if (M == 1) {
        double maxerr = 0.0;
        for (int v = 0; v < V; ++v)
            maxerr = std::max(maxerr, std::fabs(double(logits[(size_t)v]) - ref[(size_t)v]));
        std::fprintf(stderr, "vocab M=1 max|got-ref|/rms = %.3g\n", maxerr / rms);
    }
}

/* An embedding table kept at its codes' width: an int8 grid of affine codes, packed by the row's
 * own hooks, then gathered. Every value is the code times its row's scale, rounded once to bf16;
 * an id outside the table's rows yields a zero row. */
void embed_case(const RadKernelInfo& row, RadStream stream, int rows, int dim, float mult) {
    RadEncoding enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    std::mt19937 random(11 + rows);
    std::vector<int8_t> codes((size_t)rows * dim);
    for (auto& c : codes) c = (int8_t)((int)(random() % 255) - 127);
    std::vector<uint16_t> scales((size_t)rows * (dim / 128));
    for (auto& s : scales)
        s = rad_f32_to_bf16(std::ldexp(1.0f + float(random() % 64) / 64.0f, -6));
    RadTensor planes[]{matrix(codes.data(), RAD_I8, rows, dim),
                       matrix(scales.data(), RAD_BF16, rows, dim / 128)};
    const int sel[] = {0, 1};
    const RadParam layout_params[]{RAD_INT("n_vocab", rows), RAD_INT("n_embd", dim)};
    RadLayout lay{};
    check(row.layout(layout_params, 2, 1, &enc, sel, planes, 2, &lay), "layout");
    std::vector<uint8_t> packed((size_t)lay.bytes);
    check(row.relayout(layout_params, 2, 1, &enc, sel, planes, 2, packed.data(), lay.bytes), "relayout");
    constexpr int M = 8;
    const int blocks = dim / 128;
    std::vector<int32_t> tok{0, 1, rows - 1, -1, rows, 7, rows / 2, 255};
    std::vector<uint16_t> out((size_t)M * dim, 0xdead);
    DeviceBuffer tok_dev(tok, stream), packed_dev(packed, stream), out_dev(out, stream);
    RadTensor tensors[]{matrix(tok_dev.data, RAD_I32, 1, M),
                        matrix(packed_dev.data, lay.dtype, rows, dim),
                        matrix(out_dev.data, RAD_BF16, M, dim)};
    const RadParam params[]{RAD_STR("dtype", "bf16"), RAD_INT("M", M), RAD_INT("n_embd", dim),
                            RAD_INT("n_vocab", rows), RAD_INT("vocab_offset", 0), RAD_F64("mult", mult)};
    RadArgs args{}; args.t = tensors; args.n_t = 3; args.p = params; args.n_p = 6;
    check(row.launch(&args, stream), "launch");
    check(rad_memcpy_async(out.data(), out_dev.data, out.size() * sizeof(uint16_t), stream), "download");
    check(rad_stream_sync(stream), "sync");
    for (int m = 0; m < M; ++m) for (int k = 0; k < dim; ++k) {
        uint16_t want = 0;
        const int t = tok[m];
        if (t >= 0 && t < rows) {
            const float v = float(codes[(size_t)t * dim + k]) *
                            rad_bf16_to_f32(scales[(size_t)t * blocks + k / 128]);
            want = rad_f32_to_bf16(v);
            if (mult != 1.0f) want = rad_f32_to_bf16(rad_bf16_to_f32(want) * mult);
        }
        const uint16_t got = out[(size_t)m * dim + k];
        if (got != want) {
            std::fprintf(stderr, "rows=%d dim=%d mult=%g m=%d k=%d: got %04x expected %04x\n", rows, dim,
                         mult, m, k, got, want);
            throw std::runtime_error("embed_lookup_iqr mismatch");
        }
    }
}
}

int main(int argc, char** argv) try {
    const bool catalogue = argc >= 3 && !std::strcmp(argv[argc - 1], "--catalogue-only");
    const int npaths = argc - 1 - (catalogue ? 1 : 0);
    if (npaths < 1 || npaths > 2) {
        std::fprintf(stderr, "usage: %s path/to/libr3d.so [path/to/libgeneric.so] [--catalogue-only]\n", argv[0]);
        return 2;
    }
    const std::string r3d_path = argv[1];
    std::string gen_path;
    if (npaths == 2) {
        gen_path = argv[2];
    } else {
        const size_t slash = r3d_path.find_last_of('/');
        gen_path = (slash == std::string::npos ? "" : r3d_path.substr(0, slash + 1)) + "libgeneric.so";
    }
    KernelPlugin library, generic;
    library.open_or_throw(r3d_path.c_str(), false);
    generic.open_or_throw(gen_path.c_str(), false);
    const auto& row = *generic.row_or_throw("embed_lookup_iqr", nullptr, true);
    if (!row.layout || !row.relayout || row.unrelayout)
        throw std::runtime_error("invalid packed hooks");
    const RadParam params[]{RAD_INT("n_vocab", 300), RAD_INT("n_embd", 256)};
    const auto plane = matrix(nullptr, RAD_I8, 300, 256);
    const int selected = 0;
    RadLayout layout{};
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    if (row.layout(params, 2, 1, &plain, &selected, &plane, 1, &layout) != RAD_E_DTYPE)
        throw std::runtime_error("packed row claimed a plain bf16 table");
    const auto& vrow = *library.row_or_throw("logits_gemm_vocab_iqr", nullptr, true);
    if (!vrow.layout || !vrow.relayout || !vrow.unrelayout || !vrow.scratch)
        throw std::runtime_error("invalid logits_gemm_vocab_iqr hooks");
    if (catalogue) { std::puts("passed embed_lookup_iqr and logits_gemm_vocab_iqr catalogue checks"); return 0; }
    for (int device = 0; device < rad_dev_count(); ++device) {
        RadDeviceProps props{};
        check(rad_dev_props(device, &props), "device properties");
        if (props.is_host_backend || std::strncmp(props.arch, "gfx11", 5)) continue;
        check(rad_dev_set(device), "select visible gfx11");
        RadStreamGuard queue;
        embed_case(row, queue.stream, 300, 256, 1.0f);
        embed_case(row, queue.stream, 300, 640, 3.25f);
        embed_case(row, queue.stream, 64, 128, 1.0f);
        std::printf("passed 3 embed_lookup_iqr cases on %s\n", props.name);
        vocab_case(vrow, queue.stream, 1);
        vocab_case(vrow, queue.stream, 40);
        std::printf("passed 2 logits_gemm_vocab_iqr cases on %s\n", props.name);
        return 0;
    }
    std::fprintf(stderr, "skipped: no visible gfx11 device\n");
    return 77;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what()); return 1;
}
