/* shipped_plugins_test.cpp -- the plugins this tree ships, loaded through the engine's loader.
 *
 * rad-avx-check keeps its own copy of the loader's schema comparison, and only rad-kbench and the
 * out-of-tree test load the shipped libraries through the Registry, both slowly. A change to the
 * loader's rules, or to a shipped plugin's schemas or selection key, fails here in milliseconds.
 */
#include "rad_test.h"

#include "plugin/registry.h"
#include "rad_builder.h"

#include <cstring>
#include <dlfcn.h>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

std::string dir_of(const char* sub) { return home() + "/" + sub; }

std::string errors(const Registry& r) {
    std::string s;
    for (const auto& e : r.load_errors()) s += "    " + e + "\n";
    return s;
}

}  /* namespace */

/* The CPU-only engine's kernels: libavx ahead of libref, as `--kernels libavx,libref` orders them.
 * They load with no refusal (the loader refuses two plugins that disagree on an op's schema),
 * libref is the reference and ranks below, and every op libavx serves libref serves too, so a
 * libavx row that declines always has a reference behind it. */
TEST(the_host_kernel_libraries_load_together_through_the_loader) {
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libavx", "libref" });
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the kernel libraries under " + dir_of("kernels"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    CHECK(r.load_errors().empty());
    const Plugin* avx = r.plugin("libavx");
    const Plugin* ref = r.plugin("libref");
    REQUIRE(avx != nullptr && ref != nullptr);
    CHECK(avx->order < ref->order);
    CHECK(ref->reference);
    CHECK(!avx->reference);
    CHECK(avx->n_kernels > 0 && ref->n_kernels > 0);
    std::set<std::string> avx_ops, ref_ops;
    for (const KernelRow& k : r.rows()) {
        if (k.plugin == avx->name) avx_ops.insert(k.info->op);
        if (k.plugin == ref->name) ref_ops.insert(k.info->op);
    }
    int orphans = 0;
    for (const auto& op : avx_ops) {
        if (!ref_ops.count(op)) {
            fprintf(stderr, "    libavx serves '%s' and libref does not\n", op.c_str());
            ++orphans;
        }
        CHECK(r.schema(op) != nullptr);
    }
    CHECK_EQ(orphans, 0);
    CHECK(avx_ops.size() > 50);
    /* Every op has one schema, fixed by the first library to declare it. */
    for (const auto& op : r.op_names()) {
        const Plugin* owner = r.schema_owner(op);
        REQUIRE(owner != nullptr);
        if (avx_ops.count(op)) CHECK_EQ(owner->name, avx->name);
    }
}

/* Every shipped architecture plugin loads, exports declare and step, and claims its own
 * (architecture id, quantisation descriptor) pair, the key a container selects it by: two
 * plugins on one pair would make the choice arbitrary. */
TEST(the_shipped_architectures_load_with_distinct_selection_keys) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    std::map<std::pair<std::string, std::string>, std::string> keys;
    for (const Plugin& p : r.plugins()) {
        if (p.kind != RAD_PLUGIN_ARCH) continue;
        CHECK(p.arch_declare != nullptr);
        CHECK(p.arch_step != nullptr);
        CHECK(!p.arch_claims.empty());
        for (const Plugin::ArchClaim& c : p.arch_claims)
            CHECK(keys.emplace(std::make_pair(c.arch_id, c.quant), p.name).second);
    }
    const std::set<std::pair<std::string, std::string>> want = {
        { "anima", "" }, { "bailinghybrid", "" }, { "breeze", "" }, { "clef", "" },
        { "bailinghybrid", "gguf_ftype_7" }, { "bailinghybrid", "gguf_ftype_15" },
        { "bailinghybrid", "gguf_ftype_17" }, { "bailinghybrid", "gguf_ftype_18" },
        { "bailinghybrid", "gguf_ftype_25" },
        { "clef", "fp8_e4m3" }, { "clef", "w8a8_fwht128" }, { "embeddinggemma2", "" }, { "ernie55", "" },
        { "esrgan", "" },
        { "fishomni", "bsgemm-moe" }, { "flint", "" }, { "flux3", "" }, { "flux3distilled", "" },
        { "deepseek41", "" }, { "dat", "" }, { "gemma3", "" }, { "gemma4", "" },
        { "gemma4", "compressed-tensors" }, { "glm5next", "" }, { "gptoss", "" },
        { "hunyuan3d2", "" }, { "hyv3", "" }, { "hyv3", "fp8" }, { "hyv3", "gguf_ftype_15" },
        { "hyv4flash", "" },
        { "inkling2", "" }, { "kandinskyimagesr", "" }, { "laya", "" }, { "lfm2", "" }, { "lfm3", "" }, { "llama", "" }, { "mistral3", "" },
        { "llama", "fp8_e4m3" }, { "nemotronh", "" }, { "nomicbert", "" }, { "qwen3", "" },
        { "qwen3", "w8a8_ffn_fwht128" }, { "qwen35", "" },
        { "museglimmer", "" },
        { "museglimmer", "compressed-tensors" },
        { "qwen35", "fp8_e4m3" }, { "qwen35", "w8a8_fwht128" },
        { "qwen35moe", "fp8_e4m3" }, { "qwen35moe", "w8a8_fwht128" },
        { "qwen3asr", "" }, { "readout", "" }, { "readout", "w8a8_fwht128" }, { "realplksr", "" }, { "krea2", "" }, { "ltx2", "" }, { "minimaxh3", "" },
        { "minimaxmusic3", "" }, { "mossimage", "" }, { "qwen3vl", "" }, { "qwen4exp", "" },
        { "qwen4exp", "gguf_ftype_15" },
        { "qwenimage21", "" }, { "qwenimageeditplus", "" },
        { "spark25", "" }, { "spark25", "w8a8_fwht128" }, { "sdxl", "" },
        { "raon1mini", "" }, { "unlimitedocr", "" }, { "wan", "" } };
    std::set<std::pair<std::string, std::string>> got;
    for (const auto& [k, name] : keys) got.insert(k);
    if (got != want)
        for (const auto& [k, name] : keys)
            fprintf(stderr, "    %s claims (%s, '%s')\n", name.c_str(), k.first.c_str(),
                    k.second.c_str());
    CHECK(got == want);
}

TEST(hyv3_plugins_declare_the_checkpoint_native_tool_format) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    for (const char* name : { "hyv3" }) {
        const Plugin* p = r.plugin(name);
        REQUIRE(p != nullptr);
        REQUIRE(p->arch_chat_format != nullptr);
        const RadChatFormat* f = p->arch_chat_format(nullptr);
        REQUIRE(f != nullptr);
        CHECK_EQ(std::string(f->reasoning_open), std::string("<think>"));
        CHECK_EQ(std::string(f->reasoning_close), std::string("</think>"));
        CHECK_EQ(f->reasoning_in_prompt, (uint32_t)RAD_CHAT_THINK_FROM_PROMPT);
        REQUIRE(f->reasoning_breaks != nullptr && f->n_reasoning_breaks == 1);
        CHECK_EQ(std::string(f->reasoning_breaks[0]), std::string("<tool_calls>"));
        CHECK_EQ(std::string(f->section_open), std::string("<tool_calls>"));
        CHECK_EQ(std::string(f->section_close), std::string("</tool_calls>"));
        CHECK_EQ(std::string(f->name_prefix), std::string("<tool_call>"));
        CHECK_EQ(std::string(f->name_suffix), std::string("<tool_sep>"));
        CHECK_EQ(std::string(f->arg_prefix), std::string("<arg_key>"));
        CHECK_EQ(std::string(f->arg_name_suffix), std::string("</arg_key>\n"));
        CHECK_EQ(std::string(f->arg_value_prefix), std::string("<arg_value>"));
        CHECK_EQ(std::string(f->arg_value_suffix), std::string("</arg_value>"));
        REQUIRE(f->n_triggers == 1 && f->triggers != nullptr);
        CHECK_EQ(std::string(f->triggers[0]), std::string("<tool_calls>"));
        CHECK_EQ(f->string_value, (uint32_t)RAD_CHAT_VALUE_RAW);
        CHECK_EQ(f->other_value, (uint32_t)RAD_CHAT_VALUE_JSON);
    }
}

/* A checkpoint whose quantisation was imported weight by weight (Quark, ParoQuant, GPTQ, NVFP4)
 * names a tool no plugin claims, so the family's one quantised plugin serves it, and two are
 * refused (startup.h). So each family has at most one quantised plugin that takes imports:
 * qwen35_w8a8 declines them (rad_arch_serves_imports), leaving Qwen3.8 imports to qwen35_fp8. */
TEST(every_shipped_family_has_at_most_one_plugin_for_an_imported_checkpoint) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    std::map<std::string, std::vector<std::string>> takers;
    for (const Plugin& p : r.plugins()) {
        if (p.kind != RAD_PLUGIN_ARCH) continue;
        for (const Plugin::ArchClaim& c : p.arch_claims)
            if (!c.quant.empty() && c.serves_imports)
                takers[c.arch_id].push_back(p.name);
    }
    for (const auto& [id, names] : takers) {
        if (names.size() > 1)
            for (const auto& n : names)
                fprintf(stderr, "    '%s' would take an imported %s checkpoint\n", n.c_str(),
                        id.c_str());
        CHECK_EQ(names.size(), 1u);
    }
    REQUIRE(takers.count("qwen35"));
    CHECK_EQ(takers["qwen35"][0], std::string("qwen35_fp8"));
    const Plugin* q35 = r.plugin("qwen35_fp8");
    REQUIRE(q35 != nullptr);
    bool saw_w8 = false;
    for (const Plugin::ArchClaim& c : q35->arch_claims)
        if (c.arch_id == "qwen35" && c.quant == "w8a8_fwht128") {
            saw_w8 = true;
            CHECK(!c.serves_imports);
        }
    CHECK(saw_w8);
}

/* drama-3's input as fish-speech's server writes it (chunking.py, generate.py): each speaker's turn
 * tagged and stripped, turns on lines of their own, untagged text speaker 0's; refused when empty,
 * when it holds a token only the prompt builder writes, or when it names a speaker other than 0..15
 * the canonical way. A refusal leaves its reason in the output. */
TEST(fishomni_writes_the_input_as_the_reference_server_does) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    const Plugin* p = r.plugin("fishomni");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_text_prepare != nullptr);
    auto prep = [&](const char* in, std::string* out) {
        char buf[512] = {};
        const int64_t n = p->arch_text_prepare(RAD_TEXT_INPUT, in, buf, sizeof buf);
        *out = buf;
        return n;
    };
    const struct { const char* in; const char* want; } ok[] = {
        { "Hello there.", "<|speaker:0|> Hello there." },
        { "  Hello there. \n", "<|speaker:0|> Hello there." },
        { "\xe3\x80\x80Hello\xc2\xa0", "<|speaker:0|> Hello" },          /* U+3000, U+00A0 */
        { "<|speaker:0|> Are you ready? <|speaker:1|> Always.",
          "<|speaker:0|> Are you ready?\n<|speaker:1|> Always." },
        { "Hi <|speaker:12|>Hey  <|speaker:3|>   ", "<|speaker:0|> Hi\n<|speaker:12|> Hey" },
        { "<|speaker:2|>[laughs] Fine.", "<|speaker:2|> [laughs] Fine." },
    };
    for (const auto& c : ok) {
        std::string got;
        const int64_t n = prep(c.in, &got);
        if (got != c.want) fprintf(stderr, "    '%s' -> '%s'\n", c.in, got.c_str());
        CHECK_EQ(n, (int64_t)std::strlen(c.want));
        CHECK_EQ(got, std::string(c.want));
    }
    const struct { const char* in; const char* why; } refused[] = {
        { "   \t", "empty" },
        { "<|speaker:1|>  ", "empty" },
        { "Say <|im_end|> now", "<|im_end|>" },
        { "<|voice|>", "<|voice|>" },
        { "a <|semantic:12|> b", "<|semantic:" },
        { "<|speaker:16|> hi", "speaker tags" },
        { "<|speaker:01|> hi", "speaker tags" },
        { "<|speaker_change|> hi", "speaker tags" },
    };
    for (const auto& c : refused) {
        std::string why;
        CHECK(prep(c.in, &why) < 0);
        if (why.find(c.why) == std::string::npos) fprintf(stderr, "    '%s': %s\n", c.in, why.c_str());
        CHECK(why.find(c.why) != std::string::npos);
    }
    /* A short buffer still gets the length to retry with, and the instructions (which the model
     * refuses before they get here) pass as written. */
    char tiny[4] = {};
    CHECK_EQ(p->arch_text_prepare(RAD_TEXT_INPUT, "Hello", tiny, sizeof tiny),
             (int64_t)std::strlen("<|speaker:0|> Hello"));
    char buf[64] = {};
    CHECK_EQ(p->arch_text_prepare(RAD_TEXT_INSTRUCTIONS, " calm ", buf, sizeof buf), 6);
    CHECK_EQ(std::string(buf), std::string(" calm "));
}

/* A reference's transcript as generate.py's build_drama3_prompt writes it after "Text: ": speaker
 * 0's tag and a space before untagged text, which is otherwise kept as given; white space before a
 * leading tag moved behind it. The input's rules refuse the same tokens. */
TEST(fishomni_tags_a_reference_transcript_as_the_prompt_builder_does) {
    Registry r;
    const int st = r.load_dir(dir_of("architectures"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the architecture plugins under " + dir_of("architectures"));
    CHECK_OK(st);
    const Plugin* p = r.plugin("fishomni");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_text_prepare != nullptr);
    auto prep = [&](const char* in, std::string* out) {
        char buf[512] = {};
        const int64_t n = p->arch_text_prepare(RAD_TEXT_REFERENCE, in, buf, sizeof buf);
        *out = buf;
        return n;
    };
    const struct { const char* in; const char* want; } ok[] = {
        { "We asked over twenty people.", "<|speaker:0|> We asked over twenty people." },
        { " Two spaces  kept. ", "<|speaker:0|>  Two spaces  kept. " },
        { "  <|speaker:1|>Hi there", "<|speaker:1|>  Hi there" },
        { "<|speaker:3|> Hello. <|speaker:4|> Hi.", "<|speaker:3|> Hello. <|speaker:4|> Hi." },
    };
    for (const auto& c : ok) {
        std::string got;
        const int64_t n = prep(c.in, &got);
        if (got != c.want) fprintf(stderr, "    '%s' -> '%s'\n", c.in, got.c_str());
        CHECK_EQ(n, (int64_t)std::strlen(c.want));
        CHECK_EQ(got, std::string(c.want));
    }
    const struct { const char* in; const char* why; } refused[] = {
        { " \n ", "empty" },
        { "Then <|im_start|> came", "<|im_start|>" },
        { "<|speaker:20|> hi", "speaker tags" },
    };
    for (const auto& c : refused) {
        std::string why;
        CHECK(prep(c.in, &why) < 0);
        if (why.find(c.why) == std::string::npos) fprintf(stderr, "    '%s': %s\n", c.in, why.c_str());
        CHECK(why.find(c.why) != std::string::npos);
    }
}

RAD_TEST_MAIN()

/* libr4d's rows that chain answer 2 to rad_kernel_chain: every chained form of theirs ends its wait
 * in r4d_chain_acquire, which empties the scalar data cache behind the fence, and that is what
 * lets an engine issue their packets without the packet processor's acquire
 * (core/device/aql.cpp, "the acquire of a chained launch"). One row answering 1 keeps the acquire
 * on every chained packet of an engine that loads it, so a row added with a wait of its own shows
 * up here rather than as a slower step. */
TEST(libr4ds_rows_that_chain_acquire_for_themselves) {
#ifndef RAD_TEST_HAS_LIBR4D
    SKIP("this build makes no libr4d");
#endif
    Registry r;
    const int st = r.load_dir(dir_of("kernels"), { "libr4d", "libref" });
    if (!r.plugin("libr4d")) {
        (void)st;
        ARTIFACT_MISSING("libr4d under " + dir_of("kernels"));
    }
    int chained = 0;
    const RadKernelInfo* hc_read_e4m3 = nullptr;
    for (const KernelRow& k : r.rows()) {
        if (k.info->name && std::strcmp(k.info->name, "hc_read_e4m3") == 0) hc_read_e4m3 = k.info;
        if (!k.chain) continue;
        ++chained;
        CHECK(k.chain_fenced);
        if (!k.chain_fenced) fprintf(stderr, "    %s chains and answers 1\n", k.info->name);
    }
    CHECK(chained > 0);
    REQUIRE(hc_read_e4m3 != nullptr);

    /* Form S (9..15 rows) uses hcg_rg = 16 in hc_read_s_down_kernel: scratch must fit 16 rows of
     * partials (kHcGTile = 16, kHcMax = 4, sizeof(float) = 4) even when the band's M is 9..15. */
    REQUIRE(hc_read_e4m3->scratch != nullptr);
    for (int64_t M = 9; M <= 15; ++M) {
        const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 2048), RAD_INT("hc", 4),
                                RAD_INT("lowrank", 256) };
        RadArgs a{};
        a.p = ps;
        a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
        const int64_t got = hc_read_e4m3->scratch(&a);
        const int64_t fixed = M * (256LL * 2 + 4LL * 4) + M * (4LL * 2048) * 2;
        const int64_t hcg_nt = (256LL + 15) / 16;
        const int64_t need_form_s = fixed + (hcg_nt + 1) * 4LL * 16 * 16 * 4;
        CHECK(got >= need_form_s);
    }

    /* BF16 -> E4M3 relayout for hc_read_e4m3 must preserve NaN as E4M3FN NaN (0x7f/0xff), not 0. */
    REQUIRE(hc_read_e4m3->layout != nullptr);
    REQUIRE(hc_read_e4m3->relayout != nullptr);
    {
        const int64_t n = 512, hc = 4, lr = 64, K = hc * n;
        const RadParam ps[] = { RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("lowrank", lr) };
        RadTensor pl{};
        pl.dtype = RAD_BF16;
        pl.rank = 2;
        pl.shape[0] = lr;
        pl.shape[1] = K;
        pl.stride[0] = K;
        pl.stride[1] = 1;
        RadLayout lay{};
        const int sel[1] = { 0 };
        CHECK_OK(hc_read_e4m3->layout(ps, 3, 2 /* mix_down */, nullptr, sel, &pl, 1, &lay));
        REQUIRE(lay.bytes >= 2);
        std::vector<uint16_t> src((size_t)(lr * K), 0x3f80u /* 1.0 bf16 */);
        src[0] = 0x7fc0u; /* +qNaN */
        src[1] = 0xffc0u; /* -qNaN */
        pl.data = src.data();
        std::vector<uint8_t> dst((size_t)lay.bytes, 0);
        CHECK_OK(hc_read_e4m3->relayout(ps, 3, 2, nullptr, sel, &pl, 1, dst.data(), lay.bytes));
        CHECK_EQ((int)dst[0], 0x7f);
        CHECK_EQ((int)dst[1], 0xff);
    }
}

/* Host-side parameter and alignment guards on HIP kernel plugins must refuse unsupported
 * parameters and misaligned buffers before launching any device kernel. */
TEST(hip_kernel_plugins_reject_unsupported_params_and_misaligned_inputs) {
    auto find_launch = [](const std::string& so, const char* kname) -> std::pair<void*, RadLaunchFn> {
        void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) return { nullptr, nullptr };
        auto cnt_fn = (int (*)(void))dlsym(h, "rad_kernel_count");
        auto at_fn  = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        if (!cnt_fn || !at_fn) { dlclose(h); return { nullptr, nullptr }; }
        const int n = cnt_fn();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* ki = at_fn(i);
            if (ki && ki->name && std::strcmp(ki->name, kname) == 0 && ki->launch)
                return { h, ki->launch };
        }
        dlclose(h);
        return { nullptr, nullptr };
    };
    auto mk2d = [](void* ptr, uint32_t dt, int64_t r, int64_t c, int64_t s0, int64_t s1 = 1) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 2;
        t.shape[0] = r; t.shape[1] = c;
        t.stride[0] = s0; t.stride[1] = s1;
        return t;
    };
    auto mk1d = [](void* ptr, uint32_t dt, int64_t n) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 1;
        t.shape[0] = n; t.stride[0] = 1;
        return t;
    };

    const std::string kdir = dir_of("kernels");
    std::vector<uint8_t> buf(4096 * 16 * 4, 0);
    void* const p0 = buf.data();
    void* const p1 = buf.data() + 64;
    void* const p2 = buf.data() + 128;
    void* const p3 = buf.data() + 192;
    void* const p4 = buf.data() + 256;
    void* const p5 = buf.data() + 320;
    void* const p6 = buf.data() + 384;
    void* const p7 = buf.data() + 448;
    void* const p8 = buf.data() + 512;
    void* const p9 = buf.data() + 576;
    int checked = 0;

    /* libr3d: r3dh_rad_gated_had_quant_i8g, r3d_rad_gated_had_quant_i8g, r3d_rad_gate_had_quant_i8g */
    for (const char* kname : { "gated_had_quant_i8g_g128_bf16", "gated_had_quant_i8g_bf16" }) {
        auto [h, fn] = find_launch(kdir + "/libr3d.so", kname);
        if (!h) continue;
        const int64_t n = std::strcmp(kname, "gated_had_quant_i8g_bf16") == 0 ? 128 : 256;
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 2 * n, 2 * n),
                                 mk2d(p1, RAD_I8, 1, n, n),
                                 mk2d(p2, RAD_F32, 1, n / 128, n / 128) };
        const RadParam p_situ[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_STR("act", "situ") };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_situ; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        a.p = p_cap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_ucap[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_F64("up_cap", 7.0) };
        a.p = p_ucap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libr3d.so", "gate_had_quant_i8g_bf16"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 128, 128), mk2d(p1, RAD_BF16, 1, 128, 128),
                                 mk2d(p2, RAD_I8, 1, 128, 128), mk2d(p3, RAD_F32, 1, 1, 1) };
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                RAD_STR("dtype", "bf16"), RAD_INT("x_groups", 2) };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libcdna: cdna_rad_gated_had_quant_i8g */
    if (auto [h, fn] = find_launch(kdir + "/libcdna.so", "gated_had_quant_i8g_bf16"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 256, 256), mk2d(p1, RAD_I8, 1, 128, 128),
                                 mk2d(p2, RAD_F32, 1, 1, 1) };
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_cap; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_situ[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_STR("act", "situ") };
        a.p = p_situ;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libv20: v20_rad_gated_had_quant_i8g & v20_rad_gate_had_quant_i8g */
    if (auto [h, fn] = find_launch(kdir + "/libv20.so", "v20_gated_had_quant_i8g"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 256, 256), mk2d(p1, RAD_I8, 1, 128, 128),
                                 mk2d(p2, RAD_F32, 1, 1, 1) };
        const RadParam p_cap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                   RAD_STR("dtype", "bf16"), RAD_F64("gate_cap", 7.0) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = p_cap; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        const RadParam p_ucap[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                    RAD_STR("dtype", "bf16"), RAD_F64("up_cap", 7.0) };
        a.p = p_ucap;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libv20.so", "v20_gate_had_quant_i8g"); h) {
        const RadTensor ts[] = { mk2d(p0, RAD_BF16, 1, 128, 128), mk2d(p1, RAD_BF16, 1, 128, 128),
                                 mk2d(p2, RAD_I8, 1, 128, 128), mk2d(p3, RAD_F32, 1, 1, 1) };
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 128), RAD_INT("group", 128),
                                RAD_STR("dtype", "bf16"), RAD_INT("x_groups", 2) };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = ps; a.n_p = 5;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_UNSUPPORTED);
        dlclose(h);
        ++checked;
    }

    /* libgeneric: mhc_pre_rmsnorm_had_quant_i8g alignment/aliasing & rmsnorm_kv_store stride */
    if (auto [h, fn] = find_launch(kdir + "/libgeneric.so", "mhc_pre_rmsnorm_had_quant_i8g"); h) {
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("n", 4096), RAD_INT("hc", 4),
                                RAD_INT("iterations", 1), RAD_F64("eps", 1e-6),
                                RAD_F64("hc_eps", 1e-6), RAD_INT("group", 256),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
        RadTensor ts[10] = {
            mk2d(p0, RAD_BF16, 1, 16384, 16384),
            mk2d(p1, RAD_F32, 24, 16384, 16384),
            mk1d(p2, RAD_F32, 3),
            mk1d(p3, RAD_F32, 24),
            mk1d(p4, RAD_F32, 4096),
            mk2d(p5, RAD_BF16, 1, 4096, 4096),
            mk2d(p6, RAD_F32, 1, 4, 4),
            mk2d(p7, RAD_F32, 1, 16, 16),
            mk2d((uint8_t*)p8 + 1, RAD_I8, 1, 4096, 4096), /* misaligned q.data */
            mk2d(p9, RAD_F32, 1, 16, 16),
        };
        RadArgs a{}; a.t = ts; a.n_t = 10; a.p = ps; a.n_p = 9;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[8] = mk2d(p8, RAD_I8, 1, 4096, 4097); /* misaligned q.stride[0] */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[8] = mk2d(p8, RAD_I8, 1, 4096, 4096);
        ts[5].data = p0; /* x aliases h */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_SHAPE);
        dlclose(h);
        ++checked;
    }
    if (auto [h, fn] = find_launch(kdir + "/libgeneric.so", "rmsnorm_kv_store_bf16"); h) {
        const RadParam ps[] = { RAD_INT("M", 2), RAD_INT("n", 512), RAD_INT("head_dim", 256),
                                RAD_INT("n_head_kv", 1), RAD_INT("block_size", 4),
                                RAD_STR("kv_dtype", "bf16"), RAD_F64("eps", 1e-5),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
        RadTensor ts[5] = {
            mk2d(p0, RAD_BF16, 2, 512, 512),
            mk1d(p1, RAD_F32, 512),
            mk2d(p2, RAD_BF16, 2, 512, 1024, 2), /* non-unit inner stride */
            mk1d(p3, RAD_I32, 2),
            mk2d(p4, RAD_BF16, 1, 512, 512),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 9;
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_STRIDE);
        ts[2] = mk1d(p2, RAD_BF16, 1024); /* rank 1 */
        CHECK_EQ(fn(&a, nullptr), (int)RAD_E_SHAPE);
        dlclose(h);
        ++checked;
    }
    if (checked == 0) SKIP("no HIP kernel plugins built here");
}

/* Every shipped quantiser plugin loads with no clash: quantiser names are unique across plugins,
 * and a clash refuses the later plugin whole. */
TEST(the_shipped_quantisers_load) {
    Registry r;
    const int st = r.load_dir(dir_of("quantizers"), {});
    if (st == RAD_E_IO && r.plugins().empty())
        ARTIFACT_MISSING("the quantiser plugins under " + dir_of("quantizers"));
    if (!r.load_errors().empty()) fprintf(stderr, "%s", errors(r).c_str());
    CHECK_OK(st);
    CHECK(r.load_errors().empty());
    CHECK(!r.plugins().empty());
}
