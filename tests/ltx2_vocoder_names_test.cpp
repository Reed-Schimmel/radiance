/* ltx2_vocoder_names_test.cpp -- the names LTX-2's two vocoders declare their weights under,
 * asserted against the recording builder of arch_fakes.h: the names its baked containers hold. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"

#include <map>
#include <set>
#include <string>

/* Only voc_declare is exercised; the rest of the plugin is not. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/ltx2/ltx2.cpp"
#pragma GCC diagnostic pop

extern "C" int rad_declare_video_generator(RadBuilder*, const RadVideoGenDecl*) { return RAD_OK; }

namespace {

/* The two vocoders as declare_audio calls them: the root they are declared under, the
 * checkpoint's, the suffix of their config's keys, the rate of their input rows in mel frames of
 * the audio VAE's output, and their upsampling stages. */
struct Vocoder { const char *dn, *src, *cfg; int64_t mult; int stages; };
const Vocoder kVocoders[] = { { "voc", "vocoder.vocoder", "", 1, 6 },
                              { "bwe", "vocoder.bwe_generator", "bwe_", 2, 5 } };

/* Their config. The stage counts are the release's, as the baked containers' names say
 * (upsamplers 0..5 and 0..4); the width, the rates and the kernels only size the buffers. */
MetaKV vocoder_config() {
    RadModelMeta base{};
    MetaKV meta(base);
    meta.set("vocoder.hidden_channels", "1024")
        .set("vocoder.upsample_factors", "[2,2,2,2,2,5]")
        .set("vocoder.upsample_kernel_sizes", "[4,4,4,4,4,11]")
        .set("vocoder.resnet_kernel_sizes", "[3,7,11]")
        .set("vocoder.resnet_dilations", "[1,3,5,1,3,5,1,3,5]")
        .set("vocoder.bwe_hidden_channels", "1024")
        .set("vocoder.bwe_upsample_factors", "[2,2,4,3,5]")
        .set("vocoder.bwe_upsample_kernel_sizes", "[4,4,8,7,11]")
        .set("vocoder.bwe_resnet_kernel_sizes", "[3,7,11]")
        .set("vocoder.bwe_resnet_dilations", "[1,3,5,1,3,5,1,3,5]");
    return meta;
}

/* The names a container baked before 2.5.0 holds for a vocoder of `stages` upsamplers: 2.4.1's,
 * every weight under its checkpoint module's own name, from the vocoder's declared root. */
std::set<std::string> baked_names(const char* dn, int stages) {
    const std::string d = dn;
    const std::string act[] = { "act.alpha", "act.beta", "upsample.filter", "downsample.filter" };
    const std::string conv[] = { "weight", "bias" };
    std::set<std::string> out = { d + ".conv_in.weight", d + ".conv_in.bias", d + ".conv_out.weight" };
    for (const std::string& a : act) out.insert(d + ".act_out." + a);
    for (int s = 0; s < stages; ++s)
        for (const std::string& c : conv) out.insert(d + ".upsamplers." + std::to_string(s) + "." + c);
    /* Three resnets a stage, three dilations each, the resnet index flat. */
    for (int ri = 0; ri < 3 * stages; ++ri)
        for (int dil = 0; dil < 3; ++dil) {
            const std::string r = d + ".resnets." + std::to_string(ri), e = "." + std::to_string(dil) + ".";
            for (const std::string& a : act) {
                out.insert(r + ".acts1" + e + a);
                out.insert(r + ".acts2" + e + a);
            }
            for (const std::string& c : conv) {
                out.insert(r + ".convs1" + e + c);
                out.insert(r + ".convs2" + e + c);
            }
        }
    return out;
}
}

/* The declared names are the container schema. 2.5.0 moved the vocoders onto the shared BigVGAN
 * block and renamed them after it (voc.s0.up.weight, voc.s0.amp0.d0.act1.alpha), which no container
 * baked before it holds: those hold 2.4.1's names, and those are what has to be declared. */
TEST(ltx2_vocoders_declare_the_weight_names_baked_containers_hold) {
    auto meta = vocoder_config();
    ltx2::Model m{};
    m.maxA = 4;
    RadBuilder b;
    for (const Vocoder& v : kVocoders) {
        const rad_buf in = rad::arch::decl_b(&b, (std::string(v.dn) + ".mel").c_str(), RAD_F32,
                                             { ltx2::mel_frames(m.maxA) * v.mult, 2 * ltx2::kMel });
        REQUIRE_EQ(ltx2::voc_declare(&b, meta.meta(), m, v.mult == 1 ? m.voc : m.bwe, v.dn, v.src,
                                     v.cfg, v.mult, in), RAD_OK);
    }
    CHECK(b.asked_undeclared.empty());

    /* Every vocoder weight, and the checkpoint tensor each is mapped from. */
    std::set<std::string> declared;
    for (const auto& w : b.weights)
        if (w.name.rfind("voc.", 0) == 0 || w.name.rfind("bwe.", 0) == 0) declared.insert(w.name);
    REQUIRE_EQ(declared.size(), b.weights.size());
    std::map<std::string, std::string> ckpt_of;
    for (const auto& mp : b.maps) {
        REQUIRE_EQ(mp.src.size(), size_t(1));
        ckpt_of.emplace(mp.declared, mp.src[0]);
    }

    /* Verbatim from a published container's list: every family, both vocoders. */
    for (const char* n : { "voc.conv_in.weight", "voc.conv_in.bias", "voc.conv_out.weight",
                           "voc.upsamplers.0.weight", "voc.upsamplers.5.bias",
                           "voc.resnets.0.acts1.0.act.alpha", "voc.resnets.5.acts1.2.upsample.filter",
                           "voc.resnets.11.acts2.1.act.beta", "voc.resnets.17.acts2.2.downsample.filter",
                           "voc.resnets.0.convs1.0.weight", "voc.resnets.10.convs2.1.bias",
                           "voc.resnets.17.convs2.2.bias", "voc.act_out.act.alpha",
                           "voc.act_out.act.beta", "voc.act_out.upsample.filter",
                           "voc.act_out.downsample.filter",
                           "bwe.conv_in.weight", "bwe.conv_in.bias", "bwe.conv_out.weight",
                           "bwe.upsamplers.0.weight", "bwe.upsamplers.4.bias",
                           "bwe.resnets.0.acts1.0.act.alpha", "bwe.resnets.7.acts1.2.act.beta",
                           "bwe.resnets.14.acts2.2.act.alpha", "bwe.resnets.14.acts2.2.downsample.filter",
                           "bwe.resnets.0.convs1.0.bias", "bwe.resnets.14.convs2.2.weight",
                           "bwe.act_out.act.alpha", "bwe.act_out.act.beta",
                           "bwe.act_out.upsample.filter", "bwe.act_out.downsample.filter" })
        CHECK(declared.count(n) == 1);

    /* All of a container's names and no other, each on the checkpoint module of the same path. */
    for (const Vocoder& v : kVocoders) {
        const std::string root = std::string(v.dn) + ".";
        const std::set<std::string> held = baked_names(v.dn, v.stages);
        size_t n = 0;
        for (const std::string& name : declared) {
            if (name.compare(0, root.size(), root) != 0) continue;
            ++n;
            CHECK(held.count(name) == 1);
            CHECK_EQ(ckpt_of[name], v.src + ("." + name.substr(root.size())));
            /* The shared block's own names must not leak in. */
            CHECK(name.compare(0, root.size() + 1, root + "s") != 0);  /* s<S>.up, s<S>.amp<J>.d<D> */
        }
        /* ... nor its final activation: act_out.alpha, act_out.up. */
        CHECK(declared.count(root + "act_out.alpha") == 0);
        CHECK(declared.count(root + "act_out.up") == 0);
        CHECK_EQ(n, held.size());
    }
}

RAD_TEST_MAIN()
