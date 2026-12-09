/* readout_decision_test.cpp -- /v1/systemone on a decision readout container, end to end on the CPU.
 *
 * A tiny qwen35 (tests/tiny_model.h) with a 255-row readout and decision_config.json in GLiDE's
 * layout, converted with `--arch readout --set decision.type=readout` and served by the radiance
 * binary on the host backend; once plain, once with GLiDE's recurrent depth (a `midloop` block of
 * two layers run twice). The answers are checked against tests/data/golden/readout_tiny.json,
 * GLiDE's own code (glide/model.py's network and readout, glide/recurrent.py, glide/prompt.py)
 * over transformers' forward pass in float32, made by tests/gen/mkreadoutgolden.py from the
 * directories this test writes (RAD_E2E_KEEP=1 keeps them). The golden carries the weights'
 * hashes, so a golden for other weights is refused by name.
 *
 * What one run covers: rad-convert reading decision_config.json and adding readout.safetensors;
 * GLiDE's prompt for each question type; one engine request a question on the embedding path; the
 * full-attention layers read both ways and the delta net from a zero state; the recurrent block;
 * the readout through the pooled row, the temperature and GLiDE's answer form; then /v1/decisions,
 * the capability report and the refusals.
 */
#include "decision_e2e.h"

#include <sys/stat.h>

#include <cmath>
#include <cstdlib>
#include <fstream>

using namespace decision_e2e;

namespace {

/* GLiDE's answer codes are 255 single tokens of its vocabulary; any 255 words serve the prompt. */
json readout_codes() {
    json codes = json::array();
    for (char c = 'A'; c <= 'Z'; ++c) codes.push_back(std::string(1, c));
    for (char a = 'A'; codes.size() < 255; ++a)
        for (char b = 'A'; b <= 'Z' && codes.size() < 255; ++b) codes.push_back(std::string{ a, b });
    return codes;
}

/* The tiny release: tiny_model.h's qwen35 at six layers (full attention every second), a readout
 * of 255 rows at unit gain, a temperature that is not one, and `midloop` over layers 2..3 when
 * asked. */
bool write_tiny_readout(const std::string& dir, uint64_t seed, bool midloop) {
    tiny::Qwen35 s;
    s.seed = seed;
    s.layers = 6;
    if (!tiny::write_qwen35(dir, s)) return false;
    tiny::Rng r(seed + 300);
    if (!tiny::write_safetensors(dir + "/readout.safetensors",
                                 { tiny::linear("weight", 255, s.hidden, r, 4.0f) }))
        return false;
    json c;
    c["format_version"] = 1;
    c["attention_mode"] = "noncausal_full_attention";
    c["pooling"] = "last";
    c["prompt_format"] = "quick-empty-think-medium-v1";
    c["codes"] = readout_codes();
    c["temperature"] = 0.8;
    if (midloop)
        c["midloop"] = { { "conv", "A" }, { "strategy", "euler" }, { "gamma", 1.0 }, { "a", 2 },
                         { "b", 3 }, { "blocks", json::array({ json::array({ 2, 3 }) }) },
                         { "n_gate", 0 }, { "n_lora", 0 }, { "passes", 2 } };
    c["model_name"] = "glide-tiny";
    return tiny::write_text(dir + "/decision_config.json", c.dump(2));
}

double prob(const json& a, const std::string& key) {
    return a.at("type") == "noul" ? (key == "true" ? a.at("noul").get<double>()
                                                   : 1.0 - a.at("noul").get<double>())
                                  : a.at("probabilities").at(key).get<double>();
}

/* One variant: convert, serve, and compare every question with the golden's. */
void check_variant(const std::string& name, bool midloop) {
    const bool keep = std::getenv("RAD_E2E_KEEP") != nullptr;
    tiny::TempDir dir{ "readout", keep };
    REQUIRE(dir.ok());
    const std::string ck = dir / ("readout-" + name);
    REQUIRE_EQ(mkdir(ck.c_str(), 0755), 0);
    REQUIRE(write_tiny_readout(ck, 11, midloop));
    if (keep) fprintf(stderr, "    the tiny %s readout is kept at %s (tests/gen/mkreadoutgolden.py)\n",
                      name.c_str(), ck.c_str());

    const std::string rad = dir / ("readout-" + name + ".rad");
    std::string log;
    const int st = tiny::run({ RAD_E2E_CONVERT, ck, "-o", rad, "--arch", "readout", "--set",
                               "decision.type=readout" },
                             engine_env(), &log, 300);
    if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
    REQUIRE_EQ(st, 0);
    CHECK(log.find("readout  template glide, temperature 0.8") != std::string::npos);
    CHECK((log.find("midloop 2-3") != std::string::npos) == midloop);

    std::ifstream gf(RAD_READOUT_GOLDEN);
    if (!gf.is_open())
        fprintf(stderr, "    no golden at %s: run this test with RAD_E2E_KEEP=1, then "
                        "tests/gen/mkreadoutgolden.py on the kept directories\n", RAD_READOUT_GOLDEN);
    REQUIRE(gf.is_open());
    const json gold = json::parse(gf).at(name);
    const std::string wf = hex16(fnv1a(ck + "/model.safetensors"));
    const std::string rf = hex16(fnv1a(ck + "/readout.safetensors"));
    if (gold["weights_fnv"] != wf || gold["readout_fnv"] != rf)
        fprintf(stderr, "    the golden was made from other weights (%s / %s here): regenerate "
                        "it with tests/gen/mkreadoutgolden.py\n", wf.c_str(), rf.c_str());
    REQUIRE(gold["weights_fnv"] == wf && gold["readout_fnv"] == rf);

    Server s;
    REQUIRE(s.start(rad, { "--max-num-seqs", "4", "--max-model-len", "2048",
                           "--max-num-batched-tokens", "2048" }, { "RADIANCE_LOG=debug" }));
    int status = 0;
    const json models = call(s.port, "GET", "/v1/models", json(), &status);
    CHECK_EQ(status, 200);
    CHECK(models["data"][0]["capabilities"]["decision"] == "readout");
    CHECK(models["data"][0]["capabilities"]["embedding"] == false);

    const json a = call(s.port, "POST", "/v1/systemone", gold["request"], &status);
    if (status != 200) fprintf(stderr, "    %s\n%s\n", a.dump().c_str(), tail(s.output()).c_str());
    REQUIRE_EQ(status, 200);
    CHECK_EQ(a["usage"]["input_tokens"].get<int64_t>(), gold["input_tokens"].get<int64_t>());
    const json& ans = a["answers"];
    double worst = 0.0;
    for (const auto& q : gold["answers"].items()) {
        REQUIRE(ans.contains(q.key()));
        const json& got = ans[q.key()];
        const json& want = q.value();
        CHECK(got["type"] == want["type"]);
        const json& keys = gold["keys"][q.key()];
        for (const auto& k : keys)
            worst = std::max(worst, std::fabs(prob(got, k.get<std::string>()) -
                                              prob(want, k.get<std::string>())));
        if (want["type"] == "choice") CHECK(got["choice"] == want["choice"]);
        if (want["type"] == "score") CHECK(got["score"] == want["score"]);
    }
    /* bf16 through the trunk against the release in float32. */
    fprintf(stderr, "    %s: largest probability difference from the release: %.4f\n",
            name.c_str(), worst);
    CHECK(worst < 0.03);
    /* The tiny model's answers hardly tell causal attention from the whole-prompt form, so the
     * graph is checked too: the full-attention layers resolved `attn_dense` (a layer form that
     * declared none read every prompt causally). */
    CHECK(s.output().find("attn_dense") != std::string::npos);

    /* The LiteLLM spelling; the same request again gives the same answers (no prefix cache). */
    const json d = call(s.port, "POST", "/v1/decisions", gold["request"], &status);
    CHECK_EQ(status, 200);
    CHECK(d["answers"] == ans);

    /* The refusals: an embedding call, an unknown question type, more options than codes, and a
     * picture in the state (no tower in this container). */
    call(s.port, "POST", "/v1/embeddings", json{ { "input", "x" } }, &status);
    CHECK_EQ(status, 501);
    json bad = gold["request"];
    bad["questions"] = { { "q", { { "type", "rank" } } } };
    call(s.port, "POST", "/v1/systemone", bad, &status);
    CHECK_EQ(status, 400);
    json many = gold["request"];
    json crit = json::object();
    for (int i = 0; i < 256; ++i) crit["o" + std::to_string(i)] = nullptr;
    many["questions"] = { { "q", { { "type", "choice" }, { "criteria", crit } } } };
    call(s.port, "POST", "/v1/systemone", many, &status);
    CHECK_EQ(status, 400);
    json img = gold["request"];
    img["state"] = json::array({ { { "type", "image_url" },
                                   { "image_url", { { "url", "data:image/png;base64,AAAA" } } } } });
    call(s.port, "POST", "/v1/systemone", img, &status);
    CHECK_EQ(status, 501);

    CHECK_EQ(s.stop(), 0);
}

}  /* namespace */

TEST(a_readout_container_answers_as_glide_does) { check_variant("plain", false); }

TEST(a_readout_container_with_recurrent_depth_answers_as_glide_does) {
    check_variant("midloop", true);
}

/* A container that keeps its qwen35 id would load the trunk with no readout, so the convert
 * refuses it, as it refuses a decision_config.json in a mode this plugin does not serve. */
TEST(a_readout_convert_without_its_plugin_or_mode_is_refused) {
    tiny::TempDir dir{ "readout" };
    REQUIRE(dir.ok());
    const std::string ck = dir / "readout-tiny";
    REQUIRE_EQ(mkdir(ck.c_str(), 0755), 0);
    REQUIRE(write_tiny_readout(ck, 11, false));
    std::string log;
    const int st = tiny::run({ RAD_E2E_CONVERT, ck, "-o", dir / "no-arch.rad", "--set",
                               "decision.type=readout" }, engine_env(), &log, 300);
    CHECK(st != 0);
    CHECK(log.find("--arch readout") != std::string::npos);
    std::ifstream cf(ck + "/decision_config.json");
    json c = json::parse(cf);
    c["attention_mode"] = "causal";
    REQUIRE(tiny::write_text(ck + "/decision_config.json", c.dump(2)));
    log.clear();
    const int st2 = tiny::run({ RAD_E2E_CONVERT, ck, "-o", dir / "causal.rad", "--arch", "readout",
                                "--set", "decision.type=readout" }, engine_env(), &log, 300);
    CHECK(st2 != 0);
    CHECK(log.find("noncausal_full_attention") != std::string::npos);
    /* Adjudex 0.8B v7's mode is refused by name (a per-request prefix length and a masked
     * attention are not served). */
    c["attention_mode"] = "block_bidirectional";
    REQUIRE(tiny::write_text(ck + "/decision_config.json", c.dump(2)));
    log.clear();
    const int st3 = tiny::run({ RAD_E2E_CONVERT, ck, "-o", dir / "block.rad", "--arch", "readout",
                                "--set", "decision.type=readout" }, engine_env(), &log, 300);
    CHECK(st3 != 0);
    CHECK(log.find("\"block_bidirectional\"") != std::string::npos);
}

RAD_TEST_MAIN()
