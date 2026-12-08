/* readout_test.cpp -- the readout requests and GLiDE's template (core/server/readout.h,
 * readout_glide.cpp). tests/readout_decision_test.cpp checks the whole path against GLiDE's own
 * model code.
 *
 * The expected prompts are what the release's own prompt code writes for the fixture's request,
 * its chat template rendered as the release's tokenizer renders it (readout_fixture.h).
 */
#include "readout_fixture.h"

namespace rad {
namespace server {
extern const ReadoutTemplate kReadoutGlide;
}
}

/* Naming the template links its file, whose static initialiser registers it. */
TEST(glide_template_is_registered) {
    CHECK_EQ(std::string(kReadoutGlide.name), std::string("glide"));
}

/* glide/prompt.py's Prompter.text, its options_for and as_text; the wrapper GLiDE's tokenizer
 * renders at enable_thinking, reasoning_effort medium, and the "(" the readout is read at. */
TEST(glide_prompts_are_the_releases) {
    ReadoutRequest r;
    ApiError e;
    REQUIRE_EQ(parse(kRequest, settings("glide"), &r, &e), RAD_OK);
    REQUIRE_EQ(r.questions.size(), (size_t)3);
    const std::string head = "<|im_start|>user\nContext:\n{\"customer\": \"Ana\", \"note\": \"Parcel "
                             "late, box crushed.\\n\"}\n\nQuestion: ";
    const std::string tail = "\n\nThink it through briefly, then answer with the option letter "
                             "only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: (";
    CHECK_EQ(text(*find(r, "refund")), head + "Does the customer ask for money back?\n\nOptions:\n"
                                       "(A) true: Asks for a refund\n(B) false: No" + tail);
    CHECK_EQ(text(*find(r, "team")), head + "task: route\nteams: [\"a\", \"b\"]\n\nOptions:\n"
                                     "(A) shipping: Delivery problems\n(B) billing\n(C) x_y\n(D) n: 3" + tail);
    CHECK_EQ(text(*find(r, "tone")), head + "\n\nOptions:\n(A) 0: Calm\n(B) 1: Annoyed\n(C) 2: Angry" + tail);
    CHECK(find(r, "refund")->keys == std::vector<std::string>({ "true", "false" }));
    int64_t n = 0;
    for (const ReadoutQuestion& q : r.questions) n += (int64_t)q.tokens.size();
    CHECK_EQ(r.input_tokens, n);
}

/* glide/model.py's _softmax and _answer: the temperature, the top option and its margin over the
 * second, a noul's distance from one half. */
TEST(glide_answers_are_the_releases) {
    ReadoutRequest r;
    ApiError e;
    const ReadoutSettings s = settings("glide", 0.5);
    REQUIRE_EQ(parse(kRequest, s, &r, &e), RAD_OK);
    std::vector<float> row(255, 99.0f);   /* past the options: never read */
    row[0] = 1.0f; row[1] = 0.5f; row[2] = 0.0f; row[3] = -1.0f;
    const double z = std::exp(2.0) + std::exp(1.0) + 1.0 + std::exp(-2.0);
    json a;
    REQUIRE_EQ(readout_answer(*find(r, "team"), row, s, &a, &e), RAD_OK);
    CHECK(a["type"] == "choice");
    CHECK(a["choice"] == "shipping");
    CHECK(std::fabs(a["probabilities"]["billing"].get<double>() - std::exp(1.0) / z) < 1e-12);
    CHECK(std::fabs(a["confidence"].get<double>() - (std::exp(2.0) - std::exp(1.0)) / z) < 1e-12);
    REQUIRE_EQ(readout_answer(*find(r, "refund"), row, s, &a, &e), RAD_OK);
    const double pt = std::exp(2.0) / (std::exp(2.0) + std::exp(1.0));
    CHECK(std::fabs(a["noul"].get<double>() - pt) < 1e-12);
    CHECK(std::fabs(a["confidence"].get<double>() - std::fabs(pt - 0.5) * 2.0) < 1e-12);
    REQUIRE_EQ(readout_answer(*find(r, "tone"), row, s, &a, &e), RAD_OK);
    CHECK(a["type"] == "score");
    CHECK_EQ(a["score"].get<int64_t>(), (int64_t)0);
    CHECK(a.contains("expected_level"));
    row[1] = std::nanf("");
    CHECK(readout_answer(*find(r, "tone"), row, s, &a, &e) != RAD_OK);
}

/* What every template refuses before a prompt: no state, an unknown type, more options than codes,
 * a picture with no tower, a prompt past the step. */
TEST(readout_requests_are_refused_by_name) {
    ReadoutRequest r;
    ApiError e;
    const ReadoutSettings s = settings("glide");
    CHECK(parse(R"({"questions": {"q": {"type": "noul"}}})", s, &r, &e) != RAD_OK);
    CHECK(parse(R"({"state": "x", "questions": {"q": {"type": "rank"}}})", s, &r, &e) != RAD_OK);
    json many = json::parse(R"({"state": "x", "questions": {"q": {"type": "choice"}}})");
    for (int i = 0; i < 256; ++i) many["questions"]["q"]["criteria"]["o" + std::to_string(i)] = nullptr;
    CHECK(parse(many.dump(), s, &r, &e) != RAD_OK);
    CHECK(parse(R"({"state": [{"type": "image_url", "image_url": {"url": "data:,"}}],
                    "questions": {"q": {"type": "noul"}}})", s, &r, &e) == RAD_E_UNSUPPORTED);
    CHECK(parse(R"({"state": "x", "images": ["data:,"], "questions": {"q": {"type": "noul"}}})", s,
                &r, &e) == RAD_E_UNSUPPORTED);
    CHECK(parse(R"({"state": "x", "questions": {"q": {"type": "noul"}}})", s, &r, &e, 16) != RAD_OK);
    CHECK(e.code == "context_length_exceeded");
    CHECK(parse(R"({"state": "x", "questions": {"q": {"type": "noul"}}})", settings("other"), &r,
                &e) == RAD_E_UNSUPPORTED);
}

RAD_TEST_MAIN()
