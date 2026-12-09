/* readout_fixture.h -- a byte tokenizer and one request for the readout templates' tests
 * (readout_test.cpp, readout_<template>_test.cpp): every prompt decodes back to its exact text, so
 * each template's prompt is checked as text against what the release's own prompt code writes for
 * the same request.
 */
#pragma once

#include "rad_test.h"
#include "server/adapters/readout.h"
#include "server/adapters/readout_template.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <cmath>

using namespace rad;
using namespace rad::server;

namespace readout_fixture {

struct ByteTokenizer : ITokenizer {
    std::vector<int32_t> encode(const std::string& s, bool, bool) const override {
        std::vector<int32_t> v;
        for (unsigned char c : s) v.push_back(c);
        return v;
    }
    std::string token_bytes(int32_t id) const override { return std::string(1, (char)id); }
    std::string decode(const std::vector<int32_t>& t) const override {
        std::string s;
        for (int32_t x : t) s += (char)x;
        return s;
    }
    int32_t eos() const override { return 0; }
    int32_t bos() const override { return -1; }
    std::unique_ptr<IDetokenizer> detokenizer(const std::vector<std::string>&,
                                              const std::vector<std::string>&) const override {
        return nullptr;
    }
};

inline ReadoutSettings settings(const char* tmpl, double temperature = 1.0) {
    ReadoutSettings s;
    s.tmpl = tmpl;
    s.temperature = temperature;
    for (char c = 'A'; c <= 'Z'; ++c) s.codes.push_back(std::string(1, c));
    for (char a = 'A'; s.codes.size() < 255; ++a)
        for (char b = 'A'; b <= 'Z' && s.codes.size() < 255; ++b) s.codes.push_back(std::string{ a, b });
    return s;
}

inline int parse(const std::string& body, const ReadoutSettings& s, ReadoutRequest* r, ApiError* e,
          int64_t max_tokens = 1 << 20) {
    static ByteTokenizer tok;
    OaiDeps d;
    d.tok = &tok;
    OaiLimits l;
    l.model_id = "m";
    return parse_readout_request(body, d, l, "m", s, max_tokens, r, e);
}

inline std::string text(const ReadoutQuestion& q) { return ByteTokenizer().decode(q.tokens); }

/* One request for every template: a JSON state with a trailing newline in a string, a noul with
 * one criterion, a choice with a null, an empty and a non-string description and object
 * instructions, and a score with empty instructions. */
inline const char* const kRequest = R"({
  "state": {"customer": "Ana", "note": "Parcel late, box crushed.\n"},
  "questions": {
    "refund": {"type": "noul", "instructions": "Does the customer ask for money back?",
               "criteria": {"true": "Asks for a refund"}},
    "team": {"type": "choice", "instructions": {"task": "route", "teams": ["a", "b"]},
             "criteria": {"shipping": "Delivery problems", "billing": null, "x_y": "", "n": 3}},
    "tone": {"type": "score", "instructions": "", "criteria": ["Calm", "Annoyed", "Angry"]}
  }
})";

inline const ReadoutQuestion* find(const ReadoutRequest& r, const std::string& name) {
    for (const ReadoutQuestion& q : r.questions)
        if (q.name == name) return &q;
    return nullptr;
}

}  /* namespace readout_fixture */

using namespace readout_fixture;
