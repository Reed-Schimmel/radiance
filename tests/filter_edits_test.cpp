/* /v1/images/edits over an image filter (core/server/filter.cpp): the scale a target picks, the
 * size field and the model the answer names. The fake filter answers at once with a picture of
 * the size the request asks for. */
#include "server_fakes.h"
#include "gen/filter.h"
#include "mm/media.h"

namespace {

struct FakeFilter final : IImageFilter {
    gen::FilterInfo inf;
    int32_t scale = -1, width = -1, height = -1;
    FakeFilter() {
        inf.name = "fake-upscaler";
        inf.scale = 4;
        inf.scales = (1u << 1) | (1u << 2) | (1u << 4);
        inf.tile = 64;
        inf.max_pixels = 1 << 20;
    }
    const gen::FilterInfo& info() const override { return inf; }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string*) override {
        scale = r->scale ? r->scale : inf.scale;
        width = r->width;
        height = r->height;
        mm::FrameRGBA pic;
        gen::filter_out_size(*r, scale, &pic.w, &pic.h);
        pic.rgba.assign((size_t)pic.w * pic.h * 4, 255);
        r->ticket->set_picture(std::move(pic));
        r->ticket->finish(RAD_OK);
        return RAD_OK;
    }
    int64_t queued() const override { return 0; }
    int64_t running() const override { return 0; }
};

HttpRequest edit(const std::vector<uint8_t>& png, const char* field, const char* value) {
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/edits";
    q.form = { { "model", "", "", "pool-member" },
               { "image", "a.png", "image/png", std::string(png.begin(), png.end()) } };
    if (field) q.form.push_back({ field, "", "", value });
    return q;
}

}  /* namespace */

TEST(an_upscale_runs_the_smallest_scale_that_reaches_its_target) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    FakeFilter filter;
    Fixture fixture(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &filter;
    } });
    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);

    auto answer = fixture.srv->router().dispatch(edit(png, nullptr, nullptr));
    REQUIRE_EQ(answer.status, 200);
    json body = json::parse(answer.body);
    CHECK_EQ(filter.scale, 4);
    CHECK_EQ(body["size"], "48x28");
    CHECK_EQ(body["model"], "pool-member");

    answer = fixture.srv->router().dispatch(edit(png, "outscale", "1.5"));
    REQUIRE_EQ(answer.status, 200);
    body = json::parse(answer.body);
    CHECK_EQ(filter.scale, 2);
    CHECK_EQ(body["scale"], 2);
    CHECK_EQ(body["size"], "18x11");

    answer = fixture.srv->router().dispatch(edit(png, "size", "24x14"));
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 2);
    CHECK_EQ(filter.width, 24);
    CHECK_EQ(json::parse(answer.body)["size"], "24x14");

    /* Past every scale served, the largest runs and the result is resized up. */
    answer = fixture.srv->router().dispatch(edit(png, "outscale", "6"));
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 4);
    CHECK_EQ(json::parse(answer.body)["size"], "72x42");

    /* A named scale stands. */
    auto q = edit(png, "outscale", "1.5");
    q.form.push_back({ "scale", "", "", "4" });
    answer = fixture.srv->router().dispatch(q);
    REQUIRE_EQ(answer.status, 200);
    CHECK_EQ(filter.scale, 4);

    answer = fixture.srv->router().dispatch(edit(png, "size", "30x10"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "size");
    answer = fixture.srv->router().dispatch(edit(png, "size", "wide"));
    CHECK_EQ(answer.status, 400);
    answer = fixture.srv->router().dispatch(edit(png, "size", "240x140"));
    CHECK_EQ(answer.status, 400);
    /* Explicit outscale=0 and int64-overflowing sizes are refused cleanly without UB. */
    answer = fixture.srv->router().dispatch(edit(png, "outscale", "0"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "outscale");
    answer = fixture.srv->router().dispatch(edit(png, "size", "9223372036854775807x1"));
    CHECK_EQ(answer.status, 400);
    CHECK_EQ(json::parse(answer.body)["error"]["param"], "size");
}

RAD_TEST_MAIN()
