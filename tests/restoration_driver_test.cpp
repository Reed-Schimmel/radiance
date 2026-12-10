// SPDX-License-Identifier: Apache-2.0
#include "gen/restoration_driver.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "rad_test.h"

#include <algorithm>
#include <array>

using namespace rad::gen;

struct Stream {
    RadStream value = nullptr;
    ~Stream() { if (value) rad_stream_destroy(value); }
};

static std::unique_ptr<FilterRequest> request(int w, int h, uint8_t value, int scale = 0) {
    auto r = std::make_unique<FilterRequest>();
    r->picture.w = w;
    r->picture.h = h;
    r->picture.rgba.assign(size_t(w) * h * 4, value);
    for (size_t i = 3; i < r->picture.rgba.size(); i += 4) r->picture.rgba[i] = 255;
    r->scale = scale;
    r->ticket = std::make_shared<FilterTicket>();
    return r;
}

TEST(restoration_executes_each_pass_and_rounds_after_stitching) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    CHECK_EQ(driver.info().scale, 4);
    CHECK(driver.info().serves(2) && !driver.info().serves(8));
    auto r = request(12, 7, 64, 2);
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(r), &why), RAD_OK);
    CHECK_EQ(ticket->tiles, 2);
    CHECK_EQ(driver.queued(), 1);
    for (int tile = 0; tile < 2; ++tile) {
        const std::array passes{RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE, RAD_GEN_PASS_DECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(tile);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->plugin_words_h[0], 2);
            if (pass == RAD_GEN_PASS_COND) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                const auto* pixels = static_cast<const uint16_t*>(batch->gen_b->px);
                CHECK_EQ(pixels[0], rad_f32_to_bf16(2.0f * 64 / 255 - 1));
            }
            if (pass == RAD_GEN_PASS_DECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                const auto& output = driver.readbacks().front();
                auto* pixels = static_cast<uint16_t*>(output.host);
                std::fill_n(pixels, output.bytes / sizeof(uint16_t), rad_f32_to_bf16(tile ? 1.0f : -1.0f));
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
        }
    }
    REQUIRE(ticket->finished());
    CHECK_EQ(ticket->status(), RAD_OK);
    int64_t done = 0, total = 0;
    ticket->progress_of(&done, &total);
    CHECK_EQ(done, 2);
    const rad::mm::FrameRGBA result = ticket->take_picture();
    CHECK_EQ(result.w, 24);
    CHECK_EQ(result.h, 14);
    CHECK_EQ(result.rgba.front(), 0);
    CHECK_EQ(result.rgba[12 * 4], 128);
    CHECK_EQ(result.rgba[result.rgba.size() - 2], 255);
    CHECK_EQ(result.rgba.back(), 255);
    CHECK_EQ(driver.running(), 0);
}

TEST(restoration_queues_requests_and_refuses_what_it_cannot_serve) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    std::string why;
    CHECK_EQ(driver.submit(request(4, 4, 0, 8), &why), RAD_E_INVAL);
    auto bad = request(4, 4, 0);
    bad->level = 1;
    CHECK_EQ(driver.submit(std::move(bad), &why), RAD_E_INVAL);
    auto first = request(4, 4, 0), second = request(4, 4, 0);
    first->outscale = 1.5;
    auto t1 = first->ticket, t2 = second->ticket;
    REQUIRE_EQ(driver.submit(std::move(first), &why), RAD_OK);
    REQUIRE_EQ(driver.submit(std::move(second), &why), RAD_OK);
    CHECK_EQ(driver.queued(), 2);
    for (int pass = 0; pass < 3; ++pass) {
        REQUIRE(driver.next(pass));
        REQUIRE_EQ(driver.done(), RAD_OK);
    }
    REQUIRE(t1->finished());
    CHECK_EQ(t1->take_picture().w, 6);
    CHECK(!t2->finished());
    CHECK_EQ(driver.queued(), 1);
    driver.shutdown("stopping", RAD_E_STATE);
    CHECK_EQ(t2->status(), RAD_E_STATE);
}

TEST(restoration_cancellation_releases_the_request_at_a_pass_boundary) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    auto r = request(1, 1, 0, 1);
    auto ticket = r->ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(r), &why), RAD_OK);
    REQUIRE(driver.next(0));
    ticket->cancel.store(true);
    REQUIRE_EQ(driver.done(), RAD_OK);
    CHECK_EQ(ticket->status(), RAD_E_CANCELLED);
    CHECK_EQ(driver.running(), 0);
    CHECK(driver.next(1) == nullptr);
}

int64_t clip_geometry(int32_t, const int64_t* in, int32_t* out, int64_t cap) {
    if (out) {
        std::fill_n(out, cap, 0);
        out[0] = in[0];
        out[1] = in[1] / 8;
        out[2] = in[2] / 8;
        out[23] = 1 + 4 * ((in[0] + 2) / 4);
        out[24] = 1 + (out[23] - 1) / 4;
    }
    return 25;
}

TEST(restoration_clip_runs_in_overlapping_windows_that_cross_fade) {
    rad::Program program;
    program.restoration = {16, 8, 1, 5, 2};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value, clip_geometry), RAD_OK);
    ClipRestorationRequest request;
    for (int f = 0; f < 12; ++f) request.frames.push_back({8, 8, std::vector<uint8_t>(8 * 8 * 3, f * 10)});
    request.factor = 2;
    request.fps = 24;
    request.ticket = std::make_shared<VideoTicket>();
    auto ticket = request.ticket;
    std::string why;
    REQUIRE_EQ(driver.submit(std::move(request), &why), RAD_OK);
    CHECK_EQ(ticket->frames.load(), 12);
    CHECK_EQ(ticket->steps.load(), 12);
    // Twelve frames in windows of five start at 0, 2, 4 and 7.
    const std::array starts{0, 2, 4, 7};
    int steps = 0;
    for (int window = 0; window < 4; ++window) {
        const std::array passes{RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(0);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->vgen_b->n_frames_out, 5);
            if (pass == RAD_GEN_PASS_VENCODE) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                CHECK_EQ(batch->vgen_b->enc_pixels[0], starts[window] * 10.0f);
            }
            if (pass == RAD_GEN_PASS_VDECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                const auto& output = driver.readbacks().front();
                std::fill_n(static_cast<uint8_t*>(output.host), output.bytes, 80 * window);
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
            VideoEvent step;
            REQUIRE(ticket->next(&step, 0, nullptr));
            CHECK_EQ(step.kind, VideoEvent::STEP);
            CHECK_EQ(step.steps_done, ++steps);
        }
    }
    VideoEvent event;
    REQUIRE(ticket->next(&event, 0, nullptr));
    CHECK_EQ(event.kind, VideoEvent::FRAMES);
    CHECK_EQ(event.n, 12);
    REQUIRE_EQ(event.rgb.size(), size_t(12 * 16 * 16 * 3));
    const std::array expected{0, 0, 12, 40, 81, 120, 148, 180, 220, 240, 240, 240};
    for (int f = 0; f < 12; ++f) CHECK_EQ(int(event.rgb[f * 16 * 16 * 3]), expected[f]);
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(driver.running(), 0);
}

RAD_TEST_MAIN()
