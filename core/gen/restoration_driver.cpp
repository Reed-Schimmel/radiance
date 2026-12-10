// SPDX-License-Identifier: Apache-2.0
#include "restoration_driver.h"

#include "device/device.h"
#include "mm/imaging.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <numbers>
#include <span>

namespace rad::gen {
namespace {

constexpr int64_t channels = 3;

int64_t tile_bytes(const RadRestorationDecl& d) {
    return channels * d.tile_side * d.tile_side * sizeof(uint16_t);
}

// Windows of `size` frames spread evenly over the clip, overlapping by at least a quarter as
// RestorationTiles' tiles do.
std::vector<int> window_starts(int frames, int size) {
    if (frames <= size) return {0};
    const int span = frames - size, stride = std::max(1, 3 * size / 4);
    const int count = (span + stride - 1) / stride + 1;
    std::vector<int> starts(count);
    for (int i = 0; i < count; ++i) starts[i] = int(int64_t(span) * i / (count - 1));
    return starts;
}


} // namespace

RestorationDriver::~RestorationDriver() {
    if (stream_) rad_stream_sync(stream_);
    if (staged_) {
        rad_dev_set(device_);
        rad_dev_free(staged_, RAD_MEM_DEVICE);
    }
    if (input_) rad_dev_free(input_, RAD_MEM_HOST_PINNED);
    if (output_) rad_dev_free(output_, RAD_MEM_HOST_PINNED);
}

int64_t RestorationDriver::device_bytes(const Program& prog, EncodeGeometry geometry) {
    const int64_t still = tile_bytes(prog.restoration) + 2 * sizeof(int32_t);
    const int64_t frames = prog.restoration.clip_frames;
    if (frames == 0) return still;
    const int side = prog.restoration.tile_side;
    const int64_t shape[] = {frames, side, side, channels};
    std::array<int32_t, 25> dims{};
    if (!geometry ||
        geometry(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        dims[23] < frames || int64_t(dims[23]) * side * side > INT32_MAX) return RAD_E_SHAPE;
    return std::max<int64_t>(still, int64_t(dims[23]) * side * side * channels * sizeof(float)
                                    + 4 * sizeof(uint32_t) + sizeof(dims));
}

int RestorationDriver::init(const Program& prog, int device, RadStream stream, EncodeGeometry geometry) {
    decl_ = prog.restoration;
    device_ = device;
    stream_ = stream;
    bytes_ = tile_bytes(decl_);
    const auto bytes = device_bytes(prog, geometry);
    if (bytes < 0) return bytes;
    if (decl_.clip_frames) {
        clip_geometry_ = geometry;
        clip_capacity_ = bytes - 4 * sizeof(uint32_t) - sizeof(clip_dims_);
    }
    input_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_PINNED));
    output_ = static_cast<uint16_t*>(rad_dev_alloc(bytes_, RAD_MEM_HOST_PINNED));
    const int status = rad_dev_set(device_);
    if (status < 0) return status;
    staged_ = static_cast<uint16_t*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!input_ || !output_ || !staged_) return RAD_E_NOMEM;

    const int side = decl_.tile_side;
    info_.name = "restoration";
    info_.scale = 4;
    info_.scales = (1u << 1) | (1u << 2) | (1u << 4);
    info_.tile = side;
    info_.input = RAD_FILTER_INPUT_PRESCALED;
    info_.blend = RAD_FILTER_BLEND_HANN;
    info_.overlap = 25;
    info_.max_pixels = restoration_max_pixels;
    geometry_[1] = geometry_[2] = side;
    const int32_t rows = (side / decl_.latent_scale) * (side / decl_.latent_scale);
    const auto* cu_device = reinterpret_cast<int32_t*>(staged_ + bytes_ / sizeof(uint16_t));
    tile_.n_px = 1;
    tile_.px = staged_;
    tile_.px_h = geometry_;
    tile_.px_cu = cu_device;
    tile_.img_cu = cu_device;
    tile_.dec_width = tile_.dec_height = side;
    batch_.gen_b = &tile_;
    batch_.n_tok = rows;
    batch_.n_seq = 1;
    batch_.cu_seqlens = cu_device;
    batch_.n_plugin_words = 1;
    return RAD_OK;
}

int RestorationDriver::submit(std::unique_ptr<FilterRequest> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    const mm::FrameRGBA& p = r->picture;
    if (p.w <= 0 || p.h <= 0 || p.rgba.size() != size_t(p.w) * p.h * 4)
        return no("the picture is empty or not decoded");
    const int32_t scale = r->scale ? r->scale : info_.scale;
    if (!info_.serves(scale)) return no("scale " + std::to_string(r->scale) + " is not one this model serves (1, 2, 4)");
    if (r->level >= 0) return no("this model has no strength levels");
    if (!(r->outscale >= 0.0) || !std::isfinite(r->outscale) || r->outscale > 16.0)
        return no("outscale must be in (0, 16], or 0 for the scale itself");
    if (r->width < 0 || r->height < 0 || (r->width == 0) != (r->height == 0))
        return no("the output size must name both sides");
    int32_t ow = 0, oh = 0;
    filter_out_size(*r, scale, &ow, &oh);
    if (int64_t(p.w) * p.h * scale * scale > restoration_max_pixels ||
        int64_t(ow) * oh > restoration_max_pixels)
        return no("the result would be past " + std::to_string(restoration_max_pixels) + " pixels");
    FilterTicket& t = *r->ticket;
    t.tiles = int64_t(RestorationTiles::count(p.w, p.h, scale, decl_.tile_side));
    t.t_submit_ns = int64_t(rad_mono_ns());
    t.progress(0, t.tiles);
    std::lock_guard lock(mutex_);
    if (closed_) {
        if (why) *why = "the restoration engine stopped";
        return RAD_E_STATE;
    }
    waiting_.push_back(std::move(r));
    return RAD_OK;
}

int RestorationDriver::submit(ClipRestorationRequest request, std::string* why) {
    auto no = [&](int rc, const char* msg) {
        if (why) *why = msg;
        return rc;
    };
    if (!decl_.clip_frames) return no(RAD_E_UNSUPPORTED, "this restoration model does not accept fresh clips");
    if (!request.ticket || request.frames.empty() || request.frames.size() > size_t(restoration_max_frames(decl_)) ||
        !info_.serves(request.factor) || !std::isfinite(request.fps) || request.fps <= 0)
        return no(RAD_E_INVAL, "invalid restoration frame count, frame rate, factor or ticket");
    const auto& first = request.frames.front();
    const int side = decl_.tile_side / request.factor;
    if (first.w < 1 || first.h < 1 || first.w > side || first.h > side ||
        !std::all_of(request.frames.begin(), request.frames.end(), [&](const mm::Frame& f) {
            return f.w == first.w && f.h == first.h && f.rgb.size() == size_t(channels * f.w * f.h);
        }))
        return no(RAD_E_SHAPE, "all restoration frames must have the same supported RGB geometry");
    const int width = first.w * request.factor, height = first.h * request.factor;
    const int frames = static_cast<int>(request.frames.size());
    const int count = std::min(frames, decl_.clip_frames);
    const int64_t shape[] = {count, height, width, channels};
    decltype(clip_dims_) dims{};
    if (clip_geometry_(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != dims.size() ||
        width % decl_.latent_scale || height % decl_.latent_scale || dims[0] != count ||
        dims[1] <= 0 || dims[2] <= 0 || dims[3] < 0 || dims[23] < count || dims[24] <= 0 ||
        int64_t(dims[23]) * width * height * channels * sizeof(float) > uint64_t(clip_capacity_))
        return no(RAD_E_SHAPE, "scaled clip does not fit the encoder geometry");
    std::lock_guard lock(mutex_);
    if (closed_ || request_ || !waiting_.empty() || clip_)
        return no(closed_ ? RAD_E_STATE : RAD_E_FULL,
                  closed_ ? "the restoration engine stopped" : "the restoration engine is busy");
    clip_dims_ = dims;
    clip_starts_ = window_starts(frames, count);
    clip_window_ = 0;
    request.ticket->frames = frames;
    request.ticket->width = width;
    request.ticket->height = height;
    // Progress is counted in the windows' passes: encode, step and decode.
    request.ticket->steps = int32_t(3 * clip_starts_.size());
    request.ticket->fps = request.fps;
    video_ = {};
    video_.enc_kind = RAD_ENC_VIDEO;
    video_.enc_height = height;
    video_.enc_width = width;
    video_.enc_frames = dims[23];
    video_.geom.frames = video_.n_frames_out = count;
    video_.geom.lat_h = dims[1];
    video_.geom.lat_w = dims[2];
    video_.geom.n_text = dims[3];
    video_.geom.lat_frames = dims[24];
    video_.n_steps = video_.n_chunks = 1;
    clip_batch_ = {};
    clip_batch_.n_seq = 1;
    clip_batch_.phase = RAD_PHASE_PREFILL;
    clip_batch_.vgen_b = &video_;
    clip_.emplace(std::move(request));
    pass_ = RAD_GEN_PASS_VENCODE;
    return RAD_OK;
}

const RadBatch* RestorationDriver::next_clip(int step) {
    const int w = video_.enc_width, h = video_.enc_height;
    const int64_t plane = int64_t(w) * h * channels;
    if (pass_ == RAD_GEN_PASS_VENCODE) {
        if (input_in_flight_ && stream_) {
            rad_stream_sync(stream_);
            input_in_flight_ = false;
        }
        clip_rgb_.resize(plane * clip_->frames.size());
        auto* pixels = reinterpret_cast<float*>(input_);
        const auto first = clip_->frames.begin() + clip_starts_[clip_window_];
        for (const auto& frame : std::span(first, video_.geom.frames)) {
            mm::Frame resized;
            if (frame.w != w || frame.h != h) mm::resize_lanczos_rgb(frame, w, h, &resized);
            const auto& rgb = resized.rgb.empty() ? frame.rgb : resized.rgb;
            pixels = std::copy(rgb.begin(), rgb.end(), pixels);
        }
        for (int i = video_.geom.frames; i < video_.enc_frames; ++i)
            pixels = std::copy_n(pixels - plane, plane, pixels);
        const auto samples = plane * video_.enc_frames;
        auto* seed = reinterpret_cast<uint32_t*>(pixels);
        seed[0] = uint32_t(clip_->seed);
        seed[1] = uint32_t(clip_->seed >> 32);
        seed[2] = seed[0];
        seed[3] = seed[1] ^ 0x80000000u;
        // As in VideoDriver, host-side encoder ops also read this pinned table.
        auto* geom = reinterpret_cast<int32_t*>(seed + 4);
        std::copy(clip_dims_.begin(), clip_dims_.end(), geom);
        video_.enc_geom_d = geom;
        video_.enc_pixels = reinterpret_cast<float*>(staged_);
        video_.seed = reinterpret_cast<uint32_t*>(staged_) + samples;
        fatal_ = rad_memcpy_async(staged_, input_, samples * sizeof(float) + 4 * sizeof(uint32_t), stream_);
        if (fatal_ < 0) return nullptr;
        input_in_flight_ = true;
    }
    clip_batch_.n_tok = 0;
    if (pass_ == RAD_GEN_PASS_VSTEP)
        clip_batch_.n_tok = int64_t(video_.geom.lat_frames) * (h / decl_.latent_scale) *
                            (w / decl_.latent_scale) + video_.geom.n_text;
    if (pass_ == RAD_GEN_PASS_VDECODE)
        readbacks_.push_back({decl_.clip_output, plane * video_.n_frames_out, input_});
    clip_batch_.step = step;
    clip_batch_.gen = pass_;
    return &clip_batch_;
}

int RestorationDriver::done_clip() {
    if (clip_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    const int pass = pass_ == RAD_GEN_PASS_VENCODE ? 1 : pass_ == RAD_GEN_PASS_VSTEP ? 2 : 3;
    VideoEvent step;
    step.kind = VideoEvent::STEP;
    step.steps_done = int32_t(3 * clip_window_ + pass);
    clip_->ticket->push(std::move(step));
    if (pass_ == RAD_GEN_PASS_VENCODE) {
        pass_ = RAD_GEN_PASS_VSTEP;
    } else if (pass_ == RAD_GEN_PASS_VSTEP) {
        pass_ = RAD_GEN_PASS_VDECODE;
    } else {
        // Each window cross-fades from the one before over the frames they share.
        const int64_t plane = channels * video_.enc_width * video_.enc_height;
        const int start = clip_starts_[clip_window_];
        const int shared = clip_window_ ? clip_starts_[clip_window_ - 1] + video_.n_frames_out - start : 0;
        const auto* rgb = reinterpret_cast<const uint8_t*>(input_);
        auto* out = clip_rgb_.data() + start * plane;
        for (int f = 0; f < shared; ++f) {
            const float a = 0.5f - 0.5f * std::cos(std::numbers::pi_v<float> * (f + 1) / (shared + 1));
            for (int64_t i = 0; i < plane; ++i, ++out, ++rgb)
                *out = static_cast<uint8_t>(std::lround(*out + a * (*rgb - *out)));
        }
        std::copy(rgb, rgb + (video_.n_frames_out - shared) * plane, out);
        readbacks_.clear();
        if (++clip_window_ < clip_starts_.size()) {
            pass_ = RAD_GEN_PASS_VENCODE;
            return RAD_OK;
        }
        try {
            VideoEvent frames;
            frames.kind = VideoEvent::FRAMES;
            frames.n = clip_->ticket->frames;
            frames.rgb = std::move(clip_rgb_);
            clip_->ticket->push(std::move(frames));
            finish(RAD_OK);
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "could not return restored frames");
        }
    }
    return RAD_OK;
}

int64_t RestorationDriver::queued() const {
    std::lock_guard lock(mutex_);
    return closed_ ? 0 : int64_t(waiting_.size()) + (clip_ && !clip_batch_.gen);
}

int64_t RestorationDriver::running() const {
    std::lock_guard lock(mutex_);
    return !closed_ && (request_ || (clip_ && clip_batch_.gen));
}

void RestorationDriver::finish(int status, const char* why) {
    if (clip_) {
        clip_->ticket->finish(status, why);
        clip_.reset();
        clip_rgb_ = {};
        pass_ = RAD_GEN_PASS_COND;
        readbacks_.clear();
        return;
    }
    request_->ticket->t_done_ns = int64_t(rad_mono_ns());
    request_->ticket->finish(status, why);
    tiles_.reset();
    request_.reset();
    rgb_ = {};
    tile_index_ = 0;
    pass_ = RAD_GEN_PASS_COND;
    readbacks_.clear();
}

void RestorationDriver::shutdown(const char* why, int status) {
    std::lock_guard lock(mutex_);
    closed_ = true;
    const auto* reason = why ? why : "the restoration engine stopped";
    if (request_) request_->ticket->finish(status, reason);
    if (clip_) clip_->ticket->finish(status, reason);
    for (auto& r : waiting_) r->ticket->finish(status, reason);
    waiting_.clear();
}

const RadBatch* RestorationDriver::next(int step) {
    std::lock_guard lock(mutex_);
    if (closed_) return nullptr;
    if (clip_) {
        if (clip_->ticket->cancel.load()) {
            finish(RAD_E_CANCELLED, "the restoration was cancelled");
            return nullptr;
        }
        try {
            return next_clip(step);
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration workspace allocation failed");
            return nullptr;
        }
    }
    while (!request_ && !waiting_.empty()) {
        request_ = std::move(waiting_.front());
        waiting_.pop_front();
        if (request_->ticket->cancel.load()) finish(RAD_E_CANCELLED, "the restoration was cancelled");
    }
    if (!request_) return nullptr;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return nullptr;
    }
    try {
        if (!tiles_) {
            const mm::FrameRGBA& p = request_->picture;
            factor_ = request_->scale ? request_->scale : info_.scale;
            rgb_.resize(size_t(p.w) * p.h * channels);
            for (size_t i = 0, n = size_t(p.w) * p.h; i < n; ++i)
                std::copy_n(&p.rgba[4 * i], channels, &rgb_[channels * i]);
            tiles_ = std::make_unique<RestorationTiles>(p.w, p.h, factor_, decl_.tile_side);
            request_->ticket->t_start_ns = int64_t(rad_mono_ns());
        }
        if (pass_ == RAD_GEN_PASS_COND) {
            if (input_in_flight_ && stream_) {
                rad_stream_sync(stream_);
                input_in_flight_ = false;
            }
            const auto pixels = tiles_->prepare(rgb_, tile_index_);
            std::transform(pixels.begin(), pixels.end(), input_,
                           [](float v) { return rad_f32_to_bf16(2 * v - 1); });
            auto* cu = reinterpret_cast<int32_t*>(input_ + bytes_ / sizeof(uint16_t));
            cu[0] = 0;
            cu[1] = batch_.n_tok;
            fatal_ = rad_memcpy_async(staged_, input_, bytes_ + 2 * sizeof(int32_t), stream_);
            if (fatal_ < 0) return nullptr;
            input_in_flight_ = true;
        }
        if (pass_ == RAD_GEN_PASS_DECODE)
            readbacks_.push_back({decl_.output, bytes_, output_});
        batch_.step = step;
        batch_.gen = pass_;
        batch_.plugin_words_h = &factor_;
        return &batch_;
    } catch (const std::bad_alloc&) {
        finish(RAD_E_NOMEM, "restoration workspace allocation failed");
        return nullptr;
    }
}

/* The stitched tiles, with the picture's alpha resized alike, at the request's size. */
void RestorationDriver::publish() {
    const mm::FrameRGBA& in = request_->picture;
    mm::FrameRGBA up;
    up.w = tiles_->width();
    up.h = tiles_->height();
    const auto merged = std::move(*tiles_).finish();
    up.rgba.resize(size_t(up.w) * up.h * 4);
    for (size_t i = 0, n = size_t(up.w) * up.h; i < n; ++i) {
        for (int c = 0; c < channels; ++c)
            up.rgba[4 * i + c] = static_cast<uint8_t>(
                std::nearbyint(255 * std::clamp(merged[channels * i + c], 0.0f, 1.0f)));
        up.rgba[4 * i + 3] = 255;
    }
    bool alpha = false;
    for (size_t i = 3; i < in.rgba.size() && !alpha; i += 4) alpha = in.rgba[i] != 255;
    if (alpha) {
        mm::FrameRGBA alpha;
        mm::resize_lanczos_rgba(in, up.w, up.h, &alpha);
        for (size_t i = 3; i < up.rgba.size(); i += 4) up.rgba[i] = alpha.rgba[i];
    }
    int32_t ow = 0, oh = 0;
    filter_out_size(*request_, factor_, &ow, &oh);
    if (ow != up.w || oh != up.h) {
        mm::FrameRGBA resized;
        mm::resize_lanczos_rgba(up, ow, oh, &resized);
        up = std::move(resized);
    }
    request_->ticket->set_picture(std::move(up));
    finish(RAD_OK);
}

int RestorationDriver::done() {
    std::lock_guard lock(mutex_);
    if (closed_) return RAD_OK;
    if (clip_) return done_clip();
    if (!request_) return RAD_OK;
    if (request_->ticket->cancel.load()) {
        finish(RAD_E_CANCELLED, "the restoration was cancelled");
        return RAD_OK;
    }
    if (pass_ == RAD_GEN_PASS_COND) {
        pass_ = RAD_GEN_PASS_DENOISE;
    } else if (pass_ == RAD_GEN_PASS_DENOISE) {
        pass_ = RAD_GEN_PASS_DECODE;
    } else {
        try {
            std::vector<float> pixels(static_cast<size_t>(bytes_) / sizeof(uint16_t));
            std::transform(output_, output_ + pixels.size(), pixels.begin(), [](uint16_t v) {
                return std::clamp(rad_bf16_to_f32(v) * 0.5f + 0.5f, 0.0f, 1.0f);
            });
            tiles_->blend(pixels);
            ++tile_index_;
            request_->ticket->progress(int64_t(tile_index_), int64_t(tiles_->tile_count()));
            if (tile_index_ == tiles_->tile_count()) publish();
            else pass_ = RAD_GEN_PASS_COND;
        } catch (const std::bad_alloc&) {
            finish(RAD_E_NOMEM, "restoration output allocation failed");
        }
        readbacks_.clear();
    }
    return RAD_OK;
}

} // namespace rad::gen
