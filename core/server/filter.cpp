/* filter.cpp -- /v1/images/edits over an image filter (core/gen/filter_driver.h): one picture in,
 * the same picture `scale` times larger out (an ESRGAN-style upscaler).
 *
 * The request is an edit's: the picture as a multipart `image` part, or in JSON as `image` (a
 * data: URL or a list of one) or `images: [{image_url}]`. A prompt is accepted and ignored, so a
 * client written for the edits API needs no change. The fields of our own:
 *
 *   scale          the network's factor, for a model serving several (Kandinsky ImageSR: 1, 2 or
 *                  4); default the smallest that reaches `outscale` or `size` (the largest when
 *                  none does), else the model's own
 *   creativity     the strength level, 0..levels-1, for a model with levels (`level` the same);
 *                  default the model's
 *   outscale       the result's side over the picture's (default: `scale`), e.g. 2 from a 4x
 *                  model; the network's result is resized to it (Lanczos)
 *   size           WIDTHxHEIGHT at the picture's aspect, the result's size when `outscale` is
 *                  absent
 *   output_format  png (default), jpeg or webp; output_compression 0..100 for jpeg and webp
 *
 * The answer is the images API's: `data: [{b64_json}]` with the model and the result's size.
 */
#include "server.h"
#include "media_req.h"
#include "oai.h"

#include "gen/filter.h"
#include "mm/media.h"
#include "rad_internal.h"
#include "text/tokenizer.h"

#include "util/json.h"

#include <cmath>
#include <ctime>

namespace rad {
namespace server {

namespace {

/* The largest picture decoded before the model's own limit is checked. */
constexpr int64_t kMaxDecodePixels = (int64_t)16384 * 16384;

}  /* namespace */

HttpResponse Server::handle_filter(const HttpRequest& req, bool edit) {
    const gen::FilterInfo& info = deps_.filter->info();
    if (!edit)
        return error_response(err_not_implemented(
            "this model upscales pictures: send one to /v1/images/edits"), req.peer);

    /* ---- the body, multipart or JSON */
    json body = json::object();
    std::vector<std::vector<uint8_t>> files;
    if (!req.form.empty()) {
        for (const FormPart& p : req.form) {
            if (p.name == "image" || p.name == "image[]") {
                if (files.size() >= 1)
                    return error_response(err_bad("image", "an upscale takes exactly one picture"),
                                          req.peer);
                files.emplace_back(p.data.begin(), p.data.end());
            } else if (p.name != "mask") {
                if (utf8_valid_prefix(p.data) != p.data.size())
                    return error_response(err_bad(p.name, "expected valid UTF-8"), req.peer);
                body[p.name] = std::string(p.data.begin(), p.data.end());
            }
        }
    } else {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0)
            return error_response(err, req.peer);
        for (const char* key : { "images", "image" }) {
            auto it = body.find(key);
            if (it == body.end()) continue;
            const json& v = *it;
            const size_t count = v.is_array() ? v.size() : 1;
            if (files.size() + count > 1)
                return error_response(err_bad("image", "an upscale takes exactly one picture"),
                                      req.peer);
            auto decode_one = [&](const json& e) -> bool {
                std::string u;
                if (!extract_image_url(e, &u)) {
                    err = err_bad(key, "a picture is a data: URL, or an object with an image_url");
                    return false;
                }
                std::vector<uint8_t> bytes;
                if (decode_media_url(u, key, &bytes, &err) < 0) return false;
                files.push_back(std::move(bytes));
                return true;
            };
            if (v.is_array()) {
                for (const json& e : v)
                    if (!decode_one(e)) return error_response(err, req.peer);
            } else {
                if (!decode_one(v)) return error_response(err, req.peer);
            }
        }
    }
    if (files.size() != 1)
        return error_response(err_bad("image", "an upscale takes exactly one picture"), req.peer);

    /* ---- the fields: numbers may arrive as strings from a form */
    auto num = [&](const char* k, double* out) -> int {
        if (!has_nonnull(body, k)) return 0;
        return json_or_str_num(body[k], out) ? 1 : -1;
    };
    double outscale = 0.0;
    const int outscale_set = num("outscale", &outscale);
    if (outscale_set < 0 || (outscale_set > 0 && !(outscale > 0.0 && outscale <= 16.0)))
        return error_response(err_bad("outscale", "a number in (0, 16], the result's side over "
                                                   "the picture's"), req.peer);
    double sc_d = 0.0, lv_d = -1.0;
    if (num("scale", &sc_d) < 0 || sc_d != std::floor(sc_d) || sc_d < 0.0 || sc_d > 8.0)
        return error_response(err_bad("scale", "an integer: 1, 2, 4 or 8, one the model serves"),
                              req.peer);
    const char* lk = body.contains("creativity") ? "creativity" : "level";
    if (num(lk, &lv_d) < 0 || lv_d != std::floor(lv_d) || lv_d < -1.0 || lv_d > 64.0)
        return error_response(err_bad(lk, info.levels ? "an integer 0.." +
                                          std::to_string(info.levels - 1)
                                                      : std::string("this model has no levels")),
                              req.peer);
    std::string format = "png";
    if (body.contains("output_format") && body["output_format"].is_string())
        format = body["output_format"].get<std::string>();
    if (format != "png" && format != "jpeg" && format != "webp") {
        ApiError e = err_bad("output_format", "expected png, jpeg or webp");
        e.supported = { "png", "jpeg", "webp" };
        return error_response(e, req.peer);
    }
    double comp_d = 100.0;
    if (num("output_compression", &comp_d) < 0 || !(comp_d >= 0.0 && comp_d <= 100.0))
        return error_response(err_bad("output_compression", "an integer 0..100"), req.peer);
    const int32_t comp = (int32_t)comp_d;
    int64_t width = 0, height = 0;
    if (outscale == 0.0 && body.contains("size") && body["size"].is_string() &&
        body["size"] != "auto" && !parse_size(body["size"].get<std::string>(), &width, &height))
        return error_response(err_bad("size", "expected WIDTHxHEIGHT"), req.peer);

    /* ---- the picture */
    auto r = std::make_unique<gen::FilterRequest>();
    {
        std::string why;
        if (mm::decode_image_rgba(files[0].data(), files[0].size(), kMaxDecodePixels, &r->picture,
                                  &why) < 0)
            return error_response(err_bad("image", why), req.peer);
    }
    const int32_t pw = r->picture.w, ph = r->picture.h;
    if (width > 16 * (int64_t)pw || height > 16 * (int64_t)ph)
        return error_response(err_bad("size", "at most 16 times the picture's size"), req.peer);
    /* round(k w) x round(k h) leaves |W h - H w| <= (w + h) / 2. */
    if (width && 2 * std::llabs(width * ph - height * pw) > (int64_t)pw + ph)
        return error_response(err_bad("size", "the size must keep the picture's aspect ratio"),
                              req.peer);
    if (sc_d == 0.0 && (outscale > 0.0 || width)) {
        const int64_t tw = width ? width : gen::filter_out_side(pw, 1, outscale);
        const int64_t th = width ? height : gen::filter_out_side(ph, 1, outscale);
        for (int32_t v : { 1, 2, 4, 8 })
            if (info.serves(v)) {
                sc_d = v;
                if ((int64_t)pw * v >= tw && (int64_t)ph * v >= th) break;
            }
    }
    r->outscale = outscale;
    r->width = (int32_t)width;
    r->height = (int32_t)height;
    r->scale = (int32_t)sc_d;
    r->level = (int32_t)lv_d;
    r->ticket = std::make_shared<gen::FilterTicket>();
    std::shared_ptr<gen::FilterTicket> ticket = r->ticket;
    const int32_t in_w = r->picture.w, in_h = r->picture.h;
    const int32_t r_scale = r->scale, r_level = r->level;

    if (auto no = admit(1, req.peer)) return *no;
    auto release_admission = [this](Server*) { release(1); };
    std::unique_ptr<Server, decltype(release_admission)> admission(this, release_admission);
    {
        std::string why;
        const int s = deps_.filter->submit(std::move(r), &why);
        if (s < 0) {
            ApiError e = err_bad("", why.empty() ? std::string(rad_strerror(s)) : why);
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }
    const int32_t run_scale = r_scale ? r_scale : info.scale;
    RAD_INFO("images: upscale %dx%d by %s with '%s' (x%d%s, %lld tiles)", in_w, in_h,
             outscale > 0.0 ? fmt("%g", outscale).c_str() : fmt("%d", run_scale).c_str(),
             info.name.c_str(), (int)run_scale,
             info.levels ? fmt(", level %d", r_level >= 0 ? (int)r_level : (int)info.default_level)
                               .c_str() : "",
             (long long)ticket->tiles);

    while (!ticket->wait(200)) {
        if (req.peer_gone()) {
            ticket->cancel.store(true);
            return client_closed();
        }
        if (stopping_.load()) {
            ticket->cancel.store(true);
            return error_response(err_overloaded("the server is shutting down"), req.peer);
        }
    }
    if (ticket->status() < 0) {
        ApiError e;
        const bool client = ticket->status() == RAD_E_INVAL;
        e.status = client ? 400 : 500;
        e.type = client ? "invalid_request_error" : "server_error";
        e.message = ticket->why().empty() ? "the upscaler failed" : ticket->why();
        return error_response(e, req.peer);
    }
    mm::FrameRGBA pic = ticket->take_picture();
    bool alpha = false;
    for (size_t i = 3; i < pic.rgba.size(); i += 4)
        if (pic.rgba[i] != 255) { alpha = true; break; }
    std::vector<uint8_t> file;
    std::string why;
    int s;
    if (alpha && format != "jpeg") {
        s = mm::encode_image(pic.rgba.data(), pic.w, pic.h, 4, format, comp, &file, &why);
    } else {
        std::vector<uint8_t> rgb((size_t)pic.w * pic.h * 3);
        for (size_t i = 0, n = (size_t)pic.w * pic.h; i < n; ++i)
            for (int c = 0; c < 3; ++c) rgb[3 * i + c] = pic.rgba[4 * i + c];
        s = mm::encode_image(rgb.data(), pic.w, pic.h, 3, format, comp, &file, &why);
    }
    if (s < 0) {
        ApiError e;
        e.status = 500;
        e.type = "server_error";
        e.message = "the picture could not be encoded: " + why;
        return error_response(e, req.peer);
    }
    const double secs = (double)(ticket->t_done_ns - ticket->t_start_ns) * 1e-9;
    RAD_INFO("images: upscaled to %dx%d in %.2f s", pic.w, pic.h, secs);
    json out;
    out["created"] = (int64_t)std::time(nullptr);
    /* The model that made it, as an image generator's response names it: the name the request
     * reached this server by (a pool's member), else the server's own. */
    const auto named = body.find("model");
    out["model"] = named != body.end() && named->is_string() && *named != ""
                       ? named->get<std::string>() : opt_.model_id;
    out["data"] = json::array({ json{ { "b64_json", base64_encode(file.data(), file.size()) } } });
    out["output_format"] = format;
    out["size"] = std::to_string(pic.w) + "x" + std::to_string(pic.h);
    out["scale"] = run_scale;
    if (info.levels) out["creativity"] = r_level >= 0 ? r_level : info.default_level;
    out["usage"] = json{ { "tiles", ticket->tiles }, { "seconds", secs } };
    metrics_.observe_http(200);
    return HttpResponse::json_body(200, json_dump(out));
}

}  /* namespace server */
}  /* namespace rad */
