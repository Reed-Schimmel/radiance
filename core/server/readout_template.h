/* readout_template.h -- one release family's prompt and answer form, for the readout models
 * (readout.h).
 *
 * Each template is a file of its own (readout_glide.cpp, ...): a C++ rewrite of that release's
 * prompt and answer code, its strings kept as they are. It defines its ReadoutTemplate and adds it
 * with readout_template_add at static initialisation; readout.cpp finds it by the container's
 * `decision.readout.template`. The engine links rad_core whole, so every template file is in the
 * binary; a test names its template's object (e.g. kReadoutGlide) to link it.
 */
#pragma once

#include "readout.h"

#include <string>
#include <vector>

namespace rad {
namespace server {

/* A question's options before its prompt, in readout order: the keys its answer names, the text
 * each shows after its code, and a score's levels as its answer's `legend` shows them. */
struct ReadoutOptions {
    std::vector<std::string> keys, descs;
    json legend = json::array();
};

struct ReadoutTemplate {
    const char* name;
    /* The release's checks of one question and its options; 400 for what it refuses. */
    int (*options)(const std::string& path, const std::string& type, const json& question,
                   ReadoutOptions* o, ApiError* err);
    /* The question's whole prompt as text, in the chunks the release tokenizes one by one (most
     * have one); RAD_MEDIA_MARKER, once a picture, where the release places `n_images` pictures. */
    std::vector<std::string> (*prompt)(const json& state, const json& question,
                                       const ReadoutOptions& o, const std::vector<std::string>& codes,
                                       size_t n_images);
    /* Where a request's pictures are: none (a release that reads text only), the state's image
     * parts (GLiDE's split_state), or a top-level `images` array of data: URLs; and how many. */
    enum Images { kNoImages, kImagesInState, kImagesArray } images;
    size_t max_images;
    /* The longest prompt the release reads; a longer one is refused, never cut. */
    int64_t max_tokens;
    /* The answer from the question's distribution over its options. */
    json (*answer)(const ReadoutQuestion& q, const std::vector<double>& p);
};

/* Adds `t` to the templates readout.cpp finds by name; true, for a static initialiser. */
bool readout_template_add(const ReadoutTemplate* t);

}  /* namespace server */
}  /* namespace rad */
