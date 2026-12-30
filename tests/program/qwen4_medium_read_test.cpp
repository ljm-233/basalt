// Independent CPU/source-level test for B184's pure medium-read gate.
// Compile from the isolated tree root (after Dot reviews it):
//   g++ -std=c++20 -I. <this-file> -o medium_read_test && ./medium_read_test
// This does not instantiate Engine, CUDA, or a model.

#include "medium_read.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::serve;

static int checks = 0;
static int failures = 0;

#define CHECK(x) do { ++checks; if (!(x)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static MediumReadFacts eligible_facts() {
    MediumReadFacts f;
    f.experiment_window = true;
    f.short_window = false;
    f.has_self = true;
    f.mixed_images = false;
    f.windows_ok = true;
    f.short_read = 64;
    f.n_tokens = 65;
    f.total_tokens = 65;
    f.restored_prefix = true;
    f.single_gpu = true;
    f.single_slot = true;
    f.no_spec = true;
    f.text_only = true;
    f.no_adapter = true;
    f.no_peer_tp = true;
    f.no_turns = true;
    f.no_other_requests = true;
    f.safe_loan = true;
    return f;
}

int main() {
    // The default threshold and 65..192 boundaries.
    CHECK(kMediumReadDefaultShort == 64);
    CHECK(medium_read_length_ok(64, 64) == false);
    CHECK(medium_read_length_ok(64, 65));
    CHECK(medium_read_length_ok(64, 192));
    CHECK(medium_read_length_ok(64, 193) == false);
    CHECK(medium_read_length_ok(64, 0) == false);
    CHECK(medium_read_length_ok(128, 96) == false); // custom --short-read is not the default case
    CHECK(medium_read_length_ok(0, 96) == false);

    // Default-off and baseline choices are unchanged.
    {
        MediumReadFacts f = eligible_facts();
        f.experiment_window = false;
        CHECK(!medium_read_eligible(f));
        CHECK(choose_medium_read(f) == MediumReadChoice::Prompt);

        MediumReadFacts s = eligible_facts();
        s.n_tokens = 64;
        s.short_window = true;
        CHECK(choose_medium_read(s) == MediumReadChoice::ShortWindow);
        CHECK(!medium_read_eligible(s)); // short path still owns <= short_read

        MediumReadFacts d = eligible_facts();
        d.short_window = true;
        d.experiment_window = true;
        d.n_tokens = 96;
        CHECK(choose_medium_read(d) == MediumReadChoice::ShortWindow);
    }

    // All required facts together enable only 65..192.
    {
        MediumReadFacts f = eligible_facts();
        CHECK(medium_read_eligible(f));
        CHECK(choose_medium_read(f) == MediumReadChoice::MediumWindow);
        f.n_tokens = 64;
        CHECK(!medium_read_eligible(f));
        f.n_tokens = 193;
        CHECK(!medium_read_eligible(f));
    }

    // Each conservative exclusion independently prevents the medium path.
    {
        auto reject = [&](const char* name, auto mutate) {
            MediumReadFacts f = eligible_facts();
            mutate(f);
            const bool ok = !medium_read_eligible(f) && choose_medium_read(f) == MediumReadChoice::Prompt;
            if (!ok) std::printf("FAIL exclusion: %s\n", name);
            CHECK(ok);
        };
        reject("mixed_images", [](MediumReadFacts& f) { f.mixed_images = true; });
        reject("windows_ok", [](MediumReadFacts& f) { f.windows_ok = false; });
        reject("restored_prefix", [](MediumReadFacts& f) { f.restored_prefix = false; }); // fresh prompt's last chunk / no prefix
        reject("single_gpu", [](MediumReadFacts& f) { f.single_gpu = false; });
        reject("single_slot", [](MediumReadFacts& f) { f.single_slot = false; });
        reject("no_spec", [](MediumReadFacts& f) { f.no_spec = false; }); // active drafter, irrespective of requested spec option
        reject("text_only", [](MediumReadFacts& f) { f.text_only = false; });
        reject("no_adapter", [](MediumReadFacts& f) { f.no_adapter = false; });
        reject("no_peer_tp", [](MediumReadFacts& f) { f.no_peer_tp = false; });
        reject("no_turns", [](MediumReadFacts& f) { f.no_turns = false; });
        reject("no_other_requests", [](MediumReadFacts& f) { f.no_other_requests = false; });
        reject("safe_loan", [](MediumReadFacts& f) { f.safe_loan = false; });
        reject("has_self", [](MediumReadFacts& f) { f.has_self = false; });
        reject("wrong_short_threshold", [](MediumReadFacts& f) { f.short_read = 128; });
        reject("long_prompt_chunk", [](MediumReadFacts& f) { f.n_tokens = 193; });
        reject("short_prompt_chunk", [](MediumReadFacts& f) { f.n_tokens = 64; });
        reject("long_remaining_prompt", [](MediumReadFacts& f) { f.total_tokens = 193; });
        reject("invalid_total", [](MediumReadFacts& f) { f.total_tokens = 64; });
    }

    // A restored prefix with a 65..192 increment but any of the other conditions absent must not be called medium.
    {
        MediumReadFacts f = eligible_facts();
        f.short_window = false;
        f.restored_prefix = true;
        f.n_tokens = 192;
        f.total_tokens = 192;
        CHECK(medium_read_eligible(f));
        f.n_tokens = 65;
        CHECK(medium_read_eligible(f));
    }

    std::printf("medium_read_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
