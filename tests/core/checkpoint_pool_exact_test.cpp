// Exact checkpoint reservation conformance, with a fake pin/unpin and RAM reader. No model or CUDA.
#include "basalt/core/conversation_pool.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using Bytes = basalt::core::CheckpointBytes;
using Pool = Bytes::allocator_type;
namespace {
constexpr size_t R = (1u << 20) + 17;
int fails = 0, pins = 0, unpins = 0, checked = 0;
int fail_pin_at = -1, throw_pin_at = -1, drain_room_at = -1;
const void* refuse_unpin = nullptr;
bool refuse_all_unpins = false, consume_room = false;
uint64_t room = UINT64_MAX;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}
bool pin(void*, size_t n) {
    check(n == R, "only exact-sized blocks are registered");
    ++pins;
    if (pins == throw_pin_at) throw std::bad_alloc();
    if (pins == fail_pin_at) return false;
    if (consume_room) {
        check(room >= n, "fake pin has enough physically available RAM");
        room = room >= n ? room - n : 0;
    }
    if (pins == drain_room_at) room = 0;  // a competing process consumes the rest before the next eager block
    return true;
}
void old_unpin(void*) { check(false, "never use unchecked unpin for an exact pool"); }
bool checked_unpin(void* p) {
    ++checked;
    if (refuse_all_unpins || p == refuse_unpin) return false;
    ++unpins;
    if (consume_room) room += R;
    return true;
}
uint64_t available() { return room; }
const basalt::core::HostPin kPin{pin, old_unpin, checked_unpin};
bool reserve(size_t n, bool lazy) { return Pool::reserve_exact(R, n, &kPin, lazy, available); }

void paired(bool lazy) {
    room = 0;
    check(!reserve(7, lazy) && Pool::logical_reserved_bytes() == 0 && pins == 0,
          "zero RAM rejects either initial reservation before creating a plan");
    room = 7 * R;
    consume_room = !lazy;
    check(reserve(7, lazy), "seven initial planned blocks");
    check(Pool::logical_reserved_bytes() == 7 * R && Pool::reserved_bytes() == (lazy ? 0 : 7 * R) &&
          Pool::locked_bytes() == (lazy ? 0 : 7 * R) && pins == (lazy ? 0 : 7),
          "initial exact logical and physical counts");
    check(room == (lazy ? 7 * R : 0), "only eager committed blocks consume measured free RAM");
    const int pins_before_topup = pins;
    room = lazy ? 10 * R - 1 : 3 * R - 1;
    check(!reserve(3, lazy) && Pool::logical_reserved_bytes() == 7 * R && pins == pins_before_topup,
          "one byte short of pending plus top-up rejects without changing the reservation");
    room = lazy ? 10 * R : 3 * R;
    check(reserve(3, lazy), "three exact top-up blocks at the boundary");
    check(room == (lazy ? 10 * R : 0), "eager top-up does not charge previously committed blocks again");
    consume_room = false;
    room = UINT64_MAX;
    check(Pool::exact_accounting().blocks == 10 && Pool::logical_reserved_bytes() == 10 * R &&
          Pool::deferred_bytes() == (lazy ? 10 * R : 0), "seven plus three exact reservations");
    check(!Pool::reserve_exact(R + 1, 1, &kPin, lazy, available), "cannot mix reservation sizes");
    check(!Pool::reserve_exact(R, std::numeric_limits<size_t>::max(), &kPin, lazy, available),
          "overflowing reservation does not alter plan");
    std::vector<Bytes> held(10);
    if (lazy) {
        // Ordinary copies before a save cannot spend the logical RAM or materialize a reserved block.
        room = 10 * R;
        try { Bytes copy(R); check(false, "ordinary copy stole unmaterialized exact reserve"); }
        catch (const std::bad_alloc&) {}
        check(Pool::exact_accounting().overflow_bytes == 0 && Pool::exact_accounting().overflow_refused == 1 && pins == 0,
              "ordinary overflow leaves the planned RAM untouched");
        room = UINT64_MAX;
        { Bytes copy(R); check(Pool::exact_accounting().overflow_bytes == R && pins == 0,
                               "ordinary overflow separate from reserved/pinned storage"); }
        check(Pool::release_pooled() == R && Pool::exact_accounting().overflow_bytes == 0,
              "ordinary free storage returns to the OS");
        room = 0;
        check(!Pool::resize_checkpoint(held[0], R) && held[0].empty() && pins == 0,
              "RAM floor refusal before materialization");
        room = UINT64_MAX;
        check(Pool::resize_checkpoint(held[0], R), "first exact save");
        if (!held[0].empty()) held[0].front() = 91;
        fail_pin_at = pins + 1;
        check(!Pool::resize_checkpoint(held[1], R) && held[1].empty() &&
              Pool::reserved_bytes() == R && Pool::deferred_bytes() == 9 * R &&
              !held[0].empty() && held[0].front() == 91, "later pin refusal keeps old checkpoint and plan");
        fail_pin_at = -1;
    }
    for (size_t i = 0; i < held.size(); ++i) {
        check(Pool::resize_checkpoint(held[i], R), "fill exact reservation");
        if (held[i].size() != R) return;
        held[i].front() = (uint8_t) (i + 1);
        held[i].back() = (uint8_t) (i + 21);
    }
    check(Pool::reserved_bytes() == 10 * R && Pool::locked_bytes() == 10 * R &&
          Pool::deferred_bytes() == 0, "ten active exact checkpoint blocks");
    for (size_t i = 0; i < held.size(); ++i) {
        check(held[i].front() == (uint8_t) (i + 1) && held[i].back() == (uint8_t) (i + 21),
              "each saved block retains its own bytes");
        for (size_t j = 0; j < i; ++j) check(held[i].data() != held[j].data(), "active blocks do not alias");
    }
    Bytes denied;
    const int pin_before = pins;
    const auto before = Pool::exact_accounting();
    check(!Pool::resize_checkpoint(denied, R) && denied.empty() && pins == pin_before &&
          Pool::exact_accounting().save_refused == before.save_refused + 1 &&
          Pool::exact_accounting().overflow_bytes == 0, "eleventh real save refuses without overflow");
    check(!Pool::resize_checkpoint(held[0], R + 1) &&
          held[0].size() == R && held[0].front() == 1 && held[0].back() == 21,
          "different-sized save cannot overwrite previous checkpoint");
    {
        Bytes copied = held[0];  // share_chain's ordinary copy, not a save
        Bytes different(R + 1);
        auto a = Pool::exact_accounting();
        check(copied.front() == 1 && copied.back() == 21 && a.overflow_bytes == 2 * R + 1 &&
              a.overflow_peak >= 2 * R + 1 && pins == pin_before && Pool::locked_bytes() == 10 * R,
              "ordinary exact and differently-sized overflow tracked apart");
        room = 0;
        try { Bytes over(R); check(false, "ordinary overflow beyond RAM floor"); }
        catch (const std::bad_alloc&) {}
        check(Pool::exact_accounting().overflow_refused == a.overflow_refused + 1 &&
              copied.front() == 1 && held[0].back() == 21, "ordinary budget refusal does not damage old data");
        room = UINT64_MAX;
    }
    check(Pool::release_pooled() == 2 * R + 1 && Pool::exact_accounting().overflow_bytes == 0 &&
          Pool::exact_accounting().overflow_peak >= 2 * R + 1 && Pool::reserved_bytes() == 10 * R,
          "ordinary overflow released, peak retained, live saved blocks remain");
    const auto* old = held[0].data();
    held[0] = Bytes();
    room = 0;
    check(Pool::resize_checkpoint(held[0], R) && held[0].data() == old && held[0].front() == 1 &&
          held[0].back() == 21 && pins == pin_before, "free exact block reused without pin or additional RAM");
    room = UINT64_MAX;
    if (!lazy) {
        held.clear();
        check(Pool::release_pooled() == 0 && Pool::reserved_bytes() == 10 * R && checked == 0,
              "explicit eager arm keeps its reserved blocks during shed");
        return;
    }
    refuse_unpin = held[0].data();
    held[0] = Bytes();
    const int unpin_before = unpins, checked_before = checked;
    check(Pool::release_pooled() == 0 && Pool::logical_reserved_bytes() == 10 * R &&
          Pool::reserved_bytes() == 10 * R && Pool::locked_bytes() == 10 * R &&
          Pool::exact_accounting().quarantined_bytes == R && Pool::exact_accounting().unpin_refused == 1 &&
          unpins == unpin_before && checked == checked_before + 1,
          "failed checked unregister retains pointer and accounting, frees zero");
    check(!Pool::resize_checkpoint(held[0], R) && held[0].empty() && pins == pin_before &&
          Pool::release_pooled() == 0 && checked == checked_before + 1,
          "quarantined block never reused, registered again or retried");
    held.clear();
    check(Pool::release_pooled() == 9 * R && Pool::reserved_bytes() == R &&
          Pool::locked_bytes() == R && Pool::deferred_bytes() == 9 * R &&
          Pool::logical_reserved_bytes() == 10 * R && unpins == unpin_before + 9,
          "only nine confirmed idle blocks are released; quarantine remains charged");
    Bytes new_save;
    throw_pin_at = pins + 1;
    check(!Pool::resize_checkpoint(new_save, R) && new_save.empty() && Pool::reserved_bytes() == 2 * R &&
          Pool::exact_accounting().quarantined_bytes == 2 * R && Pool::deferred_bytes() == 8 * R,
          "uncertain registration callback keeps pre-created metadata and quarantines the allocation");
    throw_pin_at = -1;
    check(Pool::resize_checkpoint(new_save, R) && Pool::reserved_bytes() == 3 * R,
          "another logical block can be re-materialized");
    new_save = Bytes();
    check(Pool::release_pooled() == R && Pool::reserved_bytes() == 2 * R &&
          Pool::exact_accounting().quarantined_bytes == 2 * R,
          "confirmed release cannot reclaim either uncertain registration");
}

void rollback() {
    check(reserve(7, false), "first eager reservation");
    room = 3 * R;
    consume_room = true;
    drain_room_at = pins + 1;
    const int gap_before = pins;
    check(!reserve(3, false) && pins == gap_before + 1 && unpins == 1 &&
          Pool::logical_reserved_bytes() == 7 * R && Pool::reserved_bytes() == 7 * R &&
          Pool::exact_accounting().blocks == 7,
          "room disappearance after first eager pin rolls back instead of pinning the next");
    drain_room_at = -1;
    consume_room = false;
    room = UINT64_MAX;
    const int unpin_base = unpins;
    fail_pin_at = pins + 2;
    check(!reserve(3, false) && Pool::logical_reserved_bytes() == 7 * R &&
          Pool::reserved_bytes() == 7 * R && Pool::locked_bytes() == 7 * R &&
          Pool::exact_accounting().blocks == 7 && unpins == unpin_base + 1,
          "partial eager top-up pin refusal rolls back healthy newly pinned block");
    fail_pin_at = pins + 2;
    refuse_all_unpins = true;
    check(!reserve(3, false) && Pool::logical_reserved_bytes() == 8 * R &&
          Pool::reserved_bytes() == 8 * R && Pool::locked_bytes() == 8 * R &&
          Pool::exact_accounting().quarantined_bytes == R && unpins == unpin_base + 1,
          "rollback unregister refusal retains orphaned block in quarantine");
    fail_pin_at = -1;
    refuse_all_unpins = false;
    const int before = pins;
    check(!reserve(3, false) && pins == before, "startup with an uncertain block cannot add another reservation");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (std::strcmp(argv[1], "lazy") == 0) paired(true);
    else if (std::strcmp(argv[1], "eager") == 0) paired(false);
    else if (std::strcmp(argv[1], "rollback") == 0) rollback();
    else return 2;
    std::printf("checkpoint_pool_exact_test %s: %s\n", argv[1], fails ? "FAIL" : "PASS");
    return fails != 0;
}
