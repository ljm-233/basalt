#pragma once

#include <string>

namespace basalt::program::serve {
// A restore may have written some of the destination's running state. A cache miss
// may reread; an actual failed transfer must not pass through a cache-miss fallback.
struct RunningRestoreFailure { std::string reason; };
}  // namespace basalt::program::serve
