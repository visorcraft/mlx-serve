//! Root of `zig build mongrelkv-test`: the hermetic MongrelKV graph, rooted at src/ so it can import `src/env.zig`.
test {
    _ = @import("sdk/mongrelkv/conformance_test.zig");
}
