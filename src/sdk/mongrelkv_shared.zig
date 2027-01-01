//! Cross-unit shared MongrelKV admission cache and hydrated GPU residency registry.
//! Keeps one process-wide instance across host and MLX engine compilation units under `-Dunits`.

const shared = @import("util/shared.zig");
const mongrelkv = @import("mongrelkv/root.zig");

pub const hydrated_registry_shared = shared.Shared(
    mongrelkv.HydratedResidencyRegistry,
    "mongrelkv_hydrated_registry",
    .{},
    @This(),
);

pub const admission_cache_shared = shared.Shared(
    mongrelkv.PageAdmissionCache,
    "mongrelkv_admission_cache",
    .{},
    @This(),
);

pub inline fn hydratedRegistry() *mongrelkv.HydratedResidencyRegistry {
    return hydrated_registry_shared.get();
}

pub inline fn admissionCache() *mongrelkv.PageAdmissionCache {
    return admission_cache_shared.get();
}
