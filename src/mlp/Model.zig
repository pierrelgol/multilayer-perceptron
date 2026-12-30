const std = @import("std");

const report = @import("../report.zig");
const storage = @import("../storage.zig");
const Network = @import("Network.zig");
const Scaler = @import("Scaler.zig");

const Self = @This();

topology: []const usize,
activation: Network.Activation,
scaler: Scaler,
parameters: []const f64,

pub fn load(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Self {
    const self = try storage.load(Self, io, allocator, path);

    if (!self.isValid()) {
        return report.fail("'{s}' is not a valid model", .{path});
    }

    return self;
}

fn isValid(self: Self) bool {
    return Network.isValidTopology(self.topology) and
        self.parameters.len == Network.countParameters(self.topology) and
        Network.areFinite(self.parameters) and
        Network.areFinite(&self.scaler.means) and
        Network.areFinite(&self.scaler.deviations) and
        std.mem.min(f64, &self.scaler.deviations) > 0;
}

pub fn createNetwork(self: Self, allocator: std.mem.Allocator) !Network {
    const network: Network = try .init(allocator, self.topology, self.activation);
    @memcpy(network.parameters, self.parameters);

    return network;
}
