const std = @import("std");

const Trainer = @import("../mlp/Trainer.zig");
const report = @import("../report.zig");
const storage = @import("../storage.zig");
const Curves = @import("../ui/Curves.zig");

pub const summary = "display the learning curves of several trainings on the same graphs";

pub const Options = struct {
    history: []const []const u8,

    pub const default: Options = .{ .history = &.{"history.zon"} };
};

const maximum_label_length = 16;

pub fn run(io: std.Io, allocator: std.mem.Allocator, _: *std.Io.Writer, options: Options) !void {
    if (options.history.len == 0) {
        return report.fail("--history needs at least one file", .{});
    }

    const curves = try allocator.alloc(Curves.Curve, options.history.len);

    for (curves, options.history) |*curve, path| {
        const name = std.fs.path.stem(path);
        const records = try storage.load([]const Trainer.Record, io, allocator, path);

        if (records.len == 0) {
            return report.fail("'{s}' contains no epoch", .{path});
        }

        curve.* = .{ .label = name[0..@min(name.len, maximum_label_length)], .records = records };
    }

    try Curves.show(allocator, curves);
}
