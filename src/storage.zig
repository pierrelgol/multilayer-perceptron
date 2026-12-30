const std = @import("std");

const report = @import("report.zig");

pub fn read(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![:0]const u8 {
    return std.Io.Dir.cwd().readFileAllocOptions(io, path, allocator, .unlimited, .of(u8), 0) catch |err| {
        return report.fail("cannot read '{s}': {t}", .{ path, err });
    };
}

pub fn write(io: std.Io, path: []const u8, bytes: []const u8) !void {
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes }) catch |err| {
        return report.fail("cannot write '{s}': {t}", .{ path, err });
    };
}

pub fn requireDistinct(allocator: std.mem.Allocator, paths: []const []const u8) !void {
    for (paths, 1..) |path, next| {
        const resolved_path = try std.fs.path.resolveAlloc(allocator, &.{path});

        for (paths[next..]) |other_path| {
            if (std.mem.eql(u8, resolved_path, try std.fs.path.resolveAlloc(allocator, &.{other_path}))) {
                return report.fail("'{s}' is used for two different files", .{path});
            }
        }
    }
}

pub fn load(comptime Value: type, io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Value {
    const source = try read(io, allocator, path);
    var diagnostics: std.zon.parse.Diagnostics = undefined;

    return std.zon.parse.fromSlice(Value, .{
        .gpa = allocator,
        .arena = allocator,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| switch (err) {
        error.OutOfMemory => err,
        error.ParseZon => report.fail("{f}", .{diagnostics.fmt(path)}),
    };
}

pub fn save(io: std.Io, allocator: std.mem.Allocator, path: []const u8, value: anytype) !void {
    var bytes: std.Io.Writer.Allocating = .init(allocator);

    try std.zon.stringify.serialize(value, .{}, &bytes.writer);
    try write(io, path, bytes.written());
}
