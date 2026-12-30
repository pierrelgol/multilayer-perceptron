const std = @import("std");

const report = @import("report.zig");

pub fn parse(comptime Options: type, allocator: std.mem.Allocator, arguments: []const [:0]const u8) !Options {
    var options: Options = .default;
    var start: usize = 0;

    while (start < arguments.len) {
        const flag = arguments[start];

        if (!isFlag(flag)) {
            return report.fail("expected an option, got '{s}'", .{flag});
        }

        var end = start + 1;

        while (end < arguments.len and !isFlag(arguments[end])) {
            end += 1;
        }

        if (!try assign(allocator, &options, flag, arguments[start + 1 .. end])) {
            return report.fail("unknown option '{s}', try 'mlp --help'", .{flag});
        }

        start = end;
    }

    return options;
}

pub fn writeOptions(writer: *std.Io.Writer, options: anytype) !void {
    const info = @typeInfo(@TypeOf(options)).@"struct";

    inline for (info.field_names, info.field_types) |name, Field| {
        const value = @field(options, name);

        if (@typeInfo(Field) == .@"struct") {
            try writeOptions(writer, value);
        } else {
            try writer.print("  --{s: <14}", .{name});
            try writeValue(writer, value);
            try writer.writeByte('\n');
        }
    }
}

fn writeValue(writer: *std.Io.Writer, value: anytype) !void {
    const Value = @TypeOf(value);

    if (Value == []const u8) {
        return writer.print(" {s}", .{value});
    }

    switch (@typeInfo(Value)) {
        .pointer => {
            for (value) |item| {
                try writeValue(writer, item);
            }
        },
        .@"enum" => {
            try writer.print(" {t}  (", .{value});

            for (std.enums.values(Value), 0..) |choice, index| {
                if (index > 0) {
                    try writer.writeAll(" | ");
                }

                try writer.print("{t}", .{choice});
            }

            try writer.writeByte(')');
        },
        else => try writer.print(" {}", .{value}),
    }
}

fn isFlag(argument: []const u8) bool {
    return std.mem.startsWith(u8, argument, "--");
}

fn assign(allocator: std.mem.Allocator, options: anytype, flag: []const u8, values: []const [:0]const u8) !bool {
    const info = @typeInfo(@TypeOf(options.*)).@"struct";

    inline for (info.field_names, info.field_types) |name, Field| {
        const field = &@field(options, name);

        if (@typeInfo(Field) == .@"struct") {
            if (try assign(allocator, field, flag, values)) {
                return true;
            }
        } else if (std.mem.eql(u8, flag, "--" ++ name)) {
            field.* = try parseValues(Field, allocator, flag, values);
            return true;
        }
    }

    return false;
}

fn parseValues(comptime Value: type, allocator: std.mem.Allocator, flag: []const u8, values: []const [:0]const u8) !Value {
    if (Value == bool) {
        if (values.len > 0) {
            return report.fail("{s} takes no value", .{flag});
        }

        return true;
    }

    if (Value != []const u8 and @typeInfo(Value) == .pointer) {
        const Item = @typeInfo(Value).pointer.child;
        const items = try allocator.alloc(Item, values.len);

        for (items, values) |*item, value| {
            item.* = try parseValue(Item, flag, value);
        }

        return items;
    }

    if (values.len != 1) {
        return report.fail("{s} takes exactly one value", .{flag});
    }

    return parseValue(Value, flag, values[0]);
}

fn parseValue(comptime Value: type, flag: []const u8, value: []const u8) !Value {
    if (Value == []const u8) {
        return value;
    }

    const maybe_parsed: ?Value = switch (@typeInfo(Value)) {
        .int => std.fmt.parseInt(Value, value, 10) catch null,
        .float => std.fmt.parseFloat(Value, value) catch null,
        .@"enum" => std.meta.stringToEnum(Value, value),
        else => comptime unreachable,
    };

    return maybe_parsed orelse report.fail("invalid value '{s}' for {s}", .{ value, flag });
}

test parse {
    const Options = struct {
        layer: []const usize,
        nested: struct { rate: f64 },
        headless: bool,

        pub const default: @This() = .{ .layer = &.{24}, .nested = .{ .rate = 0.5 }, .headless = false };
    };

    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();

    const options = try parse(Options, arena.allocator(), &.{ "--layer", "8", "4", "--headless", "--rate", "0.1" });

    try std.testing.expectEqualSlices(usize, &.{ 8, 4 }, options.layer);
    try std.testing.expectEqual(0.1, options.nested.rate);
    try std.testing.expect(options.headless);
    try std.testing.expectError(error.InvalidInput, parse(Options, arena.allocator(), &.{ "--rate", "fast" }));
    try std.testing.expectError(error.InvalidInput, parse(Options, arena.allocator(), &.{"--unknown"}));
}
