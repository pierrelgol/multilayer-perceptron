const std = @import("std");

const arguments = @import("arguments.zig");
const report = @import("report.zig");

const commands = struct {
    pub const split = @import("commands/split.zig");
    pub const train = @import("commands/train.zig");
    pub const predict = @import("commands/predict.zig");
    pub const compare = @import("commands/compare.zig");
    pub const visualize = @import("commands/visualize.zig");
};

const Command = std.meta.DeclEnum(commands);

pub fn main(init: std.process.Init) u8 {
    run(init) catch |err| {
        if (err != error.InvalidInput) {
            std.debug.print("error: {t}\n", .{err});
        }

        return 1;
    };

    return 0;
}

fn run(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const values = try init.minimal.args.toSlice(allocator);

    var buffer: [4096]u8 = undefined;
    var file_writer: std.Io.File.Writer = .initStreaming(.stdout(), init.io, &buffer);
    const writer = &file_writer.interface;

    if (values.len < 2 or std.mem.eql(u8, values[1], "--help")) {
        try writeUsage(writer);
        return writer.flush();
    }

    const command = std.meta.stringToEnum(Command, values[1]) orelse {
        return report.fail("unknown command '{s}', try 'mlp --help'", .{values[1]});
    };

    switch (command) {
        inline else => |tag| {
            const module = @field(commands, @tagName(tag));
            const options = try arguments.parse(module.Options, allocator, values[2..]);

            try module.run(init.io, allocator, writer, options);
        },
    }

    try writer.flush();
}

fn writeUsage(writer: *std.Io.Writer) !void {
    try writer.writeAll("usage: mlp <command> [--option value...]\n");

    inline for (comptime std.enums.values(Command)) |command| {
        const module = @field(commands, @tagName(command));

        try writer.print("\n{t}: {s}\n", .{ command, module.summary });
        try arguments.writeOptions(writer, module.Options.default);
    }
}

test {
    _ = arguments;
    _ = @import("mlp/dataset.zig");
    _ = @import("mlp/Metrics.zig");
    _ = @import("mlp/Network.zig");
    _ = @import("mlp/Optimizer.zig");
    _ = @import("mlp/Scaler.zig");
    _ = @import("ui/chart.zig");
}
