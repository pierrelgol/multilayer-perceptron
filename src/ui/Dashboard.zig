const std = @import("std");

const c = @import("raylib");

const dataset = @import("../mlp/dataset.zig");
const Optimizer = @import("../mlp/Optimizer.zig");
const Scaler = @import("../mlp/Scaler.zig");
const Trainer = @import("../mlp/Trainer.zig");
const Canvas = @import("Canvas.zig");
const DataScene = @import("DataScene.zig");
const LiveRun = @import("LiveRun.zig");
const NetworkScene = @import("NetworkScene.zig");
const RaceScene = @import("RaceScene.zig");
const theme = @import("theme.zig");
const TrainingScene = @import("TrainingScene.zig");

const Self = @This();

canvas: Canvas,
scene: Scene,
data: DataScene,
network: NetworkScene,
training: TrainingScene,
race: RaceScene,

const Scene = enum { data, network, training, optimizers };

const header_height = 40;

pub fn init(
    allocator: std.mem.Allocator,
    canvas: Canvas,
    options: Trainer.Options,
    epochs: usize,
    train: []const dataset.Sample,
    valid: []const dataset.Sample,
    scaler: Scaler,
) !Self {
    var runs: [std.enums.values(Optimizer.Kind).len]LiveRun = undefined;

    for (&runs, std.enums.values(Optimizer.Kind)) |*run, kind| {
        var run_options = options;

        run_options.optimizer = kind;
        run.* = try .init(allocator, run_options, train, valid);
    }

    return .{
        .canvas = canvas,
        .scene = .data,
        .data = .init(train, scaler),
        .network = .init(try .init(allocator, options, train, valid)),
        .training = .init(try .init(allocator, options, train, valid), epochs),
        .race = .init(runs, epochs),
    };
}

pub fn drawFrame(self: *Self) !void {
    var area = Canvas.bounds();

    c.ClearBackground(theme.background);

    for (std.enums.values(Scene), 0..) |scene, index| {
        const button: c.Rectangle = .{
            .x = area.x + 160 * @as(f32, @floatFromInt(index)),
            .y = area.y,
            .width = 152,
            .height = header_height - 6,
        };

        var label: [32]u8 = undefined;
        const text = std.fmt.bufPrint(&label, "{d} {t}", .{ index + 1, scene }) catch unreachable;

        if (self.canvas.button(button, text, scene == self.scene) or c.IsKeyPressed(c.KEY_ONE + @as(c_int, @intCast(index)))) {
            self.scene = scene;
        }
    }

    self.canvas.write(area.x + area.width, area.y + 8, .right, theme.body, theme.secondary, "multilayer perceptron", .{});
    area.y += header_height + 8;
    area.height -= header_height + 8;

    switch (self.scene) {
        .data => self.data.drawFrame(self.canvas, area),
        .network => self.network.drawFrame(self.canvas, area),
        .training => try self.training.drawFrame(self.canvas, area),
        .optimizers => try self.race.drawFrame(self.canvas, area),
    }
}
