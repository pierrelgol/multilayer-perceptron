const std = @import("std");

const c = @import("raylib");

const dataset = @import("../mlp/dataset.zig");
const Scaler = @import("../mlp/Scaler.zig");
const Trainer = @import("../mlp/Trainer.zig");
const Canvas = @import("../ui/Canvas.zig");
const Dashboard = @import("../ui/Dashboard.zig");

pub const summary = "explore the data and watch the network learn";

pub const Options = struct {
    train: []const u8,
    valid: []const u8,
    training: Trainer.Options,
    epochs: usize,

    pub const default: Options = .{
        .train = "data_train.csv",
        .valid = "data_valid.csv",
        .training = .default,
        .epochs = 200,
    };
};

pub fn run(io: std.Io, allocator: std.mem.Allocator, _: *std.Io.Writer, options: Options) !void {
    const train = try dataset.load(io, allocator, options.train);
    const valid = try dataset.load(io, allocator, options.valid);
    const scaler: Scaler = .fit(train);

    scaler.apply(train);
    scaler.apply(valid);

    const canvas: Canvas = try .open("mlp - visualize");
    defer canvas.close();

    var dashboard: Dashboard = try .init(allocator, canvas, options.training, options.epochs, train, valid, scaler);

    while (!c.WindowShouldClose()) {
        c.BeginDrawing();
        defer c.EndDrawing();

        try dashboard.drawFrame();
    }
}
