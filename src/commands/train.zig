const std = @import("std");

const dataset = @import("../mlp/dataset.zig");
const Metrics = @import("../mlp/Metrics.zig");
const Model = @import("../mlp/Model.zig");
const Scaler = @import("../mlp/Scaler.zig");
const Trainer = @import("../mlp/Trainer.zig");
const report = @import("../report.zig");
const storage = @import("../storage.zig");
const Curves = @import("../ui/Curves.zig");

pub const summary = "train a network, save it and display its learning curves";

pub const Options = struct {
    train: []const u8,
    valid: []const u8,
    model: []const u8,
    history: []const u8,
    training: Trainer.Options,
    epochs: usize,
    patience: usize,
    headless: bool,

    pub const default: Options = .{
        .train = "data_train.csv",
        .valid = "data_valid.csv",
        .model = "model.zon",
        .history = "history.zon",
        .training = .default,
        .epochs = 84,
        .patience = 0,
        .headless = false,
    };
};

pub fn run(io: std.Io, allocator: std.mem.Allocator, writer: *std.Io.Writer, options: Options) !void {
    if (options.epochs == 0) {
        return report.fail("--epochs must be positive", .{});
    }

    try storage.requireDistinct(allocator, &.{ options.train, options.valid, options.model, options.history });

    const train = try dataset.load(io, allocator, options.train);
    const valid = try dataset.load(io, allocator, options.valid);
    const scaler: Scaler = .fit(train);

    scaler.apply(train);
    scaler.apply(valid);

    var trainer: Trainer = try .init(allocator, options.training, train, valid);

    try writer.print("x_train shape : ({d}, {d})\nx_valid shape : ({d}, {d})\n", .{
        train.len,
        dataset.feature_count,
        valid.len,
        dataset.feature_count,
    });

    const history = try fit(allocator, writer, &trainer, options.epochs, options.patience);

    try writer.print("> saving model '{s}' and history '{s}' to disk...\n", .{ options.model, options.history });
    try writer.flush();

    try storage.save(io, allocator, options.model, Model{
        .topology = trainer.network.topology,
        .activation = trainer.network.activation,
        .scaler = scaler,
        .parameters = trainer.network.parameters,
    });
    try storage.save(io, allocator, options.history, history);

    if (!options.headless) {
        try Curves.show(allocator, &.{.{ .label = @tagName(options.training.optimizer), .records = history }});
    }
}

fn fit(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    trainer: *Trainer,
    epochs: usize,
    patience: usize,
) ![]const Trainer.Record {
    const best_parameters = try allocator.dupe(f64, trainer.network.parameters);
    var history: std.ArrayList(Trainer.Record) = .empty;
    var best_loss = std.math.inf(f64);
    var best_epoch: usize = 0;

    for (0..epochs) |index| {
        const epoch = index + 1;
        const record = try trainer.runEpoch();

        try history.append(allocator, record);
        try writeRecord(writer, epoch, epochs, record);

        if (patience == 0) {
            continue;
        }

        if (record.valid.loss < best_loss) {
            best_loss = record.valid.loss;
            best_epoch = epoch;
            @memcpy(best_parameters, trainer.network.parameters);
        } else if (epoch - best_epoch >= patience) {
            try writer.print("early stopping: no better val_loss for {d} epochs\n", .{patience});
            break;
        }
    }

    if (patience > 0) {
        try writer.print("restoring epoch {d} - val_loss: {d:.4}\n", .{ best_epoch, best_loss });
        @memcpy(trainer.network.parameters, best_parameters);
    }

    return history.items;
}

fn writeRecord(writer: *std.Io.Writer, epoch: usize, epochs: usize, record: Trainer.Record) !void {
    try writer.print("epoch {d:0>2}/{d:0>2}", .{ epoch, epochs });
    try writeMetrics(writer, "", record.train);
    try writeMetrics(writer, "val_", record.valid);
    try writer.writeByte('\n');
    try writer.flush();
}

fn writeMetrics(writer: *std.Io.Writer, prefix: []const u8, metrics: Metrics) !void {
    try writer.print(" - {s}loss: {d:.4} - {s}acc: {d:.4} - {s}f1: {d:.4}", .{
        prefix,
        metrics.loss,
        prefix,
        metrics.accuracy,
        prefix,
        metrics.f1_score,
    });
}
