const std = @import("std");

const dataset = @import("../mlp/dataset.zig");
const report = @import("../report.zig");
const storage = @import("../storage.zig");

pub const summary = "separate a dataset into a training and a validation part";

pub const Options = struct {
    dataset: []const u8,
    train: []const u8,
    valid: []const u8,
    ratio: f64,
    seed: u64,

    pub const default: Options = .{
        .dataset = "doc/multilayer_perceptron.csv",
        .train = "data_train.csv",
        .valid = "data_valid.csv",
        .ratio = 0.8,
        .seed = 1,
    };
};

pub fn run(io: std.Io, allocator: std.mem.Allocator, writer: *std.Io.Writer, options: Options) !void {
    if (!(options.ratio > 0 and options.ratio < 1)) {
        return report.fail("--ratio must be between 0 and 1", .{});
    }

    try storage.requireDistinct(allocator, &.{ options.dataset, options.train, options.valid });

    const samples = try dataset.load(io, allocator, options.dataset);
    const train_count: usize = @round(options.ratio * @as(f64, @floatFromInt(samples.len)));

    if (train_count == 0 or train_count == samples.len) {
        return report.fail("--ratio {d} leaves an empty part", .{options.ratio});
    }

    var engine: std.Random.DefaultPrng = .init(options.seed);
    engine.random().shuffle(dataset.Sample, samples);

    try dataset.save(io, allocator, options.train, samples[0..train_count]);
    try dataset.save(io, allocator, options.valid, samples[train_count..]);

    try writer.print("{s}: {d} samples\n{s}: {d} samples\n", .{
        options.train,
        train_count,
        options.valid,
        samples.len - train_count,
    });
}
