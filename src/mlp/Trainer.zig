const std = @import("std");

const report = @import("../report.zig");
const dataset = @import("dataset.zig");
const Metrics = @import("Metrics.zig");
const Network = @import("Network.zig");
const Optimizer = @import("Optimizer.zig");

const Self = @This();

network: Network,
optimizer: Optimizer,
engine: std.Random.DefaultPrng,
order: []usize,
batch_size: usize,
train: []const dataset.Sample,
valid: []const dataset.Sample,

const Loss = enum { categoricalCrossentropy };

pub const Options = struct {
    layer: []const usize,
    activation: Network.Activation,
    initializer: Network.Initializer,
    loss: Loss,
    optimizer: Optimizer.Kind,
    learning_rate: f64,
    batch_size: usize,
    seed: u64,

    pub const default: Options = .{
        .layer = &.{ 24, 24 },
        .activation = .sigmoid,
        .initializer = .heUniform,
        .loss = .categoricalCrossentropy,
        .optimizer = .sgd,
        .learning_rate = 0.0314,
        .batch_size = 8,
        .seed = 42,
    };
};

pub const Record = struct {
    train: Metrics,
    valid: Metrics,
};

pub fn init(allocator: std.mem.Allocator, options: Options, train: []const dataset.Sample, valid: []const dataset.Sample) !Self {
    const topology = try std.mem.concat(allocator, usize, &.{
        &.{dataset.feature_count},
        options.layer,
        &.{dataset.class_count},
    });

    if (options.layer.len == 0 or !Network.isValidTopology(topology)) {
        return report.fail("--layer needs at least one width between 1 and {d}", .{Network.maximum_width});
    }

    if (!(options.learning_rate > 0 and options.learning_rate <= 1)) {
        return report.fail("--learning_rate must be above 0 and at most 1", .{});
    }

    if (options.batch_size == 0) {
        return report.fail("--batch_size must be positive", .{});
    }

    const order = try allocator.alloc(usize, train.len);

    for (order, 0..) |*position, index| {
        position.* = index;
    }

    var self: Self = .{
        .network = try .init(allocator, topology, options.activation),
        .optimizer = try .init(allocator, options.optimizer, options.learning_rate, Network.countParameters(topology)),
        .engine = .init(options.seed),
        .order = order,
        .batch_size = options.batch_size,
        .train = train,
        .valid = valid,
    };

    self.network.randomize(self.engine.random(), options.initializer);

    return self;
}

pub fn runEpoch(self: *Self) !Record {
    self.engine.random().shuffle(usize, self.order);

    var batches = std.mem.window(usize, self.order, self.batch_size, self.batch_size);

    while (batches.next()) |batch| {
        self.descend(batch);
    }

    if (!Network.areFinite(self.network.parameters)) {
        return report.fail("training diverged, lower --learning_rate", .{});
    }

    return .{
        .train = .evaluate(self.network, self.train),
        .valid = .evaluate(self.network, self.valid),
    };
}

pub fn descend(self: *Self, batch: []const usize) void {
    const batch_size: f64 = @floatFromInt(batch.len);

    @memset(self.network.gradients, 0);

    for (batch) |index| {
        const sample = &self.train[index];

        _ = self.network.forward(&sample.features);
        self.network.backward(&sample.features, sample.diagnosis);
    }

    for (self.network.gradients) |*gradient| {
        gradient.* /= batch_size;
    }

    self.optimizer.update(self.network.parameters, self.network.gradients);
}
