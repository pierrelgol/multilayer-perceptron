const std = @import("std");

const dataset = @import("../mlp/dataset.zig");
const Metrics = @import("../mlp/Metrics.zig");
const Model = @import("../mlp/Model.zig");

pub const summary = "predict a dataset with a saved model and evaluate it";

pub const Options = struct {
    dataset: []const u8,
    model: []const u8,

    pub const default: Options = .{
        .dataset = "data_valid.csv",
        .model = "model.zon",
    };
};

pub fn run(io: std.Io, allocator: std.mem.Allocator, writer: *std.Io.Writer, options: Options) !void {
    const model: Model = try .load(io, allocator, options.model);
    const network = try model.createNetwork(allocator);
    const samples = try dataset.load(io, allocator, options.dataset);
    var loss_sum: f64 = 0;

    model.scaler.apply(samples);

    for (samples) |sample| {
        const probabilities = network.forward(&sample.features);
        const malignant_probability = probabilities[@backingInt(dataset.Diagnosis.malignant)];
        const predicted = Metrics.classify(probabilities);

        loss_sum += Metrics.binaryCrossEntropy(malignant_probability, sample.diagnosis);

        try writer.print("{s: >10}  actual: {t: <9}  predicted: {t: <9}  p(malignant): {d:.4}{s}\n", .{
            sample.identifier,
            sample.diagnosis,
            predicted,
            malignant_probability,
            mistakeMarker(sample.diagnosis, predicted),
        });
    }

    const metrics: Metrics = .evaluate(network, samples);

    try writer.print(
        \\
        \\binary cross-entropy: {d:.4}
        \\accuracy:  {d:.4}
        \\precision: {d:.4}
        \\recall:    {d:.4}
        \\f1 score:  {d:.4}
        \\
    , .{
        loss_sum / @as(f64, @floatFromInt(samples.len)),
        metrics.accuracy,
        metrics.precision,
        metrics.recall,
        metrics.f1_score,
    });
}

fn mistakeMarker(actual: dataset.Diagnosis, predicted: dataset.Diagnosis) []const u8 {
    if (actual == predicted) {
        return "";
    }

    return "  <- wrong";
}
