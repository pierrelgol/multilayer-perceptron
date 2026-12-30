const std = @import("std");

const dataset = @import("dataset.zig");
const Network = @import("Network.zig");

const Self = @This();

loss: f64,
accuracy: f64,
precision: f64,
recall: f64,
f1_score: f64,
confusion: Confusion,

pub const Confusion = struct {
    true_positives: usize,
    false_positives: usize,
    true_negatives: usize,
    false_negatives: usize,

    pub const empty: Confusion = .{
        .true_positives = 0,
        .false_positives = 0,
        .true_negatives = 0,
        .false_negatives = 0,
    };

    fn add(self: *Confusion, actual: dataset.Diagnosis, predicted: dataset.Diagnosis) void {
        const counter = switch (predicted) {
            .malignant => switch (actual) {
                .malignant => &self.true_positives,
                .benign => &self.false_positives,
            },
            .benign => switch (actual) {
                .malignant => &self.false_negatives,
                .benign => &self.true_negatives,
            },
        };

        counter.* += 1;
    }
};

const smallest_probability = 1e-15;

pub fn evaluate(network: Network, samples: []const dataset.Sample) Self {
    std.debug.assert(samples.len > 0);

    var confusion: Confusion = .empty;
    var loss_sum: f64 = 0;

    for (samples) |sample| {
        const probabilities = network.forward(&sample.features);

        loss_sum += categoricalCrossEntropy(probabilities, sample.diagnosis);
        confusion.add(sample.diagnosis, classify(probabilities));
    }

    const correct = confusion.true_positives + confusion.true_negatives;
    const mistakes = confusion.false_positives + confusion.false_negatives;

    return .{
        .loss = loss_sum / @as(f64, @floatFromInt(samples.len)),
        .accuracy = ratio(correct, samples.len),
        .precision = ratio(confusion.true_positives, confusion.true_positives + confusion.false_positives),
        .recall = ratio(confusion.true_positives, confusion.true_positives + confusion.false_negatives),
        .f1_score = ratio(2 * confusion.true_positives, 2 * confusion.true_positives + mistakes),
        .confusion = confusion,
    };
}

pub fn classify(probabilities: *const [dataset.class_count]f64) dataset.Diagnosis {
    return @fromBackingInt(@intCast(std.mem.findMax(f64, probabilities)));
}

pub fn categoricalCrossEntropy(probabilities: *const [dataset.class_count]f64, actual: dataset.Diagnosis) f64 {
    return @log(1 / @max(probabilities[@backingInt(actual)], smallest_probability));
}

pub fn binaryCrossEntropy(malignant_probability: f64, actual: dataset.Diagnosis) f64 {
    const label: f64 = @floatFromInt(@backingInt(actual));
    const probability = std.math.clamp(
        malignant_probability,
        smallest_probability,
        1 - smallest_probability,
    );

    return -(label * @log(probability) + (1 - label) * @log(1 - probability));
}

fn ratio(numerator: usize, denominator: usize) f64 {
    if (denominator == 0) {
        return 0;
    }

    return @as(f64, @floatFromInt(numerator)) / @as(f64, @floatFromInt(denominator));
}

test "two-class cross-entropies agree" {
    for (std.enums.values(dataset.Diagnosis)) |diagnosis| {
        try std.testing.expectApproxEqAbs(
            categoricalCrossEntropy(&.{ 0.3, 0.7 }, diagnosis),
            binaryCrossEntropy(0.7, diagnosis),
            1e-12,
        );
    }
}
