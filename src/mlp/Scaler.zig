const std = @import("std");

const dataset = @import("dataset.zig");

const Self = @This();

means: [dataset.feature_count]f64,
deviations: [dataset.feature_count]f64,

pub fn fit(samples: []const dataset.Sample) Self {
    std.debug.assert(samples.len > 0);

    const count: f64 = @floatFromInt(samples.len);
    var self: Self = undefined;

    for (&self.means, &self.deviations, 0..) |*mean, *deviation, index| {
        var sum: f64 = 0;

        for (samples) |sample| {
            sum += sample.features[index];
        }

        mean.* = sum / count;

        var squared_distances: f64 = 0;

        for (samples) |sample| {
            squared_distances += std.math.pow(f64, sample.features[index] - mean.*, 2);
        }

        deviation.* = @sqrt(squared_distances / count);

        if (deviation.* == 0) {
            deviation.* = 1;
        }
    }

    return self;
}

pub fn apply(self: *const Self, samples: []dataset.Sample) void {
    for (samples) |*sample| {
        for (&sample.features, self.means, self.deviations) |*feature, mean, deviation| {
            feature.* = (feature.* - mean) / deviation;
        }
    }
}

test "scaled features have zero mean and unit deviation" {
    var samples: [4]dataset.Sample = undefined;

    for (&samples, 0..) |*sample, index| {
        sample.features = @splat(@floatFromInt(index * index));
    }

    fit(&samples).apply(&samples);
    const scaled = fit(&samples);

    for (scaled.means, scaled.deviations) |mean, deviation| {
        try std.testing.expectApproxEqAbs(0, mean, 1e-12);
        try std.testing.expectApproxEqAbs(1, deviation, 1e-12);
    }
}
