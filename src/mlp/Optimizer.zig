const std = @import("std");

const Self = @This();

kind: Kind,
learning_rate: f64,
step: f64,
momentums: []f64,
squared_averages: []f64,

pub const Kind = enum { sgd, nesterov, rmsprop, adam };

const momentum_decay = 0.9;
const rmsprop_decay = 0.9;
const adam_squared_decay = 0.999;
const epsilon = 1e-8;

pub fn init(allocator: std.mem.Allocator, kind: Kind, learning_rate: f64, parameter_count: usize) !Self {
    const momentums = try allocator.alloc(f64, parameter_count);
    const squared_averages = try allocator.alloc(f64, parameter_count);

    @memset(momentums, 0);
    @memset(squared_averages, 0);

    return .{
        .kind = kind,
        .learning_rate = learning_rate,
        .step = 0,
        .momentums = momentums,
        .squared_averages = squared_averages,
    };
}

pub fn update(self: *Self, parameters: []f64, gradients: []const f64) void {
    self.step += 1;

    switch (self.kind) {
        .sgd => self.updateSgd(parameters, gradients),
        .nesterov => self.updateNesterov(parameters, gradients),
        .rmsprop => self.updateRmsprop(parameters, gradients),
        .adam => self.updateAdam(parameters, gradients),
    }
}

fn updateSgd(self: Self, parameters: []f64, gradients: []const f64) void {
    for (parameters, gradients) |*parameter, gradient| {
        parameter.* -= self.learning_rate * gradient;
    }
}

fn updateNesterov(self: Self, parameters: []f64, gradients: []const f64) void {
    for (parameters, gradients, self.momentums) |*parameter, gradient, *velocity| {
        velocity.* = momentum_decay * velocity.* - self.learning_rate * gradient;
        parameter.* += momentum_decay * velocity.* - self.learning_rate * gradient;
    }
}

fn updateRmsprop(self: Self, parameters: []f64, gradients: []const f64) void {
    for (parameters, gradients, self.squared_averages) |*parameter, gradient, *squared_average| {
        squared_average.* = rmsprop_decay * squared_average.* + (1 - rmsprop_decay) * gradient * gradient;
        parameter.* -= self.learning_rate * gradient / (@sqrt(squared_average.*) + epsilon);
    }
}

fn updateAdam(self: Self, parameters: []f64, gradients: []const f64) void {
    const momentum_correction = 1 - std.math.pow(f64, momentum_decay, self.step);
    const squared_correction = 1 - std.math.pow(f64, adam_squared_decay, self.step);

    for (
        parameters,
        gradients,
        self.momentums,
        self.squared_averages,
    ) |*parameter, gradient, *momentum, *squared_average| {
        momentum.* = momentum_decay * momentum.* + (1 - momentum_decay) * gradient;
        squared_average.* = adam_squared_decay * squared_average.* +
            (1 - adam_squared_decay) * gradient * gradient;

        const corrected_momentum = momentum.* / momentum_correction;
        const corrected_average = squared_average.* / squared_correction;

        parameter.* -= self.learning_rate * corrected_momentum / (@sqrt(corrected_average) + epsilon);
    }
}

test "two updates match the published formulas" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();

    const expected = std.enums.EnumArray(Kind, f64).init(.{
        .sgd = 0.8,
        .nesterov = 0.539,
        .rmsprop = 0.4543565,
        .adam = 0.8,
    });

    for (std.enums.values(Kind)) |kind| {
        var parameters = [_]f64{1};
        var optimizer: Self = try .init(arena.allocator(), kind, 0.1, 1);

        optimizer.update(&parameters, &.{1});
        optimizer.update(&parameters, &.{1});

        try std.testing.expectApproxEqAbs(expected.get(kind), parameters[0], 1e-6);
    }
}
