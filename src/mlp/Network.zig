const std = @import("std");

const dataset = @import("dataset.zig");

const Self = @This();

topology: []const usize,
activation: Activation,
layers: []Layer,
parameters: []f64,
gradients: []f64,

pub const maximum_width = 1024;

pub const Activation = enum {
    sigmoid,
    tanh,
    relu,

    fn apply(self: Activation, value: f64) f64 {
        return switch (self) {
            .sigmoid => 1 / (1 + @exp(-value)),
            .tanh => std.math.tanh(value),
            .relu => @max(0, value),
        };
    }

    fn derivative(self: Activation, output: f64) f64 {
        return switch (self) {
            .sigmoid => output * (1 - output),
            .tanh => 1 - output * output,
            .relu => @floatFromInt(@intFromBool(output > 0)),
        };
    }
};

pub const Initializer = enum {
    heUniform,
    xavierUniform,

    fn limit(self: Initializer, input_count: usize, output_count: usize) f64 {
        const fan: usize = switch (self) {
            .heUniform => input_count,
            .xavierUniform => input_count + output_count,
        };

        return @sqrt(6 / @as(f64, @floatFromInt(fan)));
    }
};

const Layer = struct {
    weights: []f64,
    biases: []f64,
    weight_gradients: []f64,
    bias_gradients: []f64,
    outputs: []f64,
    deltas: []f64,

    fn inputCount(self: Layer) usize {
        return @divExact(self.weights.len, self.biases.len);
    }

    pub fn weightsOf(self: Layer, neuron: usize) []f64 {
        return self.weights[neuron * self.inputCount() ..][0..self.inputCount()];
    }

    fn computeWeightedSums(self: Layer, inputs: []const f64) void {
        for (self.outputs, self.biases, 0..) |*output, bias, neuron| {
            output.* = bias;

            for (inputs, self.weightsOf(neuron)) |input, weight| {
                output.* += input * weight;
            }
        }
    }

    fn propagateDeltas(self: Layer, previous: Layer, activation: Activation) void {
        @memset(previous.deltas, 0);

        for (self.deltas, 0..) |delta, neuron| {
            for (previous.deltas, self.weightsOf(neuron)) |*previous_delta, weight| {
                previous_delta.* += delta * weight;
            }
        }

        for (previous.deltas, previous.outputs) |*delta, output| {
            delta.* *= activation.derivative(output);
        }
    }

    fn accumulateGradients(self: Layer, inputs: []const f64) void {
        for (self.deltas, self.bias_gradients, 0..) |delta, *bias_gradient, neuron| {
            const weight_gradients = self.weight_gradients[neuron * inputs.len ..][0..inputs.len];

            for (weight_gradients, inputs) |*weight_gradient, input| {
                weight_gradient.* += delta * input;
            }

            bias_gradient.* += delta;
        }
    }
};

pub fn init(allocator: std.mem.Allocator, topology: []const usize, activation: Activation) !Self {
    std.debug.assert(isValidTopology(topology));

    const parameter_count = countParameters(topology);
    const parameters = try allocator.alloc(f64, parameter_count);
    const gradients = try allocator.alloc(f64, parameter_count);
    const layers = try allocator.alloc(Layer, topology.len - 1);
    var offset: usize = 0;

    for (layers, topology[0 .. topology.len - 1], topology[1..]) |*layer, input_count, output_count| {
        const weight_count = input_count * output_count;

        layer.* = .{
            .weights = parameters[offset..][0..weight_count],
            .biases = parameters[offset + weight_count ..][0..output_count],
            .weight_gradients = gradients[offset..][0..weight_count],
            .bias_gradients = gradients[offset + weight_count ..][0..output_count],
            .outputs = try allocator.alloc(f64, output_count),
            .deltas = try allocator.alloc(f64, output_count),
        };

        offset += weight_count + output_count;
    }

    std.debug.assert(offset == parameter_count);
    @memset(parameters, 0);
    @memset(gradients, 0);

    return .{
        .topology = topology,
        .activation = activation,
        .layers = layers,
        .parameters = parameters,
        .gradients = gradients,
    };
}

pub fn isValidTopology(topology: []const usize) bool {
    if (topology.len < 2 or topology[0] != dataset.feature_count or topology[topology.len - 1] != dataset.class_count) {
        return false;
    }

    for (topology) |width| {
        if (width == 0 or width > maximum_width) {
            return false;
        }
    }

    return true;
}

pub fn countParameters(topology: []const usize) usize {
    var count: usize = 0;

    for (topology[0 .. topology.len - 1], topology[1..]) |input_count, output_count| {
        count += (input_count + 1) * output_count;
    }

    return count;
}

pub fn areFinite(values: []const f64) bool {
    for (values) |value| {
        if (!std.math.isFinite(value)) {
            return false;
        }
    }

    return true;
}

pub fn randomize(self: Self, random: std.Random, initializer: Initializer) void {
    for (self.layers) |layer| {
        const limit = initializer.limit(layer.inputCount(), layer.biases.len);

        for (layer.weights) |*weight| {
            weight.* = (random.float(f64) * 2 - 1) * limit;
        }
    }
}

pub fn forward(self: Self, features: []const f64) *const [dataset.class_count]f64 {
    const output_layer = self.layers[self.layers.len - 1];
    var inputs = features;

    for (self.layers[0 .. self.layers.len - 1]) |layer| {
        layer.computeWeightedSums(inputs);

        for (layer.outputs) |*output| {
            output.* = self.activation.apply(output.*);
        }

        inputs = layer.outputs;
    }

    output_layer.computeWeightedSums(inputs);
    softmax(output_layer.outputs);

    return output_layer.outputs[0..dataset.class_count];
}

pub fn backward(self: Self, features: []const f64, diagnosis: dataset.Diagnosis) void {
    const output_layer = self.layers[self.layers.len - 1];

    @memcpy(output_layer.deltas, output_layer.outputs);
    output_layer.deltas[@backingInt(diagnosis)] -= 1;

    var index = self.layers.len - 1;

    while (index > 0) : (index -= 1) {
        const previous = self.layers[index - 1];

        self.layers[index].propagateDeltas(previous, self.activation);
        self.layers[index].accumulateGradients(previous.outputs);
    }

    self.layers[0].accumulateGradients(features);
}

fn softmax(values: []f64) void {
    const maximum = std.mem.max(f64, values);
    var sum: f64 = 0;

    for (values) |*value| {
        value.* = @exp(value.* - maximum);
        sum += value.*;
    }

    for (values) |*value| {
        value.* /= sum;
    }
}

test "backpropagation matches numerical gradients" {
    const step = 1e-5;

    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();

    var engine: std.Random.DefaultPrng = .init(42);
    const random = engine.random();
    var features: [dataset.feature_count]f64 = undefined;

    for (&features) |*feature| {
        feature.* = random.floatNorm(f64);
    }

    for (std.enums.values(Activation)) |activation| {
        const network: Self = try .init(arena.allocator(), &.{ dataset.feature_count, 6, 5, dataset.class_count }, activation);
        network.randomize(random, .xavierUniform);

        _ = network.forward(&features);
        network.backward(&features, .malignant);

        for (network.parameters, network.gradients) |*parameter, gradient| {
            const original = parameter.*;

            parameter.* = original + step;
            const loss_above = -@log(network.forward(&features)[@backingInt(dataset.Diagnosis.malignant)]);
            parameter.* = original - step;
            const loss_below = -@log(network.forward(&features)[@backingInt(dataset.Diagnosis.malignant)]);
            parameter.* = original;

            try std.testing.expectApproxEqAbs((loss_above - loss_below) / (2 * step), gradient, 1e-7);
        }
    }
}

test "softmax is a stable probability distribution" {
    var values = [_]f64{ 1000, 1001 };
    softmax(&values);

    try std.testing.expectApproxEqAbs(1, values[0] + values[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.7310585786300049, values[1], 1e-12);
}
