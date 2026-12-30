const std = @import("std");

const c = @import("raylib");

const dataset = @import("../mlp/dataset.zig");
const Metrics = @import("../mlp/Metrics.zig");
const Network = @import("../mlp/Network.zig");
const Trainer = @import("../mlp/Trainer.zig");
const Canvas = @import("Canvas.zig");
const theme = @import("theme.zig");

const Self = @This();

trainer: Trainer,
sample_index: usize,
step: usize,
loss: f64,
updated_loss: f64,
focus: Focus,

const Focus = struct {
    layer: usize,
    neuron: usize,
};

const Phase = union(enum) {
    forward: usize,
    loss,
    backward: usize,
    update,
};

const maximum_visible_neurons = 32;
const input_layer = 0;

pub fn init(trainer: Trainer) Self {
    var self: Self = .{
        .trainer = trainer,
        .sample_index = 0,
        .step = 0,
        .loss = 0,
        .updated_loss = 0,
        .focus = .{ .layer = 1, .neuron = 0 },
    };

    self.computePass();

    return self;
}

pub fn advance(self: *Self) void {
    if (self.phase() == .update) {
        self.sample_index = (self.sample_index + 1) % self.trainer.train.len;
        self.step = 0;
        self.computePass();
    } else {
        self.step += 1;
    }

    switch (self.phase()) {
        .forward, .backward => |layer| self.focus = .{ .layer = layer, .neuron = 0 },
        .loss => {},
        .update => {
            self.trainer.descend(&.{self.sample_index});
            self.updated_loss = self.computeLoss();
        },
    }
}

pub fn drawFrame(self: *Self, canvas: Canvas, area: c.Rectangle) void {
    if (c.IsKeyPressed(c.KEY_SPACE)) {
        self.advance();
    }

    const explanation_width = 460;

    const diagram: c.Rectangle = .{
        .x = area.x,
        .y = area.y,
        .width = area.width - explanation_width - theme.gap,
        .height = area.height,
    };

    self.drawDiagram(canvas, diagram);
    self.drawExplanation(canvas, .{
        .x = diagram.x + diagram.width + theme.gap,
        .y = area.y,
        .width = explanation_width,
        .height = area.height,
    });
}

fn phase(self: *const Self) Phase {
    const layer_count = self.trainer.network.layers.len;

    if (self.step < layer_count) {
        return .{ .forward = self.step + 1 };
    }

    if (self.step == layer_count) {
        return .loss;
    }

    if (self.step <= 2 * layer_count) {
        return .{ .backward = 2 * layer_count + 1 - self.step };
    }

    return .update;
}

fn sample(self: *const Self) *const dataset.Sample {
    return &self.trainer.train[self.sample_index];
}

fn computeLoss(self: *const Self) f64 {
    return Metrics.categoricalCrossEntropy(self.trainer.network.forward(&self.sample().features), self.sample().diagnosis);
}

fn computePass(self: *Self) void {
    @memset(self.trainer.network.gradients, 0);
    self.loss = self.computeLoss();
    self.trainer.network.backward(&self.sample().features, self.sample().diagnosis);
}

fn inputsOf(self: *const Self, layer: usize) []const f64 {
    if (layer == 1) {
        return &self.sample().features;
    }

    return self.trainer.network.layers[layer - 2].outputs;
}

fn nodeCount(self: *const Self, layer: usize) usize {
    return @min(self.trainer.network.topology[layer], maximum_visible_neurons);
}

fn nodePosition(self: *const Self, area: c.Rectangle, layer: usize, neuron: usize) c.Vector2 {
    const last_layer: f32 = @floatFromInt(self.trainer.network.layers.len);
    const spacing = area.height / @as(f32, @floatFromInt(@max(self.nodeCount(layer), 8)));
    const middle = @as(f32, @floatFromInt(self.nodeCount(layer))) / 2 - 0.5;

    return .{
        .x = area.x + 24 + (area.width - 48) * @as(f32, @floatFromInt(layer)) / last_layer,
        .y = area.y + area.height / 2 + spacing * (@as(f32, @floatFromInt(neuron)) - middle),
    };
}

fn nodeValue(self: *const Self, layer: usize, neuron: usize) f64 {
    if (layer == input_layer) {
        return self.sample().features[neuron];
    }

    const current = self.trainer.network.layers[layer - 1];

    return switch (self.phase()) {
        .forward => |active| visibleValue(layer <= active, current.outputs[neuron]),
        .loss, .update => current.outputs[neuron],
        .backward => |active| visibleValue(layer >= active, current.deltas[neuron]),
    };
}

fn visibleValue(visible: bool, value: f64) f64 {
    if (visible) {
        return value;
    }

    return 0;
}

fn isActive(self: *const Self, layer: usize) bool {
    return switch (self.phase()) {
        .forward, .backward => |active| layer == active,
        .loss => false,
        .update => true,
    };
}

fn edgeValues(self: *const Self, layer: usize) []const f64 {
    const current = self.trainer.network.layers[layer - 1];

    return switch (self.phase()) {
        .forward, .loss, .update => current.weights,
        .backward => current.weight_gradients,
    };
}

fn drawDiagram(self: *Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "one sample through the network");

    const graph: c.Rectangle = .{
        .x = inner.x,
        .y = inner.y + 40,
        .width = inner.width,
        .height = inner.height - 80,
    };

    for (1..self.trainer.network.topology.len) |layer| {
        self.drawEdges(graph, layer);
    }

    for (self.trainer.network.topology, 0..) |width, layer| {
        self.drawNodes(graph, layer);

        const x = self.nodePosition(graph, layer, 0).x;

        canvas.write(x, inner.y, .center, theme.small, theme.primary, "{s}", .{self.layerName(layer)});

        if (width > maximum_visible_neurons) {
            canvas.write(x, inner.y + 18, .center, theme.small, theme.secondary, "{d} of {d}", .{ maximum_visible_neurons, width });
        } else {
            canvas.write(x, inner.y + 18, .center, theme.small, theme.secondary, "{d}", .{width});
        }
    }

    for (std.enums.values(dataset.Diagnosis), 0..) |diagnosis, neuron| {
        const output = self.nodePosition(graph, self.trainer.network.layers.len, neuron);

        canvas.write(output.x + 16, output.y + 16, .right, theme.small, theme.primary, "{t}", .{diagnosis});
    }

    const legend_y = inner.y + inner.height - 14;

    c.DrawCircleV(.{ .x = inner.x + 6, .y = legend_y + 7 }, 6, theme.positive);
    canvas.write(inner.x + 20, legend_y, .left, theme.small, theme.secondary, "positive", .{});
    c.DrawCircleV(.{ .x = inner.x + 116, .y = legend_y + 7 }, 6, theme.negative);
    canvas.write(inner.x + 130, legend_y, .left, theme.small, theme.secondary, "negative", .{});
    canvas.write(inner.x + inner.width, legend_y, .right, theme.small, theme.secondary, "hover a neuron   SPACE next step", .{});
}

fn drawEdges(self: *const Self, area: c.Rectangle, layer: usize) void {
    const values = self.edgeValues(layer);
    const input_count = self.trainer.network.topology[layer - 1];
    var strength: f32 = 0.12;
    var largest: f64 = 1e-12;

    if (self.isActive(layer)) {
        strength = 0.8;
    }

    for (values) |value| {
        largest = @max(largest, @abs(value));
    }

    for (0..self.nodeCount(layer)) |neuron| {
        for (0..self.nodeCount(layer - 1)) |input| {
            const value = values[neuron * input_count + input];
            const opacity: f32 = @floatCast(@abs(value) / largest);

            c.DrawLineEx(
                self.nodePosition(area, layer - 1, input),
                self.nodePosition(area, layer, neuron),
                1 + opacity,
                c.Fade(signColor(value), opacity * strength),
            );
        }
    }
}

fn drawNodes(self: *Self, area: c.Rectangle, layer: usize) void {
    var largest: f64 = 1e-12;

    for (0..self.nodeCount(layer)) |neuron| {
        largest = @max(largest, @abs(self.nodeValue(layer, neuron)));
    }

    for (0..self.nodeCount(layer)) |neuron| {
        const center = self.nodePosition(area, layer, neuron);
        const value = self.nodeValue(layer, neuron);
        const intensity: f32 = @floatCast(@abs(value) / largest);

        c.DrawCircleV(center, 9, theme.border);
        c.DrawCircleV(center, 8, theme.surface);
        c.DrawCircleV(center, 8, c.Fade(signColor(value), intensity));

        if (layer != input_layer and c.CheckCollisionPointCircle(c.GetMousePosition(), center, 10)) {
            self.focus = .{ .layer = layer, .neuron = neuron };
        }

        if (layer == self.focus.layer and neuron == self.focus.neuron) {
            c.DrawRing(center, 11, 13, 0, 360, 32, theme.primary);
        }
    }
}

fn drawExplanation(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "what happens");
    var y = inner.y;

    canvas.write(inner.x, y, .left, theme.body, theme.secondary, "patient {s}, actual diagnosis {t}", .{
        self.sample().identifier,
        self.sample().diagnosis,
    });
    y += 40;

    switch (self.phase()) {
        .forward => |layer| self.explainForward(canvas, inner.x, y, layer),
        .loss => self.explainLoss(canvas, inner.x, y),
        .backward => |layer| self.explainBackward(canvas, inner.x, y, layer),
        .update => self.explainUpdate(canvas, inner.x, y),
    }

    self.drawFocus(canvas, .{ .x = inner.x, .y = inner.y + inner.height - 260, .width = inner.width, .height = 260 });
}

fn explainForward(self: *const Self, canvas: Canvas, x: f32, y: f32, layer: usize) void {
    drawTitle(canvas, x, y, "1. feedforward");

    if (layer == self.trainer.network.layers.len) {
        drawParagraph(canvas, x, y + 40,
            \\The output layer computes one score per
            \\class. Softmax turns the scores into
            \\probabilities whose sum is 1.
        );
        drawFormula(canvas, x, y + 130,
            \\z = Σ w·x + b
            \\p = exp(z) / Σ exp(z)
        );
    } else {
        drawParagraph(canvas, x, y + 40,
            \\Every neuron multiplies its inputs by its
            \\weights, adds its bias, then applies the
            \\activation function. The outputs feed the
            \\next layer.
        );
        drawFormula(canvas, x, y + 130, switch (self.trainer.network.activation) {
            .sigmoid =>
            \\z = Σ w·x + b
            \\a = 1 / (1 + exp(-z))
            ,
            .tanh =>
            \\z = Σ w·x + b
            \\a = tanh(z)
            ,
            .relu =>
            \\z = Σ w·x + b
            \\a = max(0, z)
            ,
        });
    }
}

fn explainLoss(self: *const Self, canvas: Canvas, x: f32, y: f32) void {
    const probabilities = self.trainer.network.layers[self.trainer.network.layers.len - 1].outputs;

    drawTitle(canvas, x, y, "2. loss");
    drawParagraph(canvas, x, y + 40,
        \\Cross-entropy only looks at the probability
        \\given to the actual class. It is 0 when that
        \\probability is 1 and grows without limit
        \\when it goes to 0.
    );
    drawFormula(canvas, x, y + 130, "E = -log p(actual)");
    canvas.write(x, y + 200, .left, theme.body, theme.primary, "p(benign) = {d:.4}   p(malignant) = {d:.4}", .{ probabilities[0], probabilities[1] });
    canvas.write(x, y + 224, .left, theme.body, theme.primary, "E = {d:.4}", .{self.loss});
}

fn explainBackward(self: *const Self, canvas: Canvas, x: f32, y: f32, layer: usize) void {
    drawTitle(canvas, x, y, "3. backpropagation");

    if (layer == self.trainer.network.layers.len) {
        drawParagraph(canvas, x, y + 40,
            \\The error starts at the output. With softmax
            \\and cross-entropy it is the prediction minus
            \\the truth (1 for the actual class, else 0).
            \\Lines now show the gradient of each weight.
        );
        drawFormula(canvas, x, y + 130,
            \\δ = ∂E/∂z = p - y
            \\∂E/∂w = δ·x     ∂E/∂b = δ
        );
    } else {
        drawParagraph(canvas, x, y + 40,
            \\The chain rule sends the error back through
            \\the same weights. The derivative of the
            \\activation scales it.
        );
        drawFormula(canvas, x, y + 130,
            \\δ = f'(z)·Σ w(next)·δ(next)
            \\∂E/∂w = δ·x     ∂E/∂b = δ
        );
    }
}

fn explainUpdate(self: *const Self, canvas: Canvas, x: f32, y: f32) void {
    drawTitle(canvas, x, y, "4. gradient descent");
    drawParagraph(canvas, x, y + 40,
        \\The gradient points where the loss grows, so
        \\the weights step against it. Momentum also
        \\keeps part of the earlier steps. Training
        \\averages the gradient over a batch first.
    );
    drawFormula(canvas, x, y + 130, switch (self.trainer.optimizer.kind) {
        .sgd => "w ← w - lr·∂E/∂w",
        .nesterov =>
        \\v ← 0.9·v - lr·∂E/∂w
        \\w ← w + 0.9·v - lr·∂E/∂w
        ,
        .rmsprop =>
        \\s ← 0.9·s + 0.1·(∂E/∂w)²
        \\w ← w - lr·∂E/∂w / √s
        ,
        .adam =>
        \\m, s ← running means of ∂E/∂w, (∂E/∂w)²
        \\w ← w - lr·m / √s   (bias corrected)
        ,
    });
    canvas.write(x, y + 200, .left, theme.body, theme.primary, "{t}, lr = {d}", .{ self.trainer.optimizer.kind, self.trainer.optimizer.learning_rate });
    canvas.write(x, y + 224, .left, theme.body, theme.primary, "loss on this patient: {d:.4} → {d:.4}", .{ self.loss, self.updated_loss });
}

fn drawFocus(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const layer = self.trainer.network.layers[self.focus.layer - 1];
    const inputs = self.inputsOf(self.focus.layer);
    const weights = layer.weightsOf(self.focus.neuron);
    const bias = layer.biases[self.focus.neuron];
    var weighted_sum = bias;

    for (inputs, weights) |input, weight| {
        weighted_sum += input * weight;
    }

    c.DrawLineEx(.{ .x = area.x, .y = area.y }, .{ .x = area.x + area.width, .y = area.y }, 1, theme.border);
    canvas.write(area.x, area.y + 16, .left, theme.body, theme.primary, "{s}, neuron {d}", .{
        self.layerName(self.focus.layer),
        self.focus.neuron,
    });

    for (inputs[0..@min(3, inputs.len)], weights[0..@min(3, inputs.len)], 0..) |input, weight, index| {
        canvas.write(area.x, area.y + 48 + 20 * @as(f32, @floatFromInt(index)), .left, theme.small, theme.secondary, "x{d}·w{d} = {d:.3} × {d:.3} = {d:.3}", .{
            index,
            index,
            input,
            weight,
            input * weight,
        });
    }

    const rows = [_]struct { []const u8, f64 }{
        .{ "bias b", bias },
        .{ "weighted sum z", weighted_sum },
        .{ "output a", layer.outputs[self.focus.neuron] },
        .{ "error δ = ∂E/∂z", layer.deltas[self.focus.neuron] },
    };

    canvas.write(area.x, area.y + 108, .left, theme.small, theme.secondary, "… {d} inputs", .{inputs.len});

    for (rows[0..self.visibleRowCount(rows.len)], 0..) |row, index| {
        const label, const value = row;
        const y = area.y + 140 + 24 * @as(f32, @floatFromInt(index));

        canvas.write(area.x, y, .left, theme.body, theme.secondary, "{s}", .{label});
        canvas.write(area.x + area.width, y, .right, theme.body, theme.primary, "{d:.6}", .{value});
    }
}

fn visibleRowCount(self: *const Self, row_count: usize) usize {
    return switch (self.phase()) {
        .forward, .loss, .update => row_count - 1,
        .backward => row_count,
    };
}

fn drawTitle(canvas: Canvas, x: f32, y: f32, title: []const u8) void {
    canvas.write(x, y, .left, theme.large, theme.primary, "{s}", .{title});
}

fn drawParagraph(canvas: Canvas, x: f32, y: f32, text: []const u8) void {
    canvas.write(x, y, .left, theme.body, theme.secondary, "{s}", .{text});
}

fn drawFormula(canvas: Canvas, x: f32, y: f32, text: []const u8) void {
    canvas.write(x, y, .left, theme.body, theme.primary, "{s}", .{text});
}

fn layerName(self: *const Self, layer: usize) []const u8 {
    if (layer == input_layer) {
        return "input";
    }

    if (layer == self.trainer.network.layers.len) {
        return "output";
    }

    return "hidden";
}

fn signColor(value: f64) c.Color {
    if (value < 0) {
        return theme.negative;
    }

    return theme.positive;
}
