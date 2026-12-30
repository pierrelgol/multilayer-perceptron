const std = @import("std");

const c = @import("raylib");

const dataset = @import("../mlp/dataset.zig");
const Metrics = @import("../mlp/Metrics.zig");
const Optimizer = @import("../mlp/Optimizer.zig");
const Canvas = @import("Canvas.zig");
const chart = @import("chart.zig");
const DataScene = @import("DataScene.zig");
const LiveRun = @import("LiveRun.zig");
const theme = @import("theme.zig");

const Self = @This();

run: LiveRun,
epochs: usize,
playing: bool,

const confusion_width = 280;

pub fn init(run: LiveRun, epochs: usize) Self {
    return .{ .run = run, .epochs = epochs, .playing = false };
}

pub fn drawFrame(self: *Self, canvas: Canvas, area: c.Rectangle) !void {
    if (c.IsKeyPressed(c.KEY_SPACE)) {
        self.playing = !self.playing;
    }

    if (c.IsKeyPressed(c.KEY_R)) {
        try self.run.restart();
    }

    if (self.playing and self.run.history.items.len < self.epochs) {
        try self.run.advance();
    }

    const top = Canvas.row(area, 0, 2);
    const bottom = Canvas.row(area, 1, 2);
    const records = self.run.history.items;

    const label = @tagName(self.run.options.optimizer);

    const series = [_]chart.Series{
        .{ .label = label, .color = theme.series[0], .part = .train, .records = records },
        .{ .label = label, .color = theme.series[1], .part = .valid, .records = records },
    };

    chart.draw(canvas, canvas.panel(Canvas.column(top, 0, 2), "loss"), .loss, &series, self.run.best_index);
    chart.draw(canvas, canvas.panel(Canvas.column(top, 1, 2), "accuracy"), .accuracy, &series, null);
    self.drawPredictions(canvas, Canvas.column(bottom, 0, 2));
    try self.drawSummary(canvas, Canvas.column(bottom, 1, 2));
}

fn drawPredictions(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "validation patients");
    const middle = inner.x + inner.width / 2;
    const valid = self.run.trainer.valid;

    for (valid, 0..) |sample, index| {
        const probability = self.run.trainer.network.forward(&sample.features)[@backingInt(dataset.Diagnosis.malignant)];
        const height = @as(f32, @floatFromInt(index)) / @as(f32, @floatFromInt(valid.len));

        c.DrawCircleV(.{
            .x = inner.x + 6 + (inner.width - 12) * @as(f32, @floatCast(probability)),
            .y = inner.y + 10 + (inner.height - 40) * height,
        }, 5, c.Fade(DataScene.diagnosisColor(sample.diagnosis), 0.8));
    }

    DataScene.drawClassLegend(canvas, inner.x + inner.width, area.y + theme.gap);
    c.DrawLineEx(.{ .x = middle, .y = inner.y }, .{ .x = middle, .y = inner.y + inner.height - 24 }, 1, theme.secondary);
    canvas.write(inner.x, inner.y + inner.height - 14, .left, theme.small, theme.secondary, "predicted benign", .{});
    canvas.write(middle, inner.y + inner.height - 14, .center, theme.small, theme.secondary, "p(malignant) = 0.5", .{});
    canvas.write(inner.x + inner.width, inner.y + inner.height - 14, .right, theme.small, theme.secondary, "predicted malignant", .{});
}

fn drawSummary(self: *Self, canvas: Canvas, area: c.Rectangle) !void {
    const inner = canvas.panel(area, "metrics");
    const kinds = comptime std.enums.values(Optimizer.Kind);

    for (kinds, 0..) |kind, index| {
        const button: c.Rectangle = .{
            .x = inner.x + inner.width - 110 * @as(f32, @floatFromInt(kinds.len - index)),
            .y = area.y + 8,
            .width = 102,
            .height = 30,
        };

        if (canvas.button(button, @tagName(kind), kind == self.run.options.optimizer)) {
            self.run.options.optimizer = kind;
            try self.run.restart();
        }
    }

    canvas.write(inner.x, inner.y + inner.height - 14, .left, theme.small, theme.secondary, "epoch {d}/{d}   SPACE train/pause   R restart", .{
        self.run.history.items.len,
        self.epochs,
    });

    const record = self.run.history.last() orelse return;
    const names = [_][]const u8{ "", "loss", "accuracy", "precision", "recall", "f1 score" };

    for (names, 0..) |name, index| {
        canvas.write(inner.x, inner.y + 8 + 26 * @as(f32, @floatFromInt(index)), .left, theme.body, theme.secondary, "{s}", .{name});
    }

    drawMetrics(canvas, inner.x + 220, inner.y + 8, "train", record.train);
    drawMetrics(canvas, inner.x + 330, inner.y + 8, "valid", record.valid);
    drawConfusion(canvas, inner.x, inner.y + 184, "train", record.train.confusion);
    drawConfusion(canvas, inner.x + inner.width - confusion_width, inner.y + 184, "valid", record.valid.confusion);
}

fn drawMetrics(canvas: Canvas, right: f32, y: f32, title: []const u8, metrics: Metrics) void {
    canvas.write(right, y, .right, theme.body, theme.secondary, "{s}", .{title});

    for ([_]f64{ metrics.loss, metrics.accuracy, metrics.precision, metrics.recall, metrics.f1_score }, 1..) |value, index| {
        canvas.write(right, y + 26 * @as(f32, @floatFromInt(index)), .right, theme.body, theme.primary, "{d:.4}", .{value});
    }
}

fn drawConfusion(canvas: Canvas, x: f32, y: f32, title: []const u8, confusion: Metrics.Confusion) void {
    canvas.write(x, y, .left, theme.small, theme.primary, "{s} confusion", .{title});
    canvas.write(x + 195, y, .right, theme.small, theme.secondary, "benign", .{});
    canvas.write(x + confusion_width, y, .right, theme.small, theme.secondary, "malignant", .{});
    canvas.write(x, y + 24, .left, theme.small, theme.secondary, "actual benign", .{});
    canvas.write(x + 195, y + 24, .right, theme.body, theme.primary, "{d}", .{confusion.true_negatives});
    canvas.write(x + confusion_width, y + 24, .right, theme.body, theme.negative, "{d}", .{confusion.false_positives});
    canvas.write(x, y + 48, .left, theme.small, theme.secondary, "actual malignant", .{});
    canvas.write(x + 195, y + 48, .right, theme.body, theme.negative, "{d}", .{confusion.false_negatives});
    canvas.write(x + confusion_width, y + 48, .right, theme.body, theme.primary, "{d}", .{confusion.true_positives});
}
