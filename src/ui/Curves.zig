const std = @import("std");

const c = @import("raylib");

const Trainer = @import("../mlp/Trainer.zig");
const report = @import("../report.zig");
const Canvas = @import("Canvas.zig");
const chart = @import("chart.zig");
const theme = @import("theme.zig");

const Self = @This();

canvas: Canvas,
series: []const chart.Series,
metric: chart.Metric,

pub const Curve = struct {
    label: []const u8,
    records: []const Trainer.Record,
};

pub fn show(allocator: std.mem.Allocator, curves: []const Curve) !void {
    const series = try createSeries(allocator, curves);
    const canvas: Canvas = try .open("mlp - learning curves");
    defer canvas.close();

    var self: Self = .{ .canvas = canvas, .series = series, .metric = .accuracy };

    while (!c.WindowShouldClose()) {
        c.BeginDrawing();
        defer c.EndDrawing();

        self.drawFrame();
    }
}

pub fn createSeries(allocator: std.mem.Allocator, curves: []const Curve) ![]const chart.Series {
    if (curves.len > theme.series.len) {
        return report.fail("at most {d} curves fit on one graph", .{theme.series.len});
    }

    const series = try allocator.alloc(chart.Series, curves.len * 2);

    for (curves, 0..) |curve, index| {
        const color = theme.series[index];

        series[index * 2] = .{ .label = curve.label, .color = color, .part = .train, .records = curve.records };
        series[index * 2 + 1] = .{ .label = curve.label, .color = color, .part = .valid, .records = curve.records };
    }

    if (curves.len == 1) {
        series[1].color = theme.series[1];
    }

    return series;
}

pub fn drawFrame(self: *Self) void {
    const area = Canvas.bounds();
    const metric_panel = Canvas.column(area, 1, 2);

    c.ClearBackground(theme.background);
    chart.draw(self.canvas, self.canvas.panel(Canvas.column(area, 0, 2), "loss"), .loss, self.series, null);

    if (c.IsKeyPressed(c.KEY_M)) {
        self.metric = nextMetric(self.metric);
    }

    chart.draw(self.canvas, self.canvas.panel(metric_panel, @tagName(self.metric)), self.metric, self.series, null);
    self.canvas.write(
        metric_panel.x + metric_panel.width - theme.gap,
        metric_panel.y + theme.gap,
        .right,
        theme.small,
        theme.secondary,
        "M next metric   ESC quit",
        .{},
    );
}

fn nextMetric(metric: chart.Metric) chart.Metric {
    return switch (metric) {
        .loss, .f1_score => .accuracy,
        .accuracy => .precision,
        .precision => .recall,
        .recall => .f1_score,
    };
}
