const std = @import("std");

const c = @import("raylib");

const dataset = @import("../mlp/dataset.zig");
const Scaler = @import("../mlp/Scaler.zig");
const Canvas = @import("Canvas.zig");
const theme = @import("theme.zig");

const Self = @This();

samples: []const dataset.Sample,
scaler: Scaler,
separations: [dataset.feature_count]f32,
horizontal: usize,
vertical: usize,

const bin_count = 32;
const visible_deviations = 4;

const statistics = [_][]const u8{ "mean", "error", "worst" };

const measurements = [_][]const u8{
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave points",
    "symmetry",
    "fractal dimension",
};

comptime {
    std.debug.assert(statistics.len * measurements.len == dataset.feature_count);
}

pub fn init(scaled_samples: []const dataset.Sample, scaler: Scaler) Self {
    var separations: [dataset.feature_count]f32 = undefined;

    for (&separations, 0..) |*separation, feature| {
        separation.* = @floatCast(@abs(classMean(scaled_samples, .malignant, feature) - classMean(scaled_samples, .benign, feature)));
    }

    return .{
        .samples = scaled_samples,
        .scaler = scaler,
        .separations = separations,
        .horizontal = 27,
        .vertical = 21,
    };
}

pub fn drawFrame(self: *Self, canvas: Canvas, area: c.Rectangle) void {
    if (c.IsKeyPressed(c.KEY_DOWN)) {
        self.horizontal = (self.horizontal + 1) % dataset.feature_count;
    }

    if (c.IsKeyPressed(c.KEY_UP)) {
        self.horizontal = (self.horizontal + dataset.feature_count - 1) % dataset.feature_count;
    }

    const list_width = 420;

    const plots: c.Rectangle = .{
        .x = area.x + list_width + theme.gap,
        .y = area.y,
        .width = area.width - list_width - theme.gap,
        .height = area.height,
    };

    self.drawFeatures(canvas, .{ .x = area.x, .y = area.y, .width = list_width, .height = area.height });
    self.drawHistogram(canvas, Canvas.row(plots, 0, 2));
    self.drawScatter(canvas, Canvas.row(plots, 1, 2));
}

fn drawFeatures(self: *Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "30 features, bar = distance between classes");
    const line_height = (inner.height - 24) / dataset.feature_count;
    const mouse = c.GetMousePosition();

    for (self.separations, 0..) |separation, feature| {
        const line: c.Rectangle = .{
            .x = inner.x,
            .y = inner.y + line_height * @as(f32, @floatFromInt(feature)),
            .width = inner.width,
            .height = line_height,
        };

        if (c.CheckCollisionPointRec(mouse, line)) {
            c.DrawRectangleRec(line, theme.raised);

            if (c.IsMouseButtonPressed(c.MOUSE_BUTTON_LEFT)) {
                self.horizontal = feature;
            }

            if (c.IsMouseButtonPressed(c.MOUSE_BUTTON_RIGHT)) {
                self.vertical = feature;
            }
        }

        const text_y = line.y + (line.height - theme.small) / 2;

        c.DrawRectangleRec(.{ .x = line.x + 240, .y = line.y + 4, .width = @min(separation * 80, line.width - 240), .height = line.height - 8 }, theme.border);
        canvas.write(line.x + 28, text_y, .left, theme.small, self.featureColor(feature), "{s} {s}", .{ measurement(feature), statistic(feature) });

        if (feature == self.horizontal) {
            canvas.write(line.x + 4, text_y, .left, theme.small, theme.primary, "x", .{});
        }

        if (feature == self.vertical) {
            canvas.write(line.x + 14, text_y, .left, theme.small, theme.primary, "y", .{});
        }
    }

    canvas.write(inner.x, inner.y + inner.height - 14, .left, theme.small, theme.secondary, "left click: x   right click: y", .{});
}

fn drawHistogram(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "distribution by diagnosis");
    var counts: [dataset.class_count][bin_count]f32 = @splat(@splat(0));
    var highest: f32 = 1;

    for (self.samples) |sample| {
        const bin: usize = @trunc(@min(bin_count - 1, position(sample.features[self.horizontal]) * bin_count));
        const count = &counts[@backingInt(sample.diagnosis)][bin];

        count.* += 1;
        highest = @max(highest, count.*);
    }

    const baseline = inner.y + inner.height - 48;
    const bin_width = inner.width / bin_count;

    for (counts, std.enums.values(dataset.Diagnosis)) |bins, diagnosis| {
        for (bins, 0..) |count, index| {
            const height = count / highest * (baseline - inner.y - 24);

            c.DrawRectangleRec(.{
                .x = inner.x + bin_width * @as(f32, @floatFromInt(index)),
                .y = baseline - height,
                .width = bin_width - 2,
                .height = height,
            }, c.Fade(diagnosisColor(diagnosis), 0.65));
        }
    }

    drawClassLegend(canvas, inner.x + inner.width, area.y + theme.gap);
    canvas.write(inner.x, baseline + 8, .left, theme.small, theme.secondary, "-{d} deviations", .{visible_deviations});
    canvas.write(inner.x + inner.width / 2, baseline + 8, .center, theme.small, theme.secondary, "mean", .{});
    canvas.write(inner.x + inner.width, baseline + 8, .right, theme.small, theme.secondary, "+{d} deviations", .{visible_deviations});
    canvas.write(inner.x, baseline + 32, .left, theme.small, theme.primary, "{s} {s}: raw mean {d:.4}, raw deviation {d:.4}, scaled to mean 0, deviation 1", .{
        measurement(self.horizontal),
        statistic(self.horizontal),
        self.scaler.means[self.horizontal],
        self.scaler.deviations[self.horizontal],
    });
}

fn drawScatter(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "one point per patient, scaled features");

    const plot: c.Rectangle = .{
        .x = inner.x,
        .y = inner.y + 20,
        .width = inner.width,
        .height = inner.height - 44,
    };

    c.DrawRectangleLinesEx(plot, 1, theme.raised);

    for (self.samples) |sample| {
        c.DrawCircleV(.{
            .x = plot.x + plot.width * position(sample.features[self.horizontal]),
            .y = plot.y + plot.height * (1 - position(sample.features[self.vertical])),
        }, 4, c.Fade(diagnosisColor(sample.diagnosis), 0.75));
    }

    drawClassLegend(canvas, inner.x + inner.width, area.y + theme.gap);
    canvas.write(plot.x, inner.y, .left, theme.small, theme.secondary, "y: {s} {s}", .{ measurement(self.vertical), statistic(self.vertical) });
    canvas.write(plot.x + plot.width, plot.y + plot.height + 8, .right, theme.small, theme.secondary, "x: {s} {s}", .{
        measurement(self.horizontal),
        statistic(self.horizontal),
    });
}

fn featureColor(self: *const Self, feature: usize) c.Color {
    if (feature == self.horizontal or feature == self.vertical) {
        return theme.primary;
    }

    return theme.secondary;
}

pub fn drawClassLegend(canvas: Canvas, right: f32, y: f32) void {
    c.DrawRectangleRec(.{ .x = right - 200, .y = y + 2, .width = 10, .height = 10 }, theme.benign);
    canvas.write(right - 184, y, .left, theme.small, theme.secondary, "benign", .{});
    c.DrawRectangleRec(.{ .x = right - 100, .y = y + 2, .width = 10, .height = 10 }, theme.malignant);
    canvas.write(right - 84, y, .left, theme.small, theme.secondary, "malignant", .{});
}

pub fn diagnosisColor(diagnosis: dataset.Diagnosis) c.Color {
    return switch (diagnosis) {
        .benign => theme.benign,
        .malignant => theme.malignant,
    };
}

fn classMean(samples: []const dataset.Sample, diagnosis: dataset.Diagnosis, feature: usize) f64 {
    var sum: f64 = 0;
    var count: f64 = 0;

    for (samples) |sample| {
        if (sample.diagnosis == diagnosis) {
            sum += sample.features[feature];
            count += 1;
        }
    }

    return sum / @max(1, count);
}

fn position(scaled_value: f64) f32 {
    const fraction = (scaled_value + visible_deviations) / (2 * visible_deviations);

    return @floatCast(std.math.clamp(fraction, 0, 1));
}

fn measurement(feature: usize) []const u8 {
    return measurements[feature % measurements.len];
}

fn statistic(feature: usize) []const u8 {
    return statistics[feature / measurements.len];
}
