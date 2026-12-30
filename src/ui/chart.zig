const std = @import("std");

const c = @import("raylib");

const Metrics = @import("../mlp/Metrics.zig");
const Trainer = @import("../mlp/Trainer.zig");
const Canvas = @import("Canvas.zig");
const theme = @import("theme.zig");

pub const Metric = enum { loss, accuracy, precision, recall, f1_score };

const Part = enum { train, valid };

pub const Series = struct {
    label: []const u8,
    color: c.Color,
    part: Part,
    records: []const Trainer.Record,

    fn metrics(self: Series, index: usize) Metrics {
        return switch (self.part) {
            .train => self.records[index].train,
            .valid => self.records[index].valid,
        };
    }

    fn value(self: Series, metric: Metric, index: usize) f64 {
        return switch (metric) {
            inline else => |tag| @field(self.metrics(index), @tagName(tag)),
        };
    }
};

const Frame = struct {
    area: c.Rectangle,
    epoch_count: usize,
    minimum: f64,
    maximum: f64,

    fn init(area: c.Rectangle, metric: Metric, series: []const Series) Frame {
        var minimum: f64 = 1;
        var maximum: f64 = 0;
        var epoch_count: usize = 0;

        for (series) |line| {
            epoch_count = @max(epoch_count, line.records.len);

            for (0..line.records.len) |index| {
                minimum = @min(minimum, line.value(metric, index));
                maximum = @max(maximum, line.value(metric, index));
            }
        }

        if (metric == .loss) {
            minimum = 0;
        } else {
            maximum = 1;
        }

        return .{
            .area = area,
            .epoch_count = epoch_count,
            .minimum = minimum,
            .maximum = @max(maximum, minimum + 0.01),
        };
    }

    fn x(self: Frame, index: usize) f32 {
        const last: f32 = @floatFromInt(@max(self.epoch_count, 2) - 1);

        return self.area.x + self.area.width * @as(f32, @floatFromInt(index)) / last;
    }

    fn y(self: Frame, value: f64) f32 {
        const fraction = (value - self.minimum) / (self.maximum - self.minimum);

        return self.area.y + self.area.height * @as(f32, @floatCast(1 - std.math.clamp(fraction, 0, 1)));
    }

    fn point(self: Frame, line: Series, metric: Metric, index: usize) c.Vector2 {
        return .{ .x = self.x(index), .y = self.y(line.value(metric, index)) };
    }
};

const legend_height = 24;
const dash_length = 6;
const dash_period = 10;

pub fn draw(canvas: Canvas, area: c.Rectangle, metric: Metric, series: []const Series, maybe_marked_index: ?usize) void {
    const legend_bottom = drawLegend(canvas, area, series);

    const frame: Frame = .init(.{
        .x = area.x + 52,
        .y = legend_bottom + 8,
        .width = area.width - 68,
        .height = area.y + area.height - legend_bottom - 48,
    }, metric, series);

    if (frame.epoch_count == 0) {
        canvas.write(area.x + area.width / 2, area.y + area.height / 2, .center, theme.body, theme.secondary, "press SPACE to train", .{});
        return;
    }

    drawAxes(canvas, frame);

    for (series) |line| {
        drawSeries(frame, metric, line);
    }

    if (maybe_marked_index) |marked_index| {
        const x = frame.x(marked_index);

        c.DrawLineEx(.{ .x = x, .y = frame.area.y }, .{ .x = x, .y = frame.area.y + frame.area.height }, 1, theme.primary);
        canvas.write(x + 6, frame.area.y, .left, theme.small, theme.primary, "best epoch {d}", .{marked_index + 1});
    }

    drawTooltip(canvas, frame, metric, series);
}

fn drawLegend(canvas: Canvas, area: c.Rectangle, series: []const Series) f32 {
    var x = area.x;
    var y = area.y;

    for (series) |line| {
        const width: f32 = @floatFromInt(40 + 9 * (line.label.len + 1 + @tagName(line.part).len) + 16);

        if (x > area.x and x + width > area.x + area.width) {
            x = area.x;
            y += legend_height;
        }

        drawStroke(.{ .x = x, .y = y + 8 }, .{ .x = x + 28, .y = y + 8 }, line, 0);
        canvas.write(x + 36, y, .left, theme.small, theme.secondary, "{s} {t}", .{ line.label, line.part });
        x += width;
    }

    return y + legend_height;
}

fn drawAxes(canvas: Canvas, frame: Frame) void {
    const bottom = frame.area.y + frame.area.height;
    const right = frame.area.x + frame.area.width;
    const value_step = tickStep((frame.maximum - frame.minimum) / 5);
    var value = @ceil(frame.minimum / value_step) * value_step;

    while (value <= frame.maximum + value_step * 1e-6) : (value += value_step) {
        const y = frame.y(value);

        c.DrawLineEx(.{ .x = frame.area.x, .y = y }, .{ .x = right, .y = y }, 1, theme.raised);
        canvas.write(frame.area.x - 8, y - 7, .right, theme.small, theme.secondary, "{d:.3}", .{value});
    }

    const epoch_step: usize = @trunc(@max(1, tickStep(@as(f64, @floatFromInt(frame.epoch_count)) / 6)));
    var epoch = epoch_step;

    while (epoch <= frame.epoch_count) : (epoch += epoch_step) {
        canvas.write(frame.x(epoch - 1), bottom + 8, .center, theme.small, theme.secondary, "{d}", .{epoch});
    }

    c.DrawLineEx(.{ .x = frame.area.x, .y = bottom }, .{ .x = right, .y = bottom }, 1, theme.border);
    canvas.write(right, bottom + 24, .right, theme.small, theme.secondary, "epoch", .{});
}

fn drawSeries(frame: Frame, metric: Metric, line: Series) void {
    if (line.records.len == 0) {
        return;
    }

    var previous = frame.point(line, metric, 0);
    var travelled: f32 = 0;

    c.DrawCircleV(previous, 2, line.color);

    for (1..line.records.len) |index| {
        const current = frame.point(line, metric, index);

        drawStroke(previous, current, line, travelled);
        travelled += std.math.hypot(current.x - previous.x, current.y - previous.y);
        previous = current;
    }
}

fn drawStroke(start: c.Vector2, end: c.Vector2, line: Series, travelled: f32) void {
    if (line.part == .train) {
        return c.DrawLineEx(start, end, 2, line.color);
    }

    const length = std.math.hypot(end.x - start.x, end.y - start.y);
    var dash_start = -@mod(travelled, dash_period);

    while (dash_start < length) : (dash_start += dash_period) {
        const from = @max(dash_start, 0) / length;
        const to = @min(dash_start + dash_length, length) / length;

        if (from < to) {
            c.DrawLineEx(interpolate(start, end, from), interpolate(start, end, to), 2, line.color);
        }
    }
}

fn interpolate(start: c.Vector2, end: c.Vector2, fraction: f32) c.Vector2 {
    return .{
        .x = std.math.lerp(start.x, end.x, fraction),
        .y = std.math.lerp(start.y, end.y, fraction),
    };
}

fn drawTooltip(canvas: Canvas, frame: Frame, metric: Metric, series: []const Series) void {
    const mouse = c.GetMousePosition();

    if (!c.CheckCollisionPointRec(mouse, frame.area)) {
        return;
    }

    const last: f32 = @floatFromInt(frame.epoch_count - 1);
    const index: usize = @round(last * (mouse.x - frame.area.x) / frame.area.width);
    const x = frame.x(index);
    const width = 300;
    const height: f32 = @floatFromInt(32 + 20 * series.len);
    const left = std.math.clamp(x + 12, frame.area.x, @max(frame.area.x, frame.area.x + frame.area.width - width));
    var y = frame.area.y + 8;

    c.DrawLineEx(.{ .x = x, .y = frame.area.y }, .{ .x = x, .y = frame.area.y + frame.area.height }, 1, theme.secondary);
    c.DrawRectangleRec(.{ .x = left, .y = y, .width = width, .height = height }, theme.raised);
    canvas.write(left + 8, y + 6, .left, theme.small, theme.primary, "epoch {d}", .{index + 1});
    y += 26;

    for (series) |line| {
        if (index < line.records.len) {
            c.DrawRectangleRec(.{ .x = left + 8, .y = y + 4, .width = 8, .height = 8 }, line.color);
            canvas.write(left + 24, y, .left, theme.small, theme.secondary, "{s} {t}", .{ line.label, line.part });
            canvas.write(left + width - 8, y, .right, theme.small, theme.primary, "{d:.4}", .{line.value(metric, index)});
            y += 20;
        }
    }
}

fn tickStep(minimum: f64) f64 {
    const magnitude = std.math.pow(f64, 10, @floor(@log10(minimum)));

    for ([_]f64{ 1, 2, 5 }) |multiplier| {
        if (magnitude * multiplier >= minimum) {
            return magnitude * multiplier;
        }
    }

    return magnitude * 10;
}

test tickStep {
    try std.testing.expectApproxEqAbs(0.2, tickStep(0.14), 1e-12);
    try std.testing.expectApproxEqAbs(20, tickStep(14), 1e-12);
    try std.testing.expectApproxEqAbs(100, tickStep(60), 1e-12);
}
