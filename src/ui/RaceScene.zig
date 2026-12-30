const std = @import("std");

const c = @import("raylib");

const Optimizer = @import("../mlp/Optimizer.zig");
const Canvas = @import("Canvas.zig");
const chart = @import("chart.zig");
const LiveRun = @import("LiveRun.zig");
const theme = @import("theme.zig");

const Self = @This();

runs: [optimizer_count]LiveRun,
epochs: usize,
playing: bool,

const optimizer_count = std.enums.values(Optimizer.Kind).len;

pub fn init(runs: [optimizer_count]LiveRun, epochs: usize) Self {
    return .{ .runs = runs, .epochs = epochs, .playing = false };
}

pub fn drawFrame(self: *Self, canvas: Canvas, area: c.Rectangle) !void {
    if (c.IsKeyPressed(c.KEY_SPACE)) {
        self.playing = !self.playing;
    }

    const restart = c.IsKeyPressed(c.KEY_R);
    var series: [optimizer_count]chart.Series = undefined;

    for (&self.runs, &series, theme.series[0..optimizer_count]) |*run, *line, color| {
        if (restart) {
            try run.restart();
        }

        if (self.playing and run.history.items.len < self.epochs) {
            try run.advance();
        }

        line.* = .{
            .label = @tagName(run.options.optimizer),
            .color = color,
            .part = .train,
            .records = run.history.items,
        };
    }

    const table_height = 210;

    const charts: c.Rectangle = .{
        .x = area.x,
        .y = area.y,
        .width = area.width,
        .height = area.height - table_height - theme.gap,
    };

    chart.draw(canvas, canvas.panel(Canvas.column(charts, 0, 2), "training loss, same weights and batches"), .loss, &series, null);

    for (&series) |*line| {
        line.part = .valid;
    }

    chart.draw(canvas, canvas.panel(Canvas.column(charts, 1, 2), "validation loss"), .loss, &series, null);
    self.drawTable(canvas, .{ .x = area.x, .y = area.y + area.height - table_height, .width = area.width, .height = table_height });
}

fn drawTable(self: *const Self, canvas: Canvas, area: c.Rectangle) void {
    const inner = canvas.panel(area, "results");
    const headers = [_][]const u8{ "optimizer", "epoch", "best epoch", "best val loss", "val loss", "train loss", "val accuracy", "val f1" };

    for (headers, 0..) |header, index| {
        canvas.write(Canvas.column(inner, index, headers.len).x, inner.y, .left, theme.small, theme.secondary, "{s}", .{header});
    }

    for (&self.runs, theme.series[0..optimizer_count], 1..) |*run, color, index| {
        const y = inner.y + 24 * @as(f32, @floatFromInt(index));

        c.DrawRectangleRec(.{ .x = inner.x, .y = y + 3, .width = 10, .height = 10 }, color);
        canvas.write(inner.x + 18, y, .left, theme.body, theme.primary, "{t}", .{run.options.optimizer});

        const last = run.history.last() orelse continue;

        for ([_]usize{ run.history.items.len, run.best_index + 1 }, 1..) |epoch, column| {
            canvas.write(Canvas.column(inner, column, headers.len).x, y, .left, theme.body, theme.primary, "{d}", .{epoch});
        }

        const values = [_]f64{
            run.history.items[run.best_index].valid.loss,
            last.valid.loss,
            last.train.loss,
            last.valid.accuracy,
            last.valid.f1_score,
        };

        for (values, 3..) |value, column| {
            canvas.write(Canvas.column(inner, column, headers.len).x, y, .left, theme.body, theme.primary, "{d:.4}", .{value});
        }
    }

    canvas.write(inner.x + inner.width, area.y + theme.gap, .right, theme.small, theme.secondary, "SPACE train/pause   R restart", .{});
}
