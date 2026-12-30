const std = @import("std");

const c = @import("raylib");

const report = @import("../report.zig");
const theme = @import("theme.zig");

const Self = @This();

font: c.Font,

const Alignment = enum { left, center, right };

const font_file = @embedFile("font/JetBrainsMono-Regular.ttf");
const font_size = 48;
const glyphs = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~" ++ "Σδ∂·→←×√²…";

pub fn open(title: [:0]const u8) !Self {
    c.SetTraceLogLevel(c.LOG_WARNING);
    c.SetConfigFlags(c.FLAG_WINDOW_HIGHDPI | c.FLAG_MSAA_4X_HINT | c.FLAG_WINDOW_RESIZABLE | c.FLAG_VSYNC_HINT);
    c.InitWindow(1440, 900, title);

    if (!c.IsWindowReady()) {
        return report.fail("cannot open a window, is a display available?", .{});
    }

    c.SetWindowMinSize(1280, 800);
    c.SetTargetFPS(60);

    var codepoint_count: c_int = undefined;
    const codepoints = c.LoadCodepoints(glyphs, &codepoint_count);
    defer c.UnloadCodepoints(codepoints);

    var font = c.LoadFontFromMemory(".ttf", font_file, font_file.len, font_size, codepoints, codepoint_count);
    c.GenTextureMipmaps(&font.texture);
    c.SetTextureFilter(font.texture, c.TEXTURE_FILTER_TRILINEAR);

    return .{ .font = font };
}

pub fn close(self: Self) void {
    c.UnloadFont(self.font);
    c.CloseWindow();
}

pub fn bounds() c.Rectangle {
    return inset(.{
        .x = 0,
        .y = 0,
        .width = @floatFromInt(c.GetScreenWidth()),
        .height = @floatFromInt(c.GetScreenHeight()),
    }, theme.gap);
}

fn inset(area: c.Rectangle, margin: f32) c.Rectangle {
    return .{
        .x = area.x + margin,
        .y = area.y + margin,
        .width = area.width - 2 * margin,
        .height = area.height - 2 * margin,
    };
}

pub fn column(area: c.Rectangle, index: usize, count: usize) c.Rectangle {
    const width = (area.width + theme.gap) / @as(f32, @floatFromInt(count));

    return .{
        .x = area.x + width * @as(f32, @floatFromInt(index)),
        .y = area.y,
        .width = width - theme.gap,
        .height = area.height,
    };
}

pub fn row(area: c.Rectangle, index: usize, count: usize) c.Rectangle {
    const height = (area.height + theme.gap) / @as(f32, @floatFromInt(count));

    return .{
        .x = area.x,
        .y = area.y + height * @as(f32, @floatFromInt(index)),
        .width = area.width,
        .height = height - theme.gap,
    };
}

pub fn write(
    self: Self,
    x: f32,
    y: f32,
    alignment: Alignment,
    size: f32,
    color: c.Color,
    comptime format: []const u8,
    values: anytype,
) void {
    var buffer: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(buffer[0 .. buffer.len - 1]);

    writer.print(format, values) catch {};
    buffer[writer.end] = 0;

    const width = c.MeasureTextEx(self.font, &buffer, size, 0).x;

    const left = switch (alignment) {
        .left => x,
        .center => x - width / 2,
        .right => x - width,
    };

    c.DrawTextEx(self.font, &buffer, .{ .x = @round(left), .y = @round(y) }, size, 0, color);
}

pub fn panel(self: Self, area: c.Rectangle, title: []const u8) c.Rectangle {
    c.DrawRectangleRec(area, theme.surface);
    c.DrawRectangleLinesEx(area, 1, theme.border);

    var inner = inset(area, theme.gap);
    self.write(inner.x, inner.y, .left, theme.body, theme.primary, "{s}", .{title});
    inner.y += 32;
    inner.height -= 32;

    return inner;
}

pub fn button(self: Self, area: c.Rectangle, label: []const u8, active: bool) bool {
    const hovered = c.CheckCollisionPointRec(c.GetMousePosition(), area);

    if (active or hovered) {
        c.DrawRectangleRec(area, theme.raised);
    }

    if (active) {
        c.DrawRectangleRec(.{ .x = area.x, .y = area.y + area.height - 2, .width = area.width, .height = 2 }, theme.primary);
    }

    self.write(
        area.x + area.width / 2,
        area.y + (area.height - theme.body) / 2,
        .center,
        theme.body,
        theme.primary,
        "{s}",
        .{label},
    );

    return hovered and c.IsMouseButtonPressed(c.MOUSE_BUTTON_LEFT);
}
