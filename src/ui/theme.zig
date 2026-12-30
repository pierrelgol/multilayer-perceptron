const c = @import("raylib");

pub const background = color(0x101010);
pub const surface = color(0x191919);
pub const raised = color(0x262626);
pub const border = color(0x383838);
pub const primary = color(0xefefef);
pub const secondary = color(0x9c9c9c);

pub const benign = series[0];
pub const malignant = series[1];
pub const positive = series[0];
pub const negative = series[7];

pub const series = [_]c.Color{
    color(0x338ced),
    color(0xe76624),
    color(0x00a888),
    color(0xd28e05),
    color(0xe24d8b),
    color(0x0aac23),
    color(0x9887ef),
    color(0xeb6263),
};

pub const small = 14;
pub const body = 16;
pub const large = 22;
pub const gap = 16;

fn color(hex: u24) c.Color {
    return .{
        .r = @truncate(hex >> 16),
        .g = @truncate(hex >> 8),
        .b = @truncate(hex),
        .a = 255,
    };
}
