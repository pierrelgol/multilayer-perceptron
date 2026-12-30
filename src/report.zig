const std = @import("std");
const builtin = @import("builtin");

pub fn fail(comptime format: []const u8, values: anytype) error{InvalidInput} {
    if (!builtin.is_test) {
        std.debug.print("error: " ++ format ++ "\n", values);
    }

    return error.InvalidInput;
}
