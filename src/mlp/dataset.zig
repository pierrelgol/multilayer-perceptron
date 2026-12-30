const std = @import("std");

const report = @import("../report.zig");
const storage = @import("../storage.zig");

pub const feature_count = 30;
pub const class_count = std.enums.values(Diagnosis).len;

const maximum_magnitude = 1e9;

pub const Diagnosis = enum(u1) { benign, malignant };

pub const Sample = struct {
    line: []const u8,
    identifier: []const u8,
    diagnosis: Diagnosis,
    features: [feature_count]f64,

    pub fn parse(line: []const u8) !Sample {
        var columns = std.mem.splitScalar(u8, line, ',');

        var sample: Sample = .{
            .line = line,
            .identifier = columns.first(),
            .diagnosis = try parseDiagnosis(columns.next() orelse return error.MissingDiagnosis),
            .features = undefined,
        };

        for (&sample.features) |*feature| {
            const column = columns.next() orelse return error.MissingFeature;
            feature.* = std.fmt.parseFloat(f64, column) catch return error.InvalidFeature;

            if (!(@abs(feature.*) <= maximum_magnitude)) {
                return error.InvalidFeature;
            }
        }

        if (columns.next() != null) {
            return error.TooManyColumns;
        }

        return sample;
    }
};

pub fn load(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]Sample {
    const source = try storage.read(io, allocator, path);
    var samples: std.ArrayList(Sample) = .empty;
    var lines = std.mem.splitScalar(u8, source, '\n');
    var line_number: usize = 1;

    while (lines.next()) |raw_line| : (line_number += 1) {
        const line = std.mem.trim(u8, raw_line, " \t\r");

        if (line.len == 0) {
            continue;
        }

        const sample = Sample.parse(line) catch |err| {
            return report.fail("{s}:{d}: {t}", .{ path, line_number, err });
        };

        try samples.append(allocator, sample);
    }

    if (samples.items.len == 0) {
        return report.fail("'{s}' contains no sample", .{path});
    }

    return samples.items;
}

pub fn save(io: std.Io, allocator: std.mem.Allocator, path: []const u8, samples: []const Sample) !void {
    var bytes: std.Io.Writer.Allocating = .init(allocator);

    for (samples) |sample| {
        try bytes.writer.print("{s}\n", .{sample.line});
    }

    try storage.write(io, path, bytes.written());
}

fn parseDiagnosis(column: []const u8) !Diagnosis {
    if (std.mem.eql(u8, column, "M")) {
        return .malignant;
    }

    if (std.mem.eql(u8, column, "B")) {
        return .benign;
    }

    return error.InvalidDiagnosis;
}

test "sample parsing rejects malformed rows" {
    const features = ",17.99" ++ ",0.5,1e-3,0,4,5,6,7,8,9" ++ ",1,2,3,4,5,6,7,8,9,10" ++ ",1,2,3,4,5,6,7,8,9,10";
    const sample: Sample = try .parse("842302,M" ++ features);

    try std.testing.expectEqualStrings("842302", sample.identifier);
    try std.testing.expectEqual(.malignant, sample.diagnosis);
    try std.testing.expectEqual(17.99, sample.features[0]);
    try std.testing.expectEqual(10, sample.features[29]);

    try std.testing.expectError(error.MissingDiagnosis, Sample.parse("842302"));
    try std.testing.expectError(error.InvalidDiagnosis, Sample.parse("842302,X" ++ features));
    try std.testing.expectError(error.MissingFeature, Sample.parse("842302,B,1,2"));
    try std.testing.expectError(error.InvalidFeature, Sample.parse("842302,B,nan"));
    try std.testing.expectError(error.TooManyColumns, Sample.parse("842302,M" ++ features ++ ",1"));
}
