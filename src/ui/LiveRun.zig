const std = @import("std");

const dataset = @import("../mlp/dataset.zig");
const Trainer = @import("../mlp/Trainer.zig");

const Self = @This();

arena: std.heap.ArenaAllocator,
options: Trainer.Options,
trainer: Trainer,
history: std.ArrayList(Trainer.Record),
best_index: usize,
diverged: bool,

pub fn init(
    allocator: std.mem.Allocator,
    options: Trainer.Options,
    train: []const dataset.Sample,
    valid: []const dataset.Sample,
) !Self {
    var arena: std.heap.ArenaAllocator = .init(allocator);

    return .{
        .options = options,
        .trainer = try .init(arena.allocator(), options, train, valid),
        .history = .empty,
        .best_index = 0,
        .diverged = false,
        .arena = arena,
    };
}

pub fn restart(self: *Self) !void {
    const train = self.trainer.train;
    const valid = self.trainer.valid;

    _ = self.arena.reset(.retain_capacity);
    self.trainer = try .init(self.arena.allocator(), self.options, train, valid);
    self.history = .empty;
    self.best_index = 0;
    self.diverged = false;
}

pub fn advance(self: *Self) !void {
    if (self.diverged) {
        return;
    }

    const record = self.trainer.runEpoch() catch {
        self.diverged = true;
        return;
    };

    try self.history.append(self.arena.allocator(), record);

    if (record.valid.loss < self.history.items[self.best_index].valid.loss) {
        self.best_index = self.history.items.len - 1;
    }
}
