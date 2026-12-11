//! Conversation slots and the prefix cache. A request runs in the slot that already holds the longest stretch of its
//! prompt. The per-token histories (attention keys and values, QSA keys) are append-only, so cutting them back is
//! free; the recurrent state (GatedDeltaNet, the n-gram conv's window) is not, so a slot keeps marks of it (copies
//! the GPU makes: tens of megabytes each): one
//! every `interval` tokens, and two near the end of its last prompt. One sits a token before the end, where the
//! next turn of the same conversation (or a retry) picks up: the rendered history of a turn never matches the
//! tokens it was generated as. The other sits `tail` tokens earlier, for the same context under another question.
//! A forward ends where a mark goes, but for one a chunk forward keeps a copy of as it passes: the tail's (up to a
//! block of tokens earlier, and not within its first block), or else the one a token before the end, the chunk
//! then taking the last token too.
const std = @import("std");
const model = @import("model.zig");

const gpa = std.heap.page_allocator;

/// How far before a prompt's end its second mark goes: room for a closing question.
const tail = 256;
/// What a draft costs, in forwards of one token: its pass of the MTP head and its row of the forward.
const draft_cost = 0.4;
/// What a draft copied from the text costs where there are matrix units: only its row of the forward. The other
/// machines keep the cost they were measured with for a draft.
const copy_cost = 0.3;
/// The shortest run of tokens that must repeat for the tokens after its earlier occurrence to be drafted, and how far
/// back the search looks.
const copy_match = 3;
const copy_window = 8192;
/// How far back a run is followed, and the lengths its chances are told apart by: of 3 or 4 tokens, 5 to 7, 8 to 15, more.
const copy_far = 32;
const copy_buckets = 4;
/// Tokens a reply runs within the lean drafts' rows of the output head (model.lean_vocab) before its drafts are lean
/// again: one past them is a reply in a script further on, which the lean drafts cannot guess.
const lean_quiet = 16;

const Mark = struct {
    /// Tokens the state had seen.
    pos: usize,
    periodic: bool,
    state: model.Recurrent,
};

pub const Slot = struct {
    st: model.State,
    /// By position, ascending.
    marks: std.ArrayList(Mark) = .empty,
    /// When a request last ran here.
    used: u64 = 0,
    /// Decoding: the tokens the MTP head drafted behind the last one taken, which the last forward ran too, and how
    /// many of them have come since. Row `row` of that forward holds the next token's logits.
    drafts: [model.slots - 1]u32 = undefined,
    drafted: usize = 0,
    row: usize = 0,
    /// How often a draft has come when those before it did, by its place in a run: a moving average, of the MTP
    /// head's drafts and of those copied from the text. `copying`: the drafts of the last forward were copied.
    comes: [model.slots - 1]f32 = @splat(0.8),
    copy_comes: [copy_buckets][model.slots - 1]f32 = .{ @splat(0.3), @splat(0.5), @splat(0.75), @splat(0.9) },
    copying: bool = false,
    bucket: usize = 0,
    /// Tokens taken since the last past the lean drafts' rows.
    inside: usize = lean_quiet,
    /// Runs of drafts, drafts made and drafts that came, over the slot's life.
    runs: usize = 0,
    made: usize = 0,
    came: usize = 0,

    /// Runs the next tokens of `prompt` the slot does not hold yet, one forward's worth: false once it holds them
    /// all, the last forward's logits (its last row's) the first new token's.
    pub fn prefill(self: *Slot, md: *model.Model, prompt: []const u32, interval: usize) !bool {
        const at = self.st.ids.items.len;
        if (at == prompt.len) return false;
        self.drafted = 0;
        self.row = 0;
        // A forward ends where a mark goes: the next multiple of `interval`, a token before the end, and `tail`
        // before that unless it is a chunk forward, which keeps the state at its last block boundary up to there
        // (none: no mark, the forward's start being that close). A chunk forward to the end with no tail's mark in
        // it keeps the state a token before the end, and takes the last token too.
        var end = @min(at + md.chunk_rows, (at / interval + 1) * interval, prompt.len);
        const last = prompt.len - 1;
        const stop = last -| tail;
        const fold = end == prompt.len and last - at > model.max_rows and stop <= at;
        if (at < last and !fold) end = @min(end, last);
        var keep: usize = if (fold) last - at else 0;
        if (at < stop and stop < end) {
            if (end - at > model.max_rows) keep = (stop - at) / model.gdn_block * model.gdn_block else end = stop;
        }
        try md.forward(&self.st, prompt[at..end], keep, end == prompt.len);
        if (keep != 0) try self.mark(md, false, at + keep, md.kept());
        if (end == last or end == stop or end % interval == 0) {
            try self.mark(md, end % interval == 0 and end != last and end != stop, end, self.st.recurrent(md, self.st.cur));
        }
        return true;
    }

    /// Takes `token`, the next of the reply: row `row` of the model's logits is then the token's after it. With an
    /// MTP head, the head drafts the tokens to follow and one forward runs the token and its drafts; a token that
    /// then comes as drafted has been run, the state after it in the slot after.
    pub fn next(self: *Slot, md: *model.Model, token: u32) !void {
        const st = &self.st;
        self.inside = if (token < md.lean) self.inside +| 1 else 0;
        if (self.row < self.drafted) {
            const came = self.drafts[self.row] == token;
            const rate = if (self.copying) &self.copy_comes[self.bucket][self.row] else &self.comes[self.row];
            rate.* += (@as(f32, @floatFromInt(@intFromBool(came))) - rate.*) / 16;
            if (came) {
                self.row += 1;
                self.came += 1;
                st.cur += 1;
                return st.ids.append(md.gpa, token);
            }
        }
        var ids: [model.slots]u32 = undefined;
        ids[0] = token;
        // The drafts come from the MTP head, or from the text where it repeats (an edit, a quote, a list): from
        // whichever makes more tokens a forward's time, the copy having no pass of the head to pay for.
        var copy: [model.slots - 1]u32 = undefined;
        const match = copied(st.ids.items, token, &copy);
        const found = match.n;
        self.bucket = match.bucket;
        const room = @min(md.slots, md.ctx - st.ids.items.len);
        const dyn = md.dev.dynamicCaching();
        const by_head = if (md.hp.mtp) plan(&self.comes, if (dyn) draft_cost else 0.52, room) else Plan{ .n = 1, .rate = 1 };
        const by_copy = plan(&self.copy_comes[self.bucket], if (dyn) copy_cost else 0.52, @min(room, 1 + found));
        self.copying = by_copy.rate > by_head.rate;
        var n = if (self.copying) by_copy.n else by_head.n;
        // Every so often one more is made all the same: its chance is only known from trying.
        self.runs += 1;
        if (self.runs % 16 == 0 and n < (if (self.copying) @min(room, 1 + found) else if (md.hp.mtp) room else 1)) n += 1;
        if (self.copying) {
            @memcpy(ids[1..n], copy[0 .. n - 1]);
        } else for (1..n) |i| ids[i] = try md.draft(st, ids[i - 1], i - 1, self.inside >= lean_quiet);
        try md.forward(st, ids[0..n], 0, true);
        // The drafts stand once they come.
        st.ids.shrinkRetainingCapacity(st.ids.items.len - (n - 1));
        st.cur = 0;
        @memcpy(self.drafts[0 .. n - 1], ids[1..n]);
        self.drafted = n - 1;
        self.made += n - 1;
        self.row = 0;
    }

    const Plan = struct { n: usize, rate: f32 };

    /// How many tokens a run has with a source of drafts that come as often as `comes` says (those before one too),
    /// each costing `cost` forwards of one token, at most `limit` tokens: one more draft is worth its cost while the
    /// chance that it comes beats the tokens a forward's time the run makes without it. And the tokens a forward's time
    /// that makes.
    fn plan(comes: []const f32, cost: f32, limit: usize) Plan {
        var chance: f32 = 1;
        var tokens: f32 = 1;
        var time: f32 = 1;
        var n: usize = 1;
        while (n < limit) : (n += 1) {
            chance *= comes[n - 1];
            if (chance * time < cost * tokens) break;
            tokens += chance;
            time += cost;
        }
        return .{ .n = n, .rate = tokens / time };
    }

    /// The tokens that followed the longest earlier run of the text's last tokens (those of `ids` and `token`), the
    /// latest of the longest, up to `out.len` of them, into `out`: how many, and how long the run is, as the bucket
    /// its chance of coming is kept in: a repeat of a few tokens is a phrase that happens, one of many is a quote.
    fn copied(ids: []const u32, token: u32, out: []u32) struct { n: usize, bucket: usize } {
        var best: usize = 0;
        var from: usize = 0;
        // The latest token has nothing after it yet: the earlier runs end before it.
        var at = ids.len -| 2;
        const stop = ids.len -| copy_window;
        // `ids[at]` would be the run's last token; the run goes back from it as far as the text before does.
        while (at > stop and best < copy_far) : (at -= 1) {
            if (ids[at - 1] != ids[ids.len - 1] or ids[at] != token) continue;
            var len: usize = 2;
            while (len < copy_far and at >= len and ids[at - len] == ids[ids.len - len]) len += 1;
            if (len > best) {
                best = len;
                from = at + 1;
            }
        }
        if (best < copy_match) return .{ .n = 0, .bucket = 0 };
        const n = @min(ids.len - from, out.len);
        @memcpy(out[0..n], ids[from..][0..n]);
        return .{ .n = n, .bucket = if (best < 5) 0 else if (best < 8) 1 else if (best < 16) 2 else 3 };
    }

    /// Keeps `state`, the recurrent state after `pos` tokens.
    fn mark(self: *Slot, md: *model.Model, periodic: bool, pos: usize, state: model.Recurrent) !void {
        if (self.marks.items.len > 0 and self.marks.getLast().pos == pos) return;
        // The marks near the end of the prompt before have served: the older one's memory goes to this one.
        var near: usize = 0;
        for (self.marks.items) |old| near += @intFromBool(!old.periodic);
        const reused = if (!periodic and near >= 2) for (self.marks.items, 0..) |old, i| {
            if (!old.periodic) break self.marks.orderedRemove(i).state;
        } else null else null;
        const m = Mark{ .pos = pos, .periodic = periodic, .state = reused orelse .{
            .gdn = try md.dev.buffer(md.hp.gdnState()),
            .hist = try md.dev.buffer(md.hp.histBytes()),
        } };
        md.copyRecurrent(m.state, state);
        try self.marks.append(gpa, m);
    }

    /// Cuts the slot back to its last state at or before `keep` tokens, unless it holds no more than that.
    fn rewind(self: *Slot, md: *model.Model, keep: usize) void {
        while (self.marks.items.len > 0 and self.marks.getLast().pos > keep) {
            const m = self.marks.pop().?;
            m.state.gdn.deinit();
            m.state.hist.deinit();
        }
        if (self.st.ids.items.len <= keep) return;
        const m = self.marks.getLastOrNull();
        self.st.restore(md, if (m) |x| x.state else null, if (m) |x| x.pos else 0);
    }
};

pub const Cache = struct {
    md: *model.Model,
    slots: [4]?Slot = @splat(null),
    clock: u64 = 0,
    /// Tokens between periodic marks: 8,192, more where the context would take over 16 of them.
    interval: usize,

    pub fn init(md: *model.Model) Cache {
        return .{ .md = md, .interval = @max(8192, md.ctx / 16) };
    }

    /// Runs the first `count` slots once, the first over a full forward: a slot's buffers, its marks' and the
    /// weights are slow the first time the GPU takes them, which is now rather than in a request. A slot left out
    /// takes its memory when a conversation first needs it.
    pub fn warm(self: *Cache, count: usize) !void {
        const ids = try gpa.alloc(u32, @min(self.md.chunk_rows + 1, self.md.ctx));
        defer gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(1000 + 7 * i);
        for (self.slots[0..count], 0..) |*s, i| {
            s.* = .{ .st = try model.State.init(self.md) };
            while (try s.*.?.prefill(self.md, if (i == 0) ids else ids[0..2], self.interval)) {}
            s.*.?.rewind(self.md, 0);
        }
    }

    /// The slot to run `prompt` in, cut back to the longest stretch of the prompt it can resume from: the one
    /// sharing the longest prefix when that is over half the prompt, else the one unused longest (a side request
    /// does not evict the conversation it interrupts).
    pub fn acquire(self: *Cache, prompt: []const u32) !*Slot {
        var shared: [4]usize = undefined;
        var best: usize = 0;
        var oldest: usize = 0;
        for (&self.slots, 0..) |*s, i| {
            shared[i] = if (s.*) |x| std.mem.indexOfDiff(u32, x.st.ids.items, prompt) orelse prompt.len else 0;
            if (shared[i] > shared[best]) best = i;
            if ((if (s.*) |x| x.used else 0) < (if (self.slots[oldest]) |x| x.used else 0)) oldest = i;
        }
        const at = if (2 * shared[best] > prompt.len) best else oldest;
        if (self.slots[at] == null) self.slots[at] = .{ .st = try model.State.init(self.md) };
        const slot = &self.slots[at].?;
        self.clock += 1;
        slot.used = self.clock;
        // A token is always left to run: its logits are the reply's first.
        slot.rewind(self.md, @min(shared[at], prompt.len - 1));
        return slot;
    }
};
