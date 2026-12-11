//! The OpenAI-compatible surface: `POST /v1/chat/completions` (stream and non-stream), `GET /v1/models`,
//! `GET /health`. One generation runs at a time; other requests wait on the engine lock.
const std = @import("std");
const http = @import("http.zig");
const os = @import("os.zig");
const chat = @import("chat.zig");
const model = @import("model.zig");
const state = @import("state.zig");
const sample = @import("sample.zig");
const vision = if (@import("gpu.zig").is_cuda) @import("vision_none.zig") else @import("vision.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Value = std.json.Value;

/// `top_logprobs` at most (OpenAI's own limit).
const max_top_logprobs = 20;
/// Images whose rows stay at hand: one more drops the one unused longest.
const images_kept = 32;

pub const Server = struct {
    tok: *const Tokenizer,
    md: *model.Model,
    /// What makes an image the trunk's rows, where the server has the model's vision tower.
    tower: ?*vision.Tower = null,
    cache: state.Cache,
    model_name: []const u8,
    /// Sampling where a request does not say: the model's own (GGUF `general.sampling.*`).
    temperature: f32,
    top_k: usize,
    top_p: f32,
    /// The tokens that end a reply.
    eos: [2]u32,
    lock: os.Mutex = .{},
    requests: u64 = 0,

    pub fn handle(self: *Server, conn: *http.Conn) void {
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const req = conn.read(a) catch |e| return switch (e) {
            error.ConnectionClosed => {},
            error.LengthRequired => fail(conn, a, 411, null, "a Content-Length is required"),
            error.BodyTooLarge => fail(conn, a, 413, null, "request body too large"),
            else => fail(conn, a, 400, null, "malformed request"),
        };
        const get = std.mem.eql(u8, req.method, "GET");
        if (get and std.mem.eql(u8, req.path, "/health")) return conn.respond(200, "application/json", "{\"status\":\"ok\"}");
        if (get and std.mem.eql(u8, req.path, "/v1/models")) {
            var body: std.ArrayList(u8) = .empty;
            body.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":") catch return;
            http.jsonString(a, &body, self.model_name) catch return;
            body.appendSlice(a, ",\"object\":\"model\",\"owned_by\":\"mote\"}]}") catch return;
            return conn.respond(200, "application/json", body.items);
        }
        if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
            if (!std.mem.eql(u8, req.method, "POST")) return fail(conn, a, 405, null, "use POST");
            return self.chatCompletions(conn, a, req.body) catch |e| fail(conn, a, 500, null, @errorName(e));
        }
        fail(conn, a, 404, null, "no such endpoint");
    }

    fn chatCompletions(self: *Server, conn: *http.Conn, a: std.mem.Allocator, body: []const u8) !void {
        const root = std.json.parseFromSliceLeaky(Value, a, body, .{}) catch return fail(conn, a, 400, null, "request body is not valid JSON");
        if (root != .object) return fail(conn, a, 400, null, "request body must be a JSON object");
        const messages = field(root, "messages") orelse return fail(conn, a, 400, null, "`messages` is required");
        if (messages != .array) return fail(conn, a, 400, null, "`messages` must be an array");
        // What Mote does not do is refused, not ignored: several choices, and output constrained to JSON.
        if ((number(field(root, "n")) orelse 1) != 1) return fail(conn, a, 400, null, "`n` must be 1");
        if (string(field(field(root, "response_format") orelse .null, "type"))) |format| {
            if (!std.mem.eql(u8, format, "text")) return fail(conn, a, 400, null, "`response_format` is not supported");
        }
        const no_tools = std.mem.eql(u8, string(field(root, "tool_choice")) orelse "", "none");
        const one_call = !(boolean(field(root, "parallel_tool_calls")) orelse true);
        const tools: []const Value = if (field(root, "tools")) |t| (if (t == .array and !no_tools) t.array.items else &.{}) else &.{};
        const stream = boolean(field(root, "stream")) orelse false;
        const include_usage = boolean(field(field(root, "stream_options") orelse .null, "include_usage")) orelse false;
        const effort = effortOf(root);
        const limit: usize = if (number(field(root, "max_completion_tokens")) orelse number(field(root, "max_tokens"))) |n| count(n, std.math.maxInt(usize)) else std.math.maxInt(usize);
        const top_logprobs: ?usize = if (boolean(field(root, "logprobs")) orelse false)
            @intFromFloat(std.math.clamp(number(field(root, "top_logprobs")) orelse 0, 0, max_top_logprobs))
        else
            null;
        var stops: std.ArrayList([]const u8) = .empty;
        if (field(root, "stop")) |s| switch (s) {
            .string => |one| try stops.append(a, one),
            .array => |many| for (many.items) |one| try stops.append(a, string(one) orelse continue),
            else => {},
        };

        var ids: std.ArrayList(u32) = .empty;
        var images: std.ArrayList(Value) = .empty;
        const renderer = chat.Renderer{ .gpa = a, .tok = self.tok, .out = &ids, .images = &images };
        renderer.render(messages.array.items, tools, effort) catch |e| return switch (e) {
            error.OutOfMemory => e,
            else => fail(conn, a, 400, null, @errorName(e)),
        };

        self.lock.lock();
        defer self.lock.unlock();
        if (conn.gone()) return;
        self.requests += 1;
        if (images.items.len > 0) self.see(a, &ids, images.items) catch |e| return switch (e) {
            error.OutOfMemory, error.GpuCommandFailed => e,
            error.NoVisionTower => fail(conn, a, 400, null, "images need the model's vision tower: start mote with --mmproj"),
            else => fail(conn, a, 400, null, "an image must be a base64 `data:` URL of a picture ImageIO reads"),
        };
        if (ids.items.len >= self.md.ctx) {
            const text = try std.fmt.allocPrint(a, "the prompt is {d} tokens, the context {d} (--ctx)", .{ ids.items.len, self.md.ctx });
            return fail(conn, a, 400, "context_length_exceeded", text);
        }
        var head: std.ArrayList(u8) = .empty;
        try head.print(a, "\"id\":\"chatcmpl-{x:0>8}\",\"created\":{d},\"model\":", .{ self.requests, os.unixTime() });
        try http.jsonString(a, &head, self.model_name);
        var reply = Reply{ .a = a, .conn = if (stream) conn else null, .head = head.items, .call_id = self.requests };
        if (stream) {
            conn.sseStart();
            try reply.chunk("\"role\":\"assistant\",\"content\":\"\"", null);
        }

        var run = try self.start(ids.items, .{
            .temperature = @floatCast(number(field(root, "temperature")) orelse self.temperature),
            .top_k = if (number(field(root, "top_k"))) |k| count(k, std.math.maxInt(usize)) else self.top_k,
            .top_p = @floatCast(number(field(root, "top_p")) orelse self.top_p),
            .rng = .init(if (number(field(root, "seed"))) |seed| count(@abs(seed), std.math.maxInt(u64)) else os.nowNs() % (1 << 52)),
        }, conn) orelse return;
        var parser = try chat.Parser.init(a, self.tok, tools, stops.items, effort != .off);
        while (run.made < limit) {
            const token = try run.next() orelse break;
            try parser.feed(token);
            if (top_logprobs) |n| try self.logprob(a, &reply.logprobs, &run.cands, run.lse, run.pick, n);
            try reply.send(&parser);
            if (parser.stopped or (one_call and parser.calls.items.len > 0)) {
                run.ended = true;
                break;
            }
            if (conn.gone()) return;
        }
        try parser.finish();
        const finish = if (!run.ended) "length" else if (parser.calls.items.len > 0) "tool_calls" else "stop";
        std.debug.print("request {d}: ", .{self.requests});
        run.log();

        const usage = try std.fmt.allocPrint(a, "\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}", .{
            ids.items.len, run.made, ids.items.len + run.made, run.cached,
        });
        try reply.end(&parser, finish, usage, include_usage);
        if (!stream) conn.respond(200, "application/json", reply.buf.items);
    }

    /// Puts each image's tokens where `ids` has its `<|image_pad|>`: `images` are the prompt's, in order, as their
    /// message parts give them (a `data:` URL, or an object with one as `url`). An image's rows are the tower's
    /// work once, while the model keeps them.
    fn see(self: *Server, a: std.mem.Allocator, ids: *std.ArrayList(u32), images: []const Value) !void {
        const tower = self.tower orelse return error.NoVisionTower;
        const kept = &self.md.images;
        const prompt = try a.dupe(u32, ids.items);
        ids.clearRetainingCapacity();
        var next: usize = 0;
        for (prompt) |id| {
            if (id != self.md.image_pad) {
                try ids.append(a, id);
                continue;
            }
            if (next == images.len) return error.BadImage;
            const url = string(images[next]) orelse string(field(images[next], "url")) orelse return error.BadImage;
            next += 1;
            const marker = ";base64,";
            if (!std.mem.startsWith(u8, url, "data:")) return error.BadImage;
            const text = url[(std.mem.indexOf(u8, url, marker) orelse return error.BadImage) + marker.len ..];
            const bytes = try a.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(text));
            try std.base64.standard.Decoder.decode(bytes, text);
            const key = 1 << 31 | @as(u32, @truncate(std.hash.Wyhash.hash(0, bytes)));
            const image = for (kept.items) |*image| {
                if (image.id == key) break image;
            } else new: {
                const rows = try tower.embed(std.heap.c_allocator, bytes);
                // Room for it: the image unused longest goes, unless this prompt holds that one too.
                var oldest: usize = 0;
                for (kept.items, 0..) |image, i| if (image.used < kept.items[oldest].used) {
                    oldest = i;
                };
                if (kept.items.len >= images_kept and kept.items[oldest].used != self.requests) std.heap.c_allocator.free(kept.swapRemove(oldest).rows);
                try kept.append(self.md.gpa, .{ .id = key, .gh = rows.gh, .gw = rows.gw, .rows = rows.rows, .used = 0 });
                break :new &kept.items[kept.items.len - 1];
            };
            image.used = self.requests;
            try ids.appendNTimes(a, key, image.gh * image.gw);
        }
    }

    /// Runs the prompt `ids` in the slot that holds the most of it, for a reply `sampler` picks the tokens of.
    /// Null: `conn`'s client left meanwhile.
    pub fn start(self: *Server, ids: []const u32, sampler: sample.Sampler, conn: ?*http.Conn) !?Run {
        const clock = os.nowNs();
        const slot = try self.cache.acquire(ids);
        const cached = slot.st.ids.items.len;
        while (try slot.prefill(self.md, ids, self.cache.interval)) if (conn) |c| if (c.gone()) return null;
        return .{
            .server = self,
            .slot = slot,
            .sampler = sampler,
            .prompt = ids.len,
            .cached = cached,
            .prefill_rate = rate(ids.len - cached, clock),
            .clock = os.nowNs(),
            .drafts = .{ slot.came, slot.made },
        };
    }

    /// One token's entry of `logprobs.content`, comma-separated onto `out`: the pick, then the `n` likeliest.
    fn logprob(self: *Server, a: std.mem.Allocator, out: *std.ArrayList(u8), cands: []const model.Cand, lse: f32, pick: usize, n: usize) !void {
        if (out.items.len > 0) try out.append(a, ',');
        try out.append(a, '{');
        try self.tokenLogprob(a, out, cands[pick], lse);
        try out.appendSlice(a, ",\"top_logprobs\":[");
        for (cands[0..n], 0..) |c, i| {
            try out.appendSlice(a, if (i > 0) ",{" else "{");
            try self.tokenLogprob(a, out, c, lse);
            try out.append(a, '}');
        }
        try out.appendSlice(a, "]}");
    }

    fn tokenLogprob(self: *Server, a: std.mem.Allocator, out: *std.ArrayList(u8), c: model.Cand, lse: f32) !void {
        const text = self.tok.tokens[c.id];
        try out.appendSlice(a, "\"token\":");
        try http.jsonString(a, out, text);
        try out.print(a, ",\"logprob\":{d:.6},\"bytes\":[", .{c.logit - lse});
        for (text, 0..) |b, i| try out.print(a, "{s}{d}", .{ if (i > 0) "," else "", b });
        try out.append(a, ']');
    }
};

/// A reply in the making: its prompt has run, and `next` gives its tokens.
pub const Run = struct {
    server: *Server,
    slot: *state.Slot,
    sampler: sample.Sampler,
    /// The prompt's tokens, how many of them the slot already held, and the rate the others ran at.
    prompt: usize,
    cached: usize,
    prefill_rate: f64,
    /// When the prompt had run, and the slot's drafts (those that came, those made) by then.
    clock: u64,
    drafts: [2]usize,
    /// The reply's tokens so far; the last of them is run when the one after it is asked for.
    made: usize = 0,
    last: ?u32 = null,
    /// What the last token was picked from, which of them it is, and the log of the sum of every token's exponential.
    cands: [sample.max_cands]model.Cand = undefined,
    pick: usize = 0,
    lse: f32 = 0,
    /// The model ended the reply (or its caller did).
    ended: bool = false,

    /// The reply's next token: null once the model ends it (`ended`) or the context is full.
    pub fn next(r: *Run) !?u32 {
        const md = r.server.md;
        if (r.last) |token| try r.slot.next(md, token);
        r.last = null;
        if (r.slot.st.ids.items.len >= md.ctx) return null;
        r.lse = md.top(r.slot.row, &r.cands);
        r.pick = r.sampler.pick(&r.cands);
        const token = r.cands[r.pick].id;
        r.ended = token == r.server.eos[0] or token == r.server.eos[1];
        if (r.ended) return null;
        r.last = token;
        r.made += 1;
        return token;
    }

    /// A line to stderr: what ran, and how fast.
    /// Tokens a second the reply has come at.
    pub fn speed(r: *const Run) f64 {
        return rate(r.made, r.clock);
    }

    pub fn log(r: *const Run) void {
        std.debug.print("{d} prompt tokens ({d} cached) at {d:.0} tok/s, {d} generated at {d:.1} tok/s, {d} of {d} drafts came\n", .{
            r.prompt, r.cached, r.prefill_rate, r.made, r.speed(), r.slot.came - r.drafts[0], r.slot.made - r.drafts[1],
        });
        r.server.md.report();
    }
};

/// A reply on its way out: as chunks while it is generated (`conn` set), or as one body at the end.
const Reply = struct {
    a: std.mem.Allocator,
    conn: ?*http.Conn,
    /// `"id":..,"created":..,"model":..`: what every chunk and the body start with.
    head: []const u8,
    call_id: u64,
    /// `logprobs.content` entries not sent yet (all of them, without a stream).
    logprobs: std.ArrayList(u8) = .empty,
    /// How much of the parser's output is sent.
    reasoning: usize = 0,
    content: usize = 0,
    calls: usize = 0,
    buf: std.ArrayList(u8) = .empty,

    /// A chunk whose delta object holds `delta`, with the pending logprobs. `finish`: the choice's last.
    fn chunk(r: *Reply, delta: []const u8, finish: ?[]const u8) !void {
        r.buf.clearRetainingCapacity();
        try r.buf.print(r.a, "{{{s},\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{{s}}}", .{ r.head, delta });
        if (r.logprobs.items.len > 0) try r.buf.print(r.a, ",\"logprobs\":{{\"content\":[{s}]}}", .{r.logprobs.items});
        r.logprobs.clearRetainingCapacity();
        if (finish) |f| try r.buf.print(r.a, ",\"finish_reason\":\"{s}\"}}]}}", .{f}) else try r.buf.appendSlice(r.a, ",\"finish_reason\":null}]}");
        r.conn.?.event(r.buf.items);
    }

    /// Streams what the parser has that is new.
    fn send(r: *Reply, p: *const chat.Parser) !void {
        if (r.conn == null) return;
        var delta: std.ArrayList(u8) = .empty;
        if (p.reasoning.items.len > r.reasoning) {
            try delta.appendSlice(r.a, "\"reasoning_content\":");
            try http.jsonString(r.a, &delta, p.reasoning.items[r.reasoning..]);
            r.reasoning = p.reasoning.items.len;
            try r.chunk(delta.items, null);
        }
        if (p.content.items.len > r.content) {
            delta.clearRetainingCapacity();
            try delta.appendSlice(r.a, "\"content\":");
            try http.jsonString(r.a, &delta, p.content.items[r.content..]);
            r.content = p.content.items.len;
            try r.chunk(delta.items, null);
        }
        while (r.calls < p.calls.items.len) : (r.calls += 1) {
            delta.clearRetainingCapacity();
            try delta.appendSlice(r.a, "\"tool_calls\":[");
            try r.call(&delta, p.calls.items[r.calls], r.calls, true);
            try delta.append(r.a, ']');
            try r.chunk(delta.items, null);
        }
    }

    fn call(r: *Reply, out: *std.ArrayList(u8), c: chat.Call, index: usize, indexed: bool) !void {
        try out.append(r.a, '{');
        if (indexed) try out.print(r.a, "\"index\":{d},", .{index});
        try out.print(r.a, "\"id\":\"call_{x:0>8}{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ r.call_id, index });
        try http.jsonString(r.a, out, c.name);
        try out.appendSlice(r.a, ",\"arguments\":");
        try http.jsonString(r.a, out, c.arguments);
        try out.appendSlice(r.a, "}}");
    }

    /// The reply's end: the last chunks of a stream, or the whole body into `buf`.
    fn end(r: *Reply, p: *const chat.Parser, finish: []const u8, usage: []const u8, include_usage: bool) !void {
        if (r.conn) |conn| {
            try r.send(p);
            try r.chunk("", finish);
            if (include_usage) {
                r.buf.clearRetainingCapacity();
                try r.buf.print(r.a, "{{{s},\"object\":\"chat.completion.chunk\",\"choices\":[],{s}}}", .{ r.head, usage });
                conn.event(r.buf.items);
            }
            return conn.event("[DONE]");
        }
        const out = &r.buf;
        try out.print(r.a, "{{{s},\"object\":\"chat.completion\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":", .{r.head});
        // As OpenAI: no content beside tool calls is null.
        if (p.content.items.len == 0 and p.calls.items.len > 0) try out.appendSlice(r.a, "null") else try http.jsonString(r.a, out, p.content.items);
        if (p.reasoning.items.len > 0) {
            try out.appendSlice(r.a, ",\"reasoning_content\":");
            try http.jsonString(r.a, out, p.reasoning.items);
        }
        if (p.calls.items.len > 0) {
            try out.appendSlice(r.a, ",\"tool_calls\":[");
            for (p.calls.items, 0..) |c, i| {
                if (i > 0) try out.append(r.a, ',');
                try r.call(out, c, i, false);
            }
            try out.append(r.a, ']');
        }
        try out.append(r.a, '}');
        if (r.logprobs.items.len > 0) try out.print(r.a, ",\"logprobs\":{{\"content\":[{s}]}}", .{r.logprobs.items});
        try out.print(r.a, ",\"finish_reason\":\"{s}\"}}],{s}}}", .{ finish, usage });
    }
};

/// OpenAI's `reasoning_effort` words (and the `enable_thinking` switch Qwen clients send) as Qwen4's four levels.
fn effortOf(root: Value) chat.Effort {
    const kwargs = field(root, "chat_template_kwargs") orelse .null;
    if (!(boolean(field(root, "enable_thinking")) orelse boolean(field(kwargs, "enable_thinking")) orelse true)) return .off;
    const word = string(field(root, "reasoning_effort")) orelse return .high;
    const levels = [_]struct { []const u8, chat.Effort }{
        .{ "off", .off },   .{ "none", .off },   .{ "minimal", .low }, .{ "low", .low },
        .{ "xhigh", .xhigh }, .{ "max", .xhigh },
    };
    for (levels) |l| if (std.mem.eql(u8, word, l[0])) return l[1];
    return .high;
}

pub fn field(v: Value, key: []const u8) ?Value {
    const x = if (v == .object) v.object.get(key) orelse return null else return null;
    return if (x == .null) null else x;
}

pub fn string(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn boolean(v: ?Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

/// A request's count: what a client sends need not fit an integer. Negative and NaN are 0, the rest no more than `max`.
fn count(n: f64, max: u64) u64 {
    if (!(n > 0)) return 0;
    return if (n >= @as(f64, @floatFromInt(max))) max else @intFromFloat(n);
}

test count {
    try std.testing.expectEqual(@as(u64, 0), count(-3, 100));
    try std.testing.expectEqual(@as(u64, 0), count(std.math.nan(f64), 100));
    try std.testing.expectEqual(@as(u64, 7), count(7.9, 100));
    try std.testing.expectEqual(@as(u64, 100), count(1e300, 100));
    try std.testing.expectEqual(std.math.maxInt(u64), count(std.math.inf(f64), std.math.maxInt(u64)));
    try std.testing.expectEqual(std.math.maxInt(u64), count(1.8446744073709552e19, std.math.maxInt(u64)));
}

pub fn number(v: ?Value) ?f64 {
    return switch (v orelse return null) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// Tokens a second since `t0`.
fn rate(tokens: usize, t0: u64) f64 {
    return @as(f64, @floatFromInt(tokens)) * 1000 / @max(os.msSince(t0), 1e-3);
}

/// An OpenAI-shaped error: the response, or an event when the reply is already streaming.
fn fail(conn: *http.Conn, a: std.mem.Allocator, status: u16, code: ?[]const u8, message: []const u8) void {
    var body: std.ArrayList(u8) = .empty;
    body.appendSlice(a, "{\"error\":{\"message\":") catch return;
    http.jsonString(a, &body, message) catch return;
    body.print(a, ",\"type\":\"{s}\",\"code\":", .{if (status < 500) "invalid_request_error" else "server_error"}) catch return;
    if (code) |c| http.jsonString(a, &body, c) catch return else body.appendSlice(a, "null") catch return;
    body.appendSlice(a, "}}") catch return;
    if (conn.streaming) conn.event(body.items) else conn.respond(status, "application/json", body.items);
}
