//! Mote: Qwen4-35B-A3B (GGUF arch `qwen4exp`) as a coding agent in the terminal, or behind an OpenAI
//! chat-completions endpoint.
const std = @import("std");
pub const gguf = @import("gguf.zig");
pub const quants = @import("quants.zig");
pub const metal = @import("gpu.zig");
pub const kernels = @import("kernels.zig");
pub const os = @import("os.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const chat = @import("chat.zig");
pub const http = @import("http.zig");
pub const api = @import("api.zig");
pub const model = @import("model.zig");
pub const state = @import("state.zig");
pub const sample = @import("sample.zig");
pub const vision = if (metal.is_cuda) @import("vision_none.zig") else @import("vision.zig");
const agent = @import("agent.zig");
const models = @import("models.zig");
const tui = @import("tui.zig");
const out = os.out;

const usage =
    \\usage: mote [model.gguf | pack] [--ctx N] [--no-mtp] [--no-vision] [--mmproj <mmproj.gguf>] [--ple <ngram.gguf>] [--no-agent [--port N]]
    \\         a coding agent in this terminal, on Qwen4-35B-A3B: it reads, writes and edits files and runs commands
    \\         --no-agent: the OpenAI chat completions API instead, on port 8080 unless --port says otherwise
    \\         without a model: the best pack found on this Mac, or one of unsloth's or ISTA-DASLab's GSQ-RCO, downloaded
    \\         a pack by name (UD-IQ2_XXS, GSQ-RCO-IQ3_S, ...): the one on this Mac, or downloaded
    \\         --ctx: as many tokens as the memory holds unless given, 131072 at most
    \\         images need the model's vision tower: --mmproj, or an mmproj*.gguf beside the model or a directory up
    \\         --ple: optional override for a separate n-gram table (auto-resolved from ngram/Qwen4-35B-A3B-ngram-*.gguf)
    \\       mote models                     the packs: which this Mac has, which it can hold; download one
    \\       mote dump <model.gguf>          list metadata and tensors
    \\       mote selftest <model.gguf> <oracle.json>   tokenizer and chat rendering against the reference ids
    \\       mote weights <model.gguf>       serve dequantized rows on stdin/stdout (tests/vision.py)
    \\       mote logits <model.gguf> <ids file> [rows]   top 5 log-probabilities after every token, `rows` a forward
    \\       mote drafts <model.gguf> <ids file> [rows]   the MTP head's top 5 for the token after the next, after every forward
    \\       mote tower <mmproj.gguf> <image> <out file> [width]   the vision tower's rows of an image: u32 grid height and width, then f32 rows
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator(); // everything lives as long as the process
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    var args: std.ArrayList([]const u8) = .empty;
    _ = it.next();
    while (it.next()) |a| try args.append(gpa, a);

    const cmd = if (args.items.len > 0) args.items[0] else "";
    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "help")) return out("{s}", .{usage});
    if (std.mem.eql(u8, cmd, "models") and args.items.len == 1) return models.list(gpa);
    if (std.mem.eql(u8, cmd, "dump") and args.items.len == 2) return dump(gpa, args.items[1]);
    if (std.mem.eql(u8, cmd, "selftest") and args.items.len == 3) return selftest(gpa, args.items[1], args.items[2]);
    if (std.mem.eql(u8, cmd, "weights") and args.items.len == 2) return weights(gpa, args.items[1]);
    if (std.mem.eql(u8, cmd, "tower") and args.items.len >= 4) {
        return tower(gpa, args.items[1], args.items[2], args.items[3], if (args.items.len > 4) try std.fmt.parseInt(usize, args.items[4], 10) else 2048);
    }
    const drafts = std.mem.eql(u8, cmd, "drafts");
    if ((drafts or std.mem.eql(u8, cmd, "logits")) and args.items.len >= 3) {
        return logits(gpa, args.items[1], args.items[2], if (args.items.len > 3) try std.fmt.parseInt(usize, args.items[3], 10) else 1, drafts);
    }

    var path: ?[]const u8 = null;
    var ctx: ?usize = null;
    var mtp = true;
    var vision_on = true;
    var port: u16 = 8080;
    var in_agent = true;
    var mmproj: ?[]const u8 = null;
    var ple: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.items.len) : (i += 1) {
        const arg = args.items[i];
        if (path == null and arg.len > 0 and arg[0] != '-') {
            path = arg;
        } else if (std.mem.eql(u8, arg, "--no-mtp")) {
            mtp = false;
        } else if (std.mem.eql(u8, arg, "--no-vision")) {
            vision_on = false;
        } else if (std.mem.eql(u8, arg, "--no-agent")) {
            in_agent = false;
        } else {
            i += 1;
            if (i == args.items.len) return out("{s}", .{usage});
            if (std.mem.eql(u8, arg, "--port")) {
                port = try std.fmt.parseInt(u16, args.items[i], 10);
            } else if (std.mem.eql(u8, arg, "--ctx")) {
                ctx = try std.fmt.parseInt(usize, args.items[i], 10);
            } else if (std.mem.eql(u8, arg, "--mmproj")) {
                mmproj = args.items[i];
            } else if (std.mem.eql(u8, arg, "--ple")) {
                ple = args.items[i];
            } else return out("{s}", .{usage});
        }
    }
    return serve(gpa, path, if (in_agent) null else port, ctx, mtp, vision_on, mmproj, ple);
}

/// The model at `named`, or the one models.zig picks, as the agent's or behind the API on `port`. `mmproj`: its
/// vision tower, else one found near it serves. `ple`: optional n-gram table GGUF override.
/// `ctx` null: as long a context as the memory holds.
fn serve(gpa: std.mem.Allocator, named: ?[]const u8, port: ?u16, ctx: ?usize, mtp: bool, vision_on: bool, mmproj: ?[]const u8, ple: ?[]const u8) !void {
    // A name that is not a .gguf file names a pack.
    const path = if (named != null and std.mem.endsWith(u8, named.?, ".gguf")) named.? else try models.pick(gpa, named);
    // The pack's name: its first file's, less the shard count and the extension.
    var pack = std.fs.path.stem(path);
    if (std.mem.indexOf(u8, pack, "-00001-of-")) |at| pack = pack[0..at];
    if (port == null) agent.greet(pack);
    defer tui.close();
    // The weights, the kernels and the first forward take seconds and print nothing.
    var loading: tui.Loading = .{};
    loading.start(pack);
    errdefer loading.stop();
    const t0 = os.nowNs();
    // The tower and the conversations kept (the agent's one, or one a slot of the API's) take memory the context
    // and the chunk are fitted around.
    const tower_file = if (vision_on) mmproj orelse try findTower(gpa, path) else null;
    const md = try model.Model.load(gpa, path, ctx, mtp, ple, .{
        .conversations = if (port == null) 1 else @typeInfo(@FieldType(state.Cache, "slots")).array.len,
        .extra = if (tower_file) |file| os.fileSize(file) else 0,
    });
    try md.warm();
    const f = &md.file;
    const tok = try tokenizer.Tokenizer.init(gpa, f);
    var server = api.Server{
        .tok = &tok,
        .md = md,
        .cache = .init(md),
        .model_name = f.getString("general.name") orelse pack,
        .temperature = @floatCast(f.getFloat("general.sampling.temp") orelse 1.0),
        .top_k = @intCast(f.getInt("general.sampling.top_k") orelse 0),
        .top_p = @floatCast(f.getFloat("general.sampling.top_p") orelse 1.0),
        .eos = .{ try tok.special("<|im_end|>"), try tok.special("<|endoftext|>") },
    };
    // The agent's one conversation takes one slot; the API's clients may hold several.
    try server.cache.warm(if (port == null) 1 else server.cache.slots.len);
    if (tower_file) |file| {
        if (vision.Tower.load(gpa, md.dev, &md.ker, file, md.hp.dim)) |t| {
            server.tower = t;
            md.image_pad = try tok.special("<|image_pad|>");
        } else |e| {
            // One that only lay near the model may be another model's.
            if (mmproj != null) return e;
            std.debug.print("{s}: not this model's vision tower ({s})\n", .{ file, @errorName(e) });
        }
    }
    loading.stop();
    const on = port orelse return agent.run(gpa, &server, pack);
    out("Mote: {s} on http://127.0.0.1:{d}/v1 ({d} token context, {s}, loaded in {d:.1} s)\n", .{
        server.model_name, on, md.ctx, if (server.tower == null) "text only" else "text and images", os.msSince(t0) / 1000,
    });
    try http.serve(on, &server, api.Server.handle);
}

/// The first `mmproj*.gguf` in the model's directory or, as a repo ships it beside its quant folders, the one above.
fn findTower(gpa: std.mem.Allocator, path: []const u8) !?[]const u8 {
    var dir = std.fs.path.dirname(path) orelse ".";
    for (0..2) |_| {
        if (std.c.opendir(try gpa.dupeSentinel(u8, dir, 0))) |d| {
            defer _ = std.c.closedir(d);
            while (std.c.readdir(d)) |entry| {
                const name = std.mem.sliceTo(&entry.name, 0);
                if (std.mem.startsWith(u8, name, "mmproj") and std.mem.endsWith(u8, name, ".gguf")) return try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name });
            }
        }
        dir = std.fs.path.dirname(dir) orelse return null;
    }
    return null;
}

/// The rows the tower of the mmproj at `path` makes of the image file `image`, for a trunk `width` wide, into
/// `to`: the grid's height and width as u32, then the rows as f32 (tests/vision.py).
fn tower(gpa: std.mem.Allocator, path: []const u8, image: []const u8, to: []const u8, width: usize) !void {
    const dev = try metal.Device.init();
    var ker = try kernels.Kernels.init(gpa, dev);
    const t = try vision.Tower.load(gpa, dev, &ker, path, width);
    const rows = try t.embed(gpa, try os.readFile(gpa, image));
    const fd = std.c.open(try gpa.dupeSentinel(u8, to, 0), .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.CannotWrite;
    defer _ = std.c.close(fd);
    os.writeAll(fd, std.mem.asBytes(&[2]u32{ rows.gh, rows.gw }));
    os.writeAll(fd, std.mem.sliceAsBytes(rows.rows));
}

fn dump(gpa: std.mem.Allocator, path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    defer f.deinit();
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(gpa);
    var kit = f.kv.keyIterator();
    while (kit.next()) |k| try keys.append(gpa, k.*);
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (keys.items) |k| switch (f.kv.get(k).?) {
        .uint => |v| out("{s} = {d}\n", .{ k, v }),
        .int => |v| out("{s} = {d}\n", .{ k, v }),
        .float => |v| out("{s} = {d}\n", .{ k, v }),
        .bool => |v| out("{s} = {}\n", .{ k, v }),
        .string => |v| out("{s} = \"{s}\"{s}\n", .{ k, v[0..@min(v.len, 100)], if (v.len > 100) "..." else "" }),
        .array => |v| {
            out("{s} = [{d} x {s}]", .{ k, v.len, @tagName(v.elem_type) });
            if (v.elem_type != .string and v.elem_type != .bool and v.len <= 64) {
                for (0..v.len) |i| {
                    if (v.elem_type == .f32 or v.elem_type == .f64) out(" {d}", .{v.float(i)}) else out(" {d}", .{v.int(i)});
                }
            }
            out("\n", .{});
        },
    };
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        out("{s} [", .{name});
        for (t.dims[0..t.n_dims], 0..) |d, i| out("{s}{d}", .{ if (i > 0) ", " else "", d });
        out("] {s} shard {d} @{d} {d} bytes\n", .{ std.enums.tagName(quants.GgmlType, t.ty) orelse "?", t.shard, t.offset, t.data.len });
    }
}


/// Replays tests/fixtures/oracle.json (tests/gen_oracle.py): every text and conversation must tokenize to the ids
/// the release's own tokenizer and chat encoder produce.
fn selftest(gpa: std.mem.Allocator, path: []const u8, oracle_path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    const tok = try tokenizer.Tokenizer.init(gpa, &f);
    const oracle = try std.json.parseFromSliceLeaky(std.json.Value, gpa, try os.readFile(gpa, oracle_path), .{});
    var failed: usize = 0;
    var ids: std.ArrayList(u32) = .empty;

    const texts = oracle.object.get("texts").?.array.items;
    for (texts, 0..) |t, i| for ([_][]const u8{ "ids", "ids_special" }, [_]bool{ false, true }) |key, special| {
        ids.clearRetainingCapacity();
        try tok.encode(gpa, t.object.get("text").?.string, special, &ids);
        if (!sameIds(ids.items, t.object.get(key).?.array.items)) {
            failed += 1;
            out("FAIL text {d} ({s}): {s}\n", .{ i, key, t.object.get("text").?.string[0..@min(60, t.object.get("text").?.string.len)] });
            printDiff(&tok, ids.items, t.object.get(key).?.array.items);
        }
    };

    const cases = oracle.object.get("cases").?.array.items;
    for (cases) |c| {
        ids.clearRetainingCapacity();
        const r = chat.Renderer{ .gpa = gpa, .tok = &tok, .out = &ids };
        const effort = std.meta.stringToEnum(chat.Effort, c.object.get("effort").?.string).?;
        r.render(c.object.get("messages").?.array.items, c.object.get("tools").?.array.items, effort) catch |e| {
            failed += 1;
            out("FAIL case {s}: {s}\n", .{ c.object.get("id").?.string, @errorName(e) });
            continue;
        };
        if (!sameIds(ids.items, c.object.get("ids").?.array.items)) {
            failed += 1;
            out("FAIL case {s}\n", .{c.object.get("id").?.string});
            printDiff(&tok, ids.items, c.object.get("ids").?.array.items);
        }
    }
    out("selftest: {d} texts, {d} chat cases, {d} failed\n", .{ texts.len, cases.len, failed });
    if (failed != 0) std.process.exit(1);
}

fn sameIds(got: []const u32, want: []const std.json.Value) bool {
    if (got.len != want.len) return false;
    for (got, want) |g, w| if (g != w.integer) return false;
    return true;
}

/// The first few tokens from where the two sequences part.
fn printDiff(tok: *const tokenizer.Tokenizer, got: []const u32, want: []const std.json.Value) void {
    var i: usize = 0;
    while (i < got.len and i < want.len and got[i] == want[i].integer) i += 1;
    out("  at token {d} (got {d} tokens, want {d})\n  got: ", .{ i, got.len, want.len });
    for (got[i..@min(got.len, i + 8)]) |id| out(" {d}'{s}'", .{ id, tok.tokens[id] });
    out("\n  want:", .{});
    for (want[i..@min(want.len, i + 8)]) |w| out(" {d}'{s}'", .{ w.integer, tok.tokens[@intCast(w.integer)] });
    out("\n", .{});
}

/// The CPU reference decoder as a service, for tests/ref.py: each stdin line `<tensor> <first row> <rows>` answers
/// with u32 rows, u32 row length, then the rows as f32. A row is `dims[0]` weights; later dims count rows.
fn weights(gpa: std.mem.Allocator, path: []const u8) !void {
    var f = try gguf.File.open(gpa, path);
    var line: std.ArrayList(u8) = .empty;
    var vals: std.ArrayList(f32) = .empty;
    while (true) {
        line.clearRetainingCapacity();
        while (true) {
            var ch: [1]u8 = undefined;
            if (std.c.read(0, &ch, 1) != 1) return;
            if (ch[0] == '\n') break;
            try line.append(gpa, ch[0]);
        }
        var parts = std.mem.tokenizeScalar(u8, line.items, ' ');
        const t = f.tensors.get(parts.next() orelse return error.BadRequest) orelse return error.UnknownTensor;
        const first = try std.fmt.parseInt(usize, parts.next() orelse return error.BadRequest, 10);
        const rows = try std.fmt.parseInt(usize, parts.next() orelse return error.BadRequest, 10);
        const k: usize = @intCast(t.dims[0]);
        const row_bytes = kernels.rowBytes(t.ty, k);
        try vals.resize(gpa, rows * k);
        try quants.dequantize(t.ty, t.data[first * row_bytes ..][0 .. rows * row_bytes], vals.items);
        os.writeAll(1, std.mem.asBytes(&[2]u32{ @intCast(rows), @intCast(k) }));
        os.writeAll(1, std.mem.sliceAsBytes(vals.items));
    }
}

/// Teacher-forces the ids in `ids_path` (whitespace or comma separated) through the trunk, `rows` tokens a forward,
/// printing each position as tests/ref.py does: position, token, then the top 5 `id:logprob`. A forward of more
/// than `max_rows` leaves no logits: the ids then run as chunks up to the last 32, which run and print one by one.
/// `drafts`: the top 5 are the MTP head's for the token after the next, given the next, and only a forward's last
/// token has a line.
fn logits(gpa: std.mem.Allocator, path: []const u8, ids_path: []const u8, rows: usize, drafts: bool) !void {
    var ids: std.ArrayList(u32) = .empty;
    var words = std.mem.tokenizeAny(u8, try os.readFile(gpa, ids_path), " ,\n\t");
    while (words.next()) |w| try ids.append(gpa, try std.fmt.parseInt(u32, w, 10));
    var t0 = os.nowNs();
    const md = try model.Model.load(gpa, path, ids.items.len, drafts, null, .{});
    var st = try model.State.init(md);
    std.debug.print("load {d:.0} ms\n", .{os.msSince(t0)});
    const chunks = rows > model.max_rows;
    const printed = if (chunks) @min(32, ids.items.len) else ids.items.len;
    var at: usize = 0;
    while (at < ids.items.len) {
        const left = ids.items.len - at;
        const n = if (left > printed) @min(rows, md.chunk_rows, left - printed) else if (chunks) 1 else @min(rows, left);
        t0 = os.nowNs();
        try md.forward(&st, ids.items[at..][0..n], 0, false);
        std.debug.print("forward {d} rows: {d:.1} ms\n", .{ n, os.msSince(t0) });
        if (left <= printed) for (0..n) |m| {
            if (drafts) {
                if (m != n - 1 or left == n) continue;
                _ = try md.draft(&st, ids.items[at + n], 0, false);
            }
            var cands: [5]model.Cand = undefined;
            const lse = md.top(if (drafts) 0 else m, &cands);
            out("{d} {d}", .{ at + m, ids.items[at + m] });
            for (cands) |c| out(" {d}:{d:.4}", .{ c.id, c.logit - lse });
            out("\n", .{});
        };
        at += n;
    }
    md.report();
}
