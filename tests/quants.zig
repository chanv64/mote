//! Mega test 1: every ggml type through every shape kernel against the CPU reference, on the ggml-checked fixtures
//! and (MOTE_TEST_GGUF=<first shard>) on rows sampled from a real pack through the no-copy mapping.
//! Run with `./build.sh test`.
const std = @import("std");
const mote = @import("mote");
const quants = mote.quants;
const metal = mote.metal;
const kernels = mote.kernels;
const GgmlType = quants.GgmlType;
const gpa = std.testing.allocator;

const quantized = [_]GgmlType{ .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs, .iq1_s, .iq1_m };
const floats = [_]GgmlType{ .f32, .f16, .bf16 };
const all_types = quantized ++ floats;

/// A fixture is N raw blocks followed by ggml's own f32 dequant of them.
fn fixture(comptime ty: GgmlType) struct { blocks: []const u8, want: []const u8 } {
    const data = @embedFile("fixtures/" ++ @tagName(ty) ++ ".bin");
    const n = data.len / (ty.blockBytes() + 4 * ty.blockElems());
    return .{ .blocks = data[0 .. n * ty.blockBytes()], .want = data[n * ty.blockBytes() ..] };
}

test "CPU reference matches ggml for every quantized type" {
    inline for (quantized) |ty| {
        const fx = fixture(ty);
        const got = try gpa.alloc(f32, fx.want.len / 4);
        defer gpa.free(got);
        try quants.dequantize(ty, fx.blocks, got);
        for (got, 0..) |g, i| {
            const w: f32 = @bitCast(std.mem.readInt(u32, fx.want[4 * i ..][0..4], .little));
            try std.testing.expectApproxEqRel(w, g, 1e-5); // ggml's C build may fuse a*b-c
        }
    }
}

const Gpu = struct {
    arena: std.heap.ArenaAllocator,
    dev: metal.Device,
    ks: kernels.Kernels,

    fn init() !*Gpu {
        const g = try gpa.create(Gpu);
        g.arena = std.heap.ArenaAllocator.init(gpa);
        g.dev = try metal.Device.init();
        g.ks = try kernels.Kernels.init(g.arena.allocator(), g.dev);
        return g;
    }

    fn deinit(g: *Gpu) void {
        g.arena.deinit();
        gpa.destroy(g);
    }

    /// Runs one launch over `bufs` (bound in order, at `offsets`) and waits.
    fn run(g: *Gpu, l: kernels.Launch, bufs: []const metal.Buffer, offsets: []const usize) !void {
        const c = g.dev.commands();
        for (bufs, offsets, 0..) |b, off, i| c.setBuffer(b, off, i);
        c.launch(l);
        c.commit();
        try c.wait();
    }
};

/// `rows` rows of `k` weights of `ty`: the fixture's blocks cycled from a per-row phase (floats: random values).
/// `ref` receives the CPU reference.
fn makeWeight(comptime ty: GgmlType, rng: std.Random, k: usize, rows: usize, bytes: []u8, ref: []f32) !void {
    const bb = ty.blockBytes();
    if (comptime ty.isQuantized()) {
        const fx = fixture(ty);
        const n_fx = fx.blocks.len / bb;
        for (0..rows * k / ty.blockElems()) |b| {
            const src = rng.uintLessThan(usize, n_fx);
            @memcpy(bytes[b * bb ..][0..bb], fx.blocks[src * bb ..][0..bb]);
        }
    } else for (0..rows * k) |i| {
        const v = rng.float(f32) - 0.5;
        switch (ty) {
            .f32 => std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little),
            .f16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            .bf16 => std.mem.writeInt(u16, bytes[2 * i ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            else => unreachable,
        }
    }
    try quants.dequantize(ty, bytes[0 .. rows * k / ty.blockElems() * bb], ref);
}

test "GPU dequant equals the CPU reference for every type" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(3);
    inline for (all_types) |ty| {
        const n = 4096;
        const w = try g.dev.buffer(n / ty.blockElems() * ty.blockBytes());
        defer w.deinit();
        const ref = try gpa.alloc(f32, n);
        defer gpa.free(ref);
        try makeWeight(ty, prng.random(), n, 1, w.bytes(), ref);
        const o = try g.dev.buffer(n * 4);
        defer o.deinit();
        try g.run(try g.ks.dequant(ty, n), &.{ w, o }, &.{ 0, 0 });
        for (o.as(f32)[0..n], ref, 0..) |got, want, i| {
            if (!std.math.approxEqRel(f32, want, got, 1e-5)) {
                std.debug.print("{s}[{d}]: gpu {d} cpu {d}\n", .{ @tagName(ty), i, got, want });
                return error.TestUnexpectedResult;
            }
        }
    }
}

/// out = x w^T on the GPU against a CPU dot product over `ref`, to 1e-5 of the sum of magnitudes.
fn checkMatvec(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: metal.Buffer, w_off: usize, ref: []const f32, rng: std.Random) !void {
    const x = try g.dev.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.dev.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m }), &.{ w, x, o }, &.{ w_off, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var want: f64 = 0;
        var scale: f64 = 0;
        for (xv[mi * k ..][0..k], ref[r * k ..][0..k]) |a, b| {
            want += @as(f64, a) * b;
            scale += @abs(@as(f64, a) * b);
        }
        if (@abs(want - got[mi * n + r]) > 1e-5 * scale + 1e-30) {
            std.debug.print("{s} k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

/// out = silu(x w[0]^T) * (x w[1]^T), a SwiGLU's two weights in one matvec, against the CPU's: each factor to 1e-5
/// of its sum of magnitudes.
fn checkPair(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: [2]metal.Buffer, ref: [2][]const f32, rng: std.Random) !void {
    const x = try g.dev.buffer(m * k * 4);
    defer x.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    const o = try g.dev.buffer(m * n * 4);
    defer o.deinit();
    try g.run(try g.ks.matvec(.{ .ty = ty, .k = k, .n = n, .m = m, .pair = true }), &.{ w[0], x, o, w[1] }, &.{ 0, 0, 0, 0 });
    const got = o.as(f32);
    for (0..m) |mi| for (0..n) |r| {
        var sum = [2]f64{ 0, 0 };
        var scale = [2]f64{ 0, 0 };
        for (0..2) |half| for (xv[mi * k ..][0..k], ref[half][r * k ..][0..k]) |a, b| {
            sum[half] += @as(f64, a) * b;
            scale[half] += @abs(@as(f64, a) * b);
        };
        const want = silu(sum[0]) * sum[1];
        // silu's slope stays under 1.1.
        if (@abs(want - got[mi * n + r]) > 1e-5 * (1.1 * scale[0] * @abs(sum[1]) + scale[1] * @abs(silu(sum[0]))) + 1e-30) {
            std.debug.print("{s} pair k={d} n={d} m={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), k, n, m, mi, r, got[mi * n + r], want });
            return error.TestUnexpectedResult;
        }
    };
}

test "matvec equals a CPU dot product: every type, 1-8 activation rows, striped and column-major, ragged row counts, a SwiGLU's pair" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    // [k, n]: 4100 rows keeps 8 weight rows a simdgroup at one activation row and is ragged against every packing;
    // 2048 weights is 64 units of 32 (the column-major walk at 1-2 rows), 1280 a ragged 40; 1024 x 4100 takes the
    // grouped walk on M5 (3-8 rows) with 4 weight rows a simdgroup at 4-8, ragged, and 1024 x 32805 (3 rows only)
    // with 2.
    const shapes = [_][2]usize{ .{ 512, 4100 }, .{ 2048, 37 }, .{ 1280, 600 }, .{ 1024, 4100 }, .{ 1024, 32805 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            if (n > 4100) {
                try checkMatvec(g, ty, k, n, 3, w, 0, ref, rng);
                continue;
            }
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| try checkMatvec(g, ty, k, n, m, w, 0, ref, rng);
            const up = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer up.deinit();
            const up_ref = try gpa.alloc(f32, k * n);
            defer gpa.free(up_ref);
            try makeWeight(ty, rng, k, n, up.bytes(), up_ref);
            for ([_]usize{ 1, 3, 8 }) |m| try checkPair(g, ty, k, n, m, .{ w, up }, .{ ref, up_ref }, rng);
        }
    }
}

/// The matvec over the same activations in lane order (kernels/hc.metal LANE) gives exactly its row-order sums.
fn checkLane(g: *Gpu, ty: GgmlType, k: usize, n: usize, m: usize, w: metal.Buffer, rng: std.Random) !void {
    const x = try g.dev.buffer(m * k * 4);
    defer x.deinit();
    const xl = try g.dev.buffer(m * k * 4);
    defer xl.deinit();
    const xv = x.as(f32)[0 .. m * k];
    for (xv) |*v| v.* = rng.float(f32) - 0.5;
    // A row's float4 f, float4 f % 8 of unit f / 8, at float4 f % 8 * 32 + f / 8 % 32 of its block of 32 units.
    for (0..m) |mi| for (0..k / 4) |f| {
        const at = (f & ~@as(usize, 255)) + (f & 7) * 32 + ((f >> 3) & 31);
        @memcpy(xl.as(f32)[mi * k + 4 * at ..][0..4], xv[mi * k + 4 * f ..][0..4]);
    };
    const o = try g.dev.buffer(m * n * 4);
    defer o.deinit();
    const ol = try g.dev.buffer(m * n * 4);
    defer ol.deinit();
    const mat: kernels.Mat = .{ .ty = ty, .k = k, .n = n, .m = m };
    try g.run(try g.ks.matvec(mat), &.{ w, x, o }, &.{ 0, 0, 0 });
    var lane = mat;
    lane.lane = true;
    try g.run(try g.ks.matvec(lane), &.{ w, xl, ol }, &.{ 0, 0, 0 });
    std.testing.expectEqualSlices(u32, o.as(u32)[0 .. m * n], ol.as(u32)[0 .. m * n]) catch |err| {
        std.debug.print("{s} lane k={d} n={d} m={d}\n", .{ @tagName(ty), k, n, m });
        return err;
    };
}

test "lane-order activations give the matvec its row-order sums exactly: 32-weight types, split-K, column and grouped walks" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    // [k, n]: 8192 x 260 is hc_*_down_inject's, split-K on M5 like 2048 x 37; 1024 x 4100 takes the column walk at
    // 1-2 rows and the grouped one at 3-8.
    const shapes = [_][2]usize{ .{ 8192, 260 }, .{ 2048, 37 }, .{ 1024, 4100 } };
    var ran: usize = 0;
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            if (!g.ks.takesLane(.{ .ty = ty, .k = k, .n = n })) continue;
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |m| try checkLane(g, ty, k, n, m, w, rng);
            ran += 1;
        }
    }
    if (ran == 0) return error.SkipZigTest;
}

test "qgemm equals a CPU dot product: every type, ragged rows and outputs, each activation" {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    // [k, n, rows]: outputs ragged against the tile's 64 (the hyper-connections' 260), rows against its 32.
    const shapes = [_][3]usize{ .{ 512, 260, 45 }, .{ 2048, 128, 7 }, .{ 256, 64, 64 } };
    inline for (all_types) |ty| {
        for (shapes) |shape| {
            const k = shape[0];
            const n = shape[1];
            const rows = shape[2];
            const w = try g.dev.buffer(kernels.rowBytes(ty, k) * n);
            defer w.deinit();
            const ref = try gpa.alloc(f32, k * n);
            defer gpa.free(ref);
            try makeWeight(ty, rng, k, n, w.bytes(), ref);
            const a = try g.dev.buffer(rows * k * 2);
            defer a.deinit();
            const av = a.as(f16)[0 .. rows * k];
            for (av) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 4);
            const aux = try g.dev.buffer(rows * n * 4);
            defer aux.deinit();
            for (aux.as(f32)[0 .. rows * n]) |*v| v.* = rng.float(f32) * 4 - 2;
            const ctl = try g.dev.buffer(16);
            defer ctl.deinit();
            ctl.as(u32)[1] = @intCast(rows);
            const o = try g.dev.buffer(rows * n * 4);
            defer o.deinit();
            const hc = 4;
            const low = n / 2;
            for ([_]kernels.Act{ .none, .hc, .swiglu }, [_]usize{ kernels.QGEMM_ROWS, kernels.QGEMM_ROWS / 2, kernels.QGEMM_ROWS }) |act, tr| {
                var l = try g.ks.qgemm(ty, k, n, act, hc, low, false, 1, tr);
                l.groups[1] = (rows + tr - 1) / tr;
                try g.run(l, &.{ a, w, o, aux, ctl }, &.{ 0, 0, 0, 0, 0 });
                const got = o.as(f32);
                for (0..rows) |m| for (0..n) |r| {
                    var sum: f64 = 0;
                    var scale: f64 = 0;
                    for (av[m * k ..][0..k], ref[r * k ..][0..k]) |x, y| {
                        sum += @as(f64, x) * y;
                        scale += @abs(@as(f64, x) * y);
                    }
                    const gate: f64 = aux.as(f32)[m * n + r];
                    // The weights pass through halfs: 11 bits.
                    const tol = 1e-3 * scale + 1e-6;
                    const want, const slack = switch (act) {
                        .hc => if (r < low) .{ silu(sum / hc), tol / hc * 1.1 } else .{ 2 / (1 + @exp(-sum / hc)), tol / hc / 2 },
                        .swiglu => .{ sum * silu(gate), tol * @abs(silu(gate)) },
                        else => .{ sum, tol },
                    };
                    if (@abs(want - got[m * n + r]) > slack) {
                        std.debug.print("{s} qgemm {s} k={d} n={d} rows={d}: row {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(act), k, n, rows, m, r, got[m * n + r], want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

test "the expert gather equals a CPU dot product: every type, ragged runs, each output" {
    try expertGather(kernels.MOE_TILE_ROWS);
    try expertGather(kernels.MOE_SIMD_TILE_ROWS);
    try expertGather(kernels.MOE_SMALL_TILE_ROWS);
}

fn expertGather(comptime tr: usize) !void {
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(13);
    const rng = prng.random();
    const experts = 5;
    const k = 256;
    const n = 128;
    // Pairs of each expert: none, a few, tiles and a rest, a whole tile; and fewer than a tile in all.
    const cases = [_][experts]usize{ .{ 0, 3, 2 * tr + 5, tr, 37 }, .{ 5, 0, 9, 0, 1 } };
    inline for (all_types) |ty| {
        const bank = kernels.rowBytes(ty, k) * n * experts;
        const banks = [2]metal.Buffer{ try g.dev.buffer(bank), try g.dev.buffer(bank) };
        defer for (banks) |b| b.deinit();
        var refs: [2][]f32 = undefined;
        for (&refs, banks) |*ref, b| {
            ref.* = try gpa.alloc(f32, experts * n * k);
            try makeWeight(ty, rng, k, experts * n, b.bytes(), ref.*);
        }
        defer for (refs) |ref| gpa.free(ref);
        for (cases) |counts| {
            var total: usize = 0;
            for (counts) |c| total += c;
            const x = try g.dev.buffer(@max(total, tr) * k * 2);
            defer x.deinit();
            const xv = x.as(f16)[0 .. total * k];
            // Small: the paired output, a product of two sums, has to fit a half.
            for (xv) |*v| v.* = @floatCast((rng.float(f32) - 0.5) / 16);
            // Sorted place i holds pair order[i]; the picks are by pair.
            const order = try g.dev.buffer(total * 4);
            defer order.deinit();
            const pick = try g.dev.buffer(total * 8);
            defer pick.deinit();
            const runs = try g.dev.buffer(2 * (experts + 1) * 4);
            defer runs.deinit();
            const ord = order.as(u32)[0..total];
            for (ord, 0..) |*o, i| o.* = @intCast(i);
            rng.shuffle(u32, ord);
            const expert_of = try gpa.alloc(usize, total);
            defer gpa.free(expert_of);
            const weights = try gpa.alloc(f32, total);
            defer gpa.free(weights);
            var place: usize = 0;
            var tile: usize = 0;
            for (counts, 0..) |c, e| {
                runs.as(i32)[e] = @intCast(place);
                runs.as(i32)[experts + 1 + e] = @intCast(tile);
                for (place..place + c) |i| {
                    expert_of[i] = e;
                    weights[i] = rng.float(f32) + 0.5;
                    pick.as(u32)[2 * ord[i]] = @intCast(e);
                    pick.as(f32)[2 * ord[i] + 1] = weights[i];
                }
                place += c;
                tile += (c + tr - 1) / tr;
            }
            runs.as(i32)[experts] = @intCast(total);
            runs.as(i32)[2 * experts + 1] = @intCast(tile);
            const out = try g.dev.buffer(total * n * 4);
            defer out.deinit();
            // The dots of place i with both banks, and the sums of their magnitudes: halfs carry 11 bits.
            const dots = try gpa.alloc([2][2]f64, total * n);
            defer gpa.free(dots);
            for (0..total) |i| for (0..n) |r| for (refs, 0..) |ref, b| {
                var sum: f64 = 0;
                var scale: f64 = 0;
                for (xv[i * k ..][0..k], ref[(expert_of[i] * n + r) * k ..][0..k]) |a, w| {
                    sum += @as(f64, a) * w;
                    scale += @abs(@as(f64, a) * w);
                }
                dots[i * n + r][b] = .{ sum, scale };
            };
            const Mode = enum { sums, own, paired };
            for ([_]Mode{ .sums, .own, .paired }) |mode| {
                @memset(out.bytes(), 0xFF);
                var l = try g.ks.moeGather(ty, k, n, experts, switch (mode) {
                    .sums => .none,
                    .own => .weigh,
                    .paired => .swiglu,
                }, mode == .paired, tr, 0);
                // A tile past the last returns.
                l.groups[1] = tile + 1;
                try g.run(l, &.{ x, banks[0], out, banks[1], pick, order, runs }, &.{ 0, 0, 0, 0, 0, 0, 0 });
                for (0..total) |i| for (0..n) |r| {
                    const d = dots[i * n + r];
                    const got: f64, const want: f64, const tol: f64 = switch (mode) {
                        .sums => .{ out.as(f32)[i * n + r], d[0][0], 1e-3 * d[0][1] },
                        .own => .{ out.as(f16)[ord[i] * n + r], d[0][0], 1e-3 * (d[0][1] + @abs(d[0][0])) },
                        .paired => .{ out.as(f16)[i * n + r], silu(d[0][0]) * d[1][0] * weights[i], 4e-3 * (d[0][1] + 1) * (d[1][1] + 1) },
                    };
                    if (!(@abs(want - got) <= tol + 1e-6)) {
                        std.debug.print("{s} {s} runs {any}: place {d} out {d}: gpu {d} cpu {d}\n", .{ @tagName(ty), @tagName(mode), counts, i, r, got, want });
                        return error.TestUnexpectedResult;
                    }
                };
            }
        }
    }
}

test "real tensors: one of each type in the pack, rows sampled through the no-copy mapping" {
    const path = std.mem.span(std.c.getenv("MOTE_TEST_GGUF") orelse return error.SkipZigTest);
    const pool = metal.Pool.open();
    defer pool.close();
    const g = try Gpu.init();
    defer g.deinit();
    var f = try mote.gguf.File.open(gpa, path);
    defer f.deinit();
    const page = std.heap.pageSize();
    const shard = try g.dev.bufferNoCopy(f.maps[0][0 .. f.maps[0].len / page * page]);
    defer shard.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    var seen: [64]bool = @splat(false);
    for (f.tensors.keys(), f.tensors.values()) |name, t| {
        if (t.shard != 0 or t.n_dims < 2 or seen[@backingInt(t.ty)] or t.dims[0] % 32 != 0) continue;
        seen[@backingInt(t.ty)] = true;
        const k: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.elems() / k);
        const n = @min(rows, 512);
        const row0 = prng.random().uintLessThan(usize, rows - n + 1);
        const rb = kernels.rowBytes(t.ty, k);
        const ref = try gpa.alloc(f32, k * n);
        defer gpa.free(ref);
        try quants.dequantize(t.ty, t.data[row0 * rb ..][0 .. n * rb], ref);
        std.debug.print("  {s} {s} rows {d}..{d} of {d}x{d}\n", .{ @tagName(t.ty), name, row0, row0 + n, rows, k });
        for ([_]usize{ 1, 8 }) |m| try checkMatvec(g, t.ty, k, n, m, shard, @intCast(t.offset + row0 * rb), ref, prng.random());
    }
}
