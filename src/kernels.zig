//! Kernel sources from `kernels/` beside the executable and the pipelines compiled from them. A pipeline is one
//! `.metal` file specialised by integer macros (TY, K, N, M, ...): constant loop bounds, no per-dispatch shape
//! buffers. Pipelines are cached by (file, macros).
const std = @import("std");
const metal = @import("gpu.zig");
const os = @import("os.zig");

const GgmlType = @import("quants.zig").GgmlType;

pub const Macro = metal.Macro;

/// Up to this many activation rows go through the matvec (decode, MTP verify): one kernel instance decodes each
/// weight once for all of them. The constants below are mlx-serve's, swept in situ there (sdk/quant/gguf/kernels.zig).
pub const MATVEC_MAX_ROWS = 8;
const SIMD_WIDTH = 32;
const SIMDGROUPS = 2;
/// Warps a CUDA matvec block puts in flight.
const CUDA_WARPS = 4;
/// The blocks of a matvec's grid a multiprocessor holds (kernels/cuda/matvec.cu): its warps loop over the rows.
const CUDA_BLOCKS = 8;
/// Simdgroups a matvec should put in flight before it starts packing rows.
const MIN_SIMDGROUPS = 512;

/// An MoE bank's picked experts: weight rows a simdgroup owns and simdgroups a threadgroup (mlx-serve's gather), the
/// latter 2 without matrix units (M4: 2.5% more tokens a second decoding than 8).
const GATHER_RPT = 4;
const GATHER_SIMDGROUPS = 8;
const GATHER_SIMDGROUPS_SIMD = 2;

/// What a matvec does to a dot product before storing it (kernels/matvec.metal ACT). `bias` to `bias_add`: the
/// vision tower's, which only `gemm` knows. `conv`: GatedDeltaNet's conv (`Mat.conv`), which only the matvec does.
pub const Act = enum(u8) { none, hc, swiglu, weigh, bias, gelu, gelu_erf, bias_add, conv };

/// GatedDeltaNet's causal conv at the end of its projection's matvec: the channels it takes (the first rows), its
/// taps, and the state's slots and floats a slot.
pub const Conv = struct { ch: usize, taps: usize, slots: usize, slot: usize };

/// The chunk family's tile (kernels/gemm.metal): rows by outputs a threadgroup of the matrix units takes, and its
/// simdgroups. 64 x 64 over 4 measured best on an M5 Ultra (58 T multiply-adds a second; 32 x 32 over 1: 50 T).
pub const GEMM_ROWS = if (metal.is_cuda) 128 else 64;
/// CUDA's integer `gemm`: the rows a block takes, and the K its steps (kernels/cuda/imma.cuh) divide.
pub const GEMM_INT_ROWS = 64;
pub const INT_K = 128;
/// Rows of an expert a `moeGather` threadgroup takes: its weights are decoded once per that many. On the matrix units:
pub const MOE_TILE_ROWS = 64;
/// Without them, on 8x8 simdgroup matrices (kernels/moe_gather.metal NK): a chunk's tile, and a short chunk's, where an
/// expert has a few rows. A step decodes MOE_SIMD_STEP weights of each weight row.
pub const MOE_SIMD_TILE_ROWS = 32;
pub const MOE_SMALL_TILE_ROWS = 8;
/// A short chunk's on CUDA: an expert gets only a few of its rows.
pub const MOE_CUDA_SMALL_TILE_ROWS = 16;
const MOE_SIMD_STEP = 32;
/// Rows a `qgemm` threadgroup takes: the weight rows are decoded once per that many.
pub const QGEMM_ROWS = 32;
/// Outputs and simdgroups of a `gemm` threadgroup. On CUDA (kernels/cuda/gemm.cu) 8 warps take 64 x 128, or 64 x 64.
const GEMM_COLS = if (metal.is_cuda) 128 else 64;
const GEMM_SIMDGROUPS = if (metal.is_cuda) 8 else 4;

pub const Mat = struct {
    ty: GgmlType,
    k: usize,
    n: usize,
    /// Activation rows (tokens).
    m: usize = 1,
    /// Floats between activation rows when they sit in wider rows (0: k), and between rows of out (0: n).
    xs: usize = 0,
    os: usize = 0,
    act: Act = .none,
    /// `.hc`: the stream count and the low rank.
    hc: usize = 0,
    low: usize = 0,
    /// An MoE bank: experts picked per token (n rows each), and whether every pick has its own activation row.
    picks: usize = 0,
    own_rows: bool = false,
    /// A SwiGLU's gate with its other half, a second weight of the same type and shape.
    pair: bool = false,
    /// `.conv`: its shape. Buffers 3 the conv's weights, 4 its state, 5 the control block.
    conv: ?Conv = null,
    /// Buffer 1 holds the activations in lane order (kernels/hc.metal LANE), rows of a multiple of 32 units.
    lane: bool = false,
    /// CUDA: buffer 1 holds the activations as `quantX` made them, for the integer kernel (`dp4a`), not as floats.
    quantized: bool = false,
};

/// Whether a K-quant's units, wider than 32 weights, would leave lanes of a simdgroup idle on rows this short:
/// the kernel then decodes their 32-weight slices. Not by how many rows a simdgroup takes: the slices add up in
/// another order, and a token's logits must not depend on how many tokens its forward has.
fn wantsSlices(unit: usize, k: usize) bool {
    return unit > 32 and k / unit < SIMD_WIDTH;
}

/// A pipeline and its grid, ready to dispatch.
pub const Launch = struct { pipeline: metal.Pipeline, groups: [3]usize, group: [3]usize };

/// Weights per decode unit as the matvecs see `ty` (floats come in units of 32).
pub fn unitElems(ty: GgmlType) usize {
    return if (ty.isQuantized()) ty.unitElems() else 32;
}

/// Bytes per row of `k` weights.
pub fn rowBytes(ty: GgmlType, k: usize) usize {
    return k / ty.blockElems() * ty.blockBytes();
}

pub const Kernels = struct {
    gpa: std.mem.Allocator,
    dev: metal.Device,
    dir: []const u8,
    /// File name -> source with its `#include "..."` lines resolved.
    sources: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// "file|NAME=v|..." -> pipeline.
    pipelines: std.StringHashMapUnmanaged(metal.Pipeline) = .empty,
    lock: os.Mutex = .{},

    pub fn init(gpa: std.mem.Allocator, dev: metal.Device) !Kernels {
        // MOTE_KERNELS overrides the directory beside the executable (the test binary lives in zig's cache).
        if (std.c.getenv("MOTE_KERNELS")) |d| return .{ .gpa = gpa, .dev = dev, .dir = std.mem.span(d) };
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try std.fmt.allocPrint(gpa, "{s}/kernels", .{try os.exeDir(&buf)});
        return .{ .gpa = gpa, .dev = dev, .dir = dir };
    }

    /// `file` with every `#include "x"` replaced by x's text (once per file, like `#pragma once`).
    fn source(self: *Kernels, file: []const u8) ![]const u8 {
        if (self.sources.get(file)) |s| return s;
        var text: std.ArrayList(u8) = .empty;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(self.gpa);
        try self.inline_(&text, &seen, file);
        const s = try text.toOwnedSlice(self.gpa);
        try self.sources.put(self.gpa, try self.gpa.dupe(u8, file), s);
        return s;
    }

    fn inline_(self: *Kernels, text: *std.ArrayList(u8), seen: *std.StringHashMapUnmanaged(void), file: []const u8) !void {
        if ((try seen.getOrPut(self.gpa, file)).found_existing) return;
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const raw = os.readFile(self.gpa, try std.fmt.bufPrint(&pbuf, "{s}/{s}", .{ self.dir, file })) catch |e| {
            std.debug.print("kernel source {s}/{s}: {s}\n", .{ self.dir, file, @errorName(e) });
            return e;
        };
        // `raw` stays allocated: `seen` keys and nested include names point into it.
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            const t = std.mem.trim(u8, line, " \t");
            if (std.mem.startsWith(u8, t, "#include \"")) {
                const name = t[10 .. std.mem.lastIndexOfScalar(u8, t, '"') orelse return error.BadInclude];
                try self.inline_(text, seen, name);
            } else {
                try text.appendSlice(self.gpa, line);
                try text.append(self.gpa, '\n');
            }
        }
    }

    /// out[m, n] = act(x[m, k] w^T), or an MoE bank's picked experts (kernels/matvec.metal). Buffers: 0 w, 1 x, 2 out,
    /// 3 the gate rows (`.swiglu`) or the other weight (`pair`), 4 the picks.
    pub fn matvec(self: *Kernels, o: Mat) !Launch {
        std.debug.assert(o.m >= 1 and (o.picks > 0 or o.m <= MATVEC_MAX_ROWS) and o.k % unitElems(o.ty) == 0);
        if (metal.is_cuda) return self.matvecCuda(o);
        // M1/M2 (no Dynamic Caching) thrash L1 on stride-256B x reads and spill on multi-row plain matvecs: use
        // coalesced 16-lanes/block K-quant matvec (kernels/matvec_k.h) and split M across grid.z for wide batches.
        const dyn = self.dev.dynamicCaching();
        const unit = unitElems(o.ty);
        const coal_k = !dyn and o.picks == 0 and (o.ty == .q4_k or o.ty == .q5_k or o.ty == .q6_k or o.ty == .iq4_xs) and o.k % 256 == 0;
        const split_m = !dyn and o.picks == 0 and (if (coal_k) o.m > 4 else if (unit == 32) o.m > 2 else o.m > 1);
        // Activation rows one instance multiplies at once: every token's for a plain weight, one pick's for a bank.
        const rows: usize = if (o.picks > 0 or split_m) 1 else o.m;
        const nax = self.dev.matrixUnits();
        // The column-major walk: 32-weight units, loading activations into registers once for all of a simdgroup's
        // rows (1: >= 32 units/row, few activation rows; 2: 16 units/row with 2 rows in parallel per simdgroup, e.g.
        // ffn_down_exps; 3: >= 32 units/row, a verify step's 3 or more activation rows, two at a time, on M5).
        const cols_want: usize = if (!coal_k and unit == 32 and rows <= 2 and o.k / 32 >= SIMD_WIDTH) 1 else if (!coal_k and unit == 32 and rows == 1 and o.k / 32 == 16) 2 else if (nax and !coal_k and unit == 32 and rows >= 3 and o.picks == 0 and !o.pair and o.k / 32 >= SIMD_WIDTH) 3 else 0;
        // On wide NAX GPUs, low-N high-K projections (hc_*_down_inject [8192, 260], ffn_gate_inp [2048, 256],
        // ssm_beta_alpha [2048, 64]) starve cores with 1 simdgroup/row: split K across KSG simdgroups in a threadgroup.
        const n = o.n << @intFromBool(o.pair);
        const units = o.k / unit;
        var ksg: usize = 1;
        if (nax and o.picks == 0 and !o.pair and n < 1024 and units >= 2 * SIMD_WIDTH) {
            while (ksg < 8 and n * ksg < 2048 and units >= 2 * ksg * SIMD_WIDTH) ksg *= 2;
        }
        // Weight rows per simdgroup: a thread keeps rows x per running sums, held to ~16 floats so they stay in
        // registers; small weights are latency bound, so fewer rows a simdgroup put more of them in flight. On M5
        // (80 cores), RPT = 1 on the striped and 1-2 row column walks maximizes simdgroups in flight and avoids
        // register pressure (2 activation rows: 25% faster than RPT = 2); the grouped walk wants 4 rows to reuse
        // the activations it holds, as long as that leaves 1024 simdgroups. At 3 rows its second group holds one
        // row and decodes the weights again, which more rows a simdgroup only pay for on wide outputs (Q8_0 at 3
        // rows, striped walk -> grouped: 2048 x 12288 40.4 -> 35.7 us at RPT 1, the 248,320-row head 682 -> 547
        // us at RPT 2).
        var rpt: usize = if (ksg > 1) 1 else if (o.picks > 0) (if (!dyn) 8 else GATHER_RPT) else if (coal_k) (if (rows == 1) 4 else 2) else if (cols_want == 3) (if (rows > 3) 4 else if (n >= 32768) 2 else 1) else if (cols_want == 1) (if (nax) 1 else 2) else if (nax) 1 else if (rows <= 2) 8 else if (rows <= 4) 4 else if (rows <= 5) 2 else 1;
        if (cols_want == 3) {
            while (rpt > 1 and n / rpt < 1024) rpt /= 2;
        }
        // Weight rows in all: a pair's are the two weights' by turns, so no less than two a simdgroup.
        const least: usize = if (o.pair) 2 else 1;
        while (ksg == 1 and o.picks == 0 and rpt > least and n / rpt < MIN_SIMDGROUPS) rpt /= 2;
        rpt = @max(rpt, least);
        const cols: usize = if (ksg == 1 and (cols_want != 2 or rpt >= 2)) cols_want else 0;
        const sgs: usize = if (ksg > 1) ksg else if (o.picks > 0) (if (nax) GATHER_SIMDGROUPS else GATHER_SIMDGROUPS_SIMD) else if (coal_k) (if (rows <= 2) 4 else 2) else SIMDGROUPS;
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(o.ty) },      .{ .name = "K", .value = @intCast(o.k) },
            .{ .name = "N", .value = @intCast(o.n) },           .{ .name = "M", .value = @intCast(o.m) },
            .{ .name = "RPT", .value = @intCast(rpt) },         .{ .name = "COLS", .value = @intCast(cols) },
            .{ .name = "XS", .value = @intCast(if (o.xs == 0) o.k else o.xs) }, .{ .name = "ACT", .value = @intFromEnum(o.act) },
            .{ .name = "HC", .value = @intCast(o.hc) },         .{ .name = "LOW", .value = @intCast(o.low) },
            .{ .name = "PICKS", .value = @intCast(o.picks) },   .{ .name = "XDIV", .value = @intCast(if (o.own_rows) 1 else @max(o.picks, 1)) },
            .{ .name = "PAIR", .value = @intFromBool(o.pair) },
            .{ .name = "SPLIT_M", .value = @intFromBool(split_m) },
            .{ .name = "COAL_K", .value = @intFromBool(coal_k) },
        });
        if (ksg > 1) try macros.append(self.gpa, .{ .name = "KSG", .value = @intCast(ksg) });
        if (o.conv) |c| {
            // A lane must hold every token of a channel.
            std.debug.assert(o.act == .conv and !split_m and !coal_k);
            try macros.appendSlice(self.gpa, &.{
                .{ .name = "CH", .value = @intCast(c.ch) },       .{ .name = "TAPS", .value = @intCast(c.taps) },
                .{ .name = "SLOTS", .value = @intCast(c.slots) }, .{ .name = "SLOT", .value = @intCast(c.slot) },
            });
        }
        if (o.os != 0) try macros.append(self.gpa, .{ .name = "OS", .value = @intCast(o.os) });
        if (o.lane) {
            std.debug.assert(self.takesLane(o) and !split_m and !coal_k);
            try macros.append(self.gpa, .{ .name = "MV_LANE", .value = 1 });
        }
        if (!coal_k and wantsSlices(unit, o.k)) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        const p = try self.get("matvec", macros.items);
        const gy: usize = if (ksg > 1) n else (n + rpt * sgs - 1) / (rpt * sgs);
        return .{ .pipeline = p, .groups = .{ 1, gy, if (o.picks > 0) o.m * o.picks else if (split_m) o.m else 1 }, .group = .{ SIMD_WIDTH, sgs, 1 } };
    }

    /// Bytes of codebook a type's `dp4a` kernel stages in shared memory (kernels/cuda/dp4a.cuh), or null where it has
    /// no integer dot product.
    fn dp4aGrid(ty: GgmlType) ?usize {
        return switch (ty) {
            .q8_0, .q4_k, .q5_k, .iq4_xs => 0,
            .iq2_xxs, .iq3_xxs => 2048,
            .iq3_s => 2048,
            .iq2_xs => 4096,
            .iq1_s, .iq1_m, .iq2_s => 8192,
            else => null,
        };
    }

    /// Whether a bank or weight of `ty` runs in integers on the matrix units (`moeGather`'s `moe_mma`, `gemmInt`): the
    /// type has the matvec's dot product. MOTE_NO_DP4A=1: never.
    pub fn intMma(ty: GgmlType) bool {
        if (!metal.is_cuda or std.c.getenv("MOTE_NO_DP4A") != null) return false;
        return (dp4aGrid(ty) orelse return false) <= 47 * 1024;
    }

    /// Whether `matvecCuda` runs `o` in integers against the activations quantized to 8 bits (`quantX`): its type has
    /// the dot product, its rows' slices of 32 weights divide among the lanes, and the codebook fits a block's static
    /// shared memory. MOTE_NO_DP4A=1: never, the decoders' floats instead.
    pub fn dp4a(o: Mat) bool {
        if (!metal.is_cuda or std.c.getenv("MOTE_NO_DP4A") != null) return false;
        const grid = dp4aGrid(o.ty) orelse return false;
        const slices = o.k / 32;
        return o.k % 32 == 0 and (slices >= 32 or std.math.isPowerOfTwo(slices)) and grid <= 47 * 1024;
    }

    /// Whether `matvec` can read `o`'s activations in lane order (`Mat.lane`): on M5, a plain weight of 32-weight units
    /// (wider ones are walked whole) whose rows are a multiple of 32 units.
    pub fn takesLane(self: *Kernels, o: Mat) bool {
        return !metal.is_cuda and self.dev.matrixUnits() and self.dev.dynamicCaching() and o.picks == 0 and !o.pair and
            o.conv == null and unitElems(o.ty) == 32 and o.k % (32 * SIMD_WIDTH) == 0;
    }

    /// The activation rows `o` multiplies, which `quantX` quantizes.
    pub fn quantRows(o: Mat) usize {
        return if (o.picks > 0) o.m * o.picks / (if (o.own_rows) 1 else o.picks) else o.m;
    }

    /// The `rows` rows of `k` floats or, `half_in`, halfs, `xs` apart, as the records an integer matvec or MoE bank reads
    /// (kernels/cuda/quant_x.cu), `k / 32 * 48` bytes a row. Buffers: 0 the values, 1 the records.
    pub fn quantX(self: *Kernels, k: usize, xs: usize, rows: usize, half_in: bool) !Launch {
        const p = try self.get("quant_x", &.{
            .{ .name = "K", .value = @intCast(k) },       .{ .name = "XS", .value = @intCast(xs) },
            .{ .name = "XR", .value = @intCast(rows) },   .{ .name = "XH", .value = @intFromBool(half_in) },
        });
        return .{ .pipeline = p, .groups = .{ (rows * (k / 32) + 15) / 16, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// `matvec` on CUDA (kernels/cuda/matvec.cu): a warp an output row at a time, `CUDA_WARPS` warps a block.
    fn matvecCuda(self: *Kernels, o: Mat) !Launch {
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(o.ty) },      .{ .name = "K", .value = @intCast(o.k) },
            .{ .name = "N", .value = @intCast(o.n) },           .{ .name = "M", .value = @intCast(o.m) },
            .{ .name = "XS", .value = @intCast(if (o.xs == 0) o.k else o.xs) }, .{ .name = "ACT", .value = @intFromEnum(o.act) },
            .{ .name = "HC", .value = @intCast(o.hc) },         .{ .name = "LOW", .value = @intCast(o.low) },
            .{ .name = "PICKS", .value = @intCast(o.picks) },   .{ .name = "XDIV", .value = @intCast(if (o.own_rows) 1 else @max(o.picks, 1)) },
            .{ .name = "PAIR", .value = @intFromBool(o.pair) },
            .{ .name = "DP4A", .value = @intFromBool(o.quantized) },
        });
        if (o.conv) |c| try macros.appendSlice(self.gpa, &.{
            .{ .name = "CH", .value = @intCast(c.ch) },       .{ .name = "TAPS", .value = @intCast(c.taps) },
            .{ .name = "SLOTS", .value = @intCast(c.slots) }, .{ .name = "SLOT", .value = @intCast(c.slot) },
        });
        if (o.os != 0) try macros.append(self.gpa, .{ .name = "OS", .value = @intCast(o.os) });
        if (wantsSlices(unitElems(o.ty), o.k)) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        const p = try self.get("matvec", macros.items);
        const tasks = o.n * (if (o.picks > 0) o.m * o.picks else 1);
        const blocks = @min((tasks + CUDA_WARPS - 1) / CUDA_WARPS, self.dev.cores() * CUDA_BLOCKS);
        return .{ .pipeline = p, .groups = .{ 1, blocks, 1 }, .group = .{ SIMD_WIDTH, CUDA_WARPS, 1 } };
    }

    /// A hyper-connection's read (kernels/hc_mix.metal): buffers 0 the up projection, 1 the low-rank rows, 2 the
    /// normed streams, 3 out [m, dim].
    pub fn hcMix(self: *Kernels, ty: GgmlType, low: usize, dim: usize, hc: usize, m: usize, xs: usize) !Launch {
        if (metal.is_cuda) return self.hcMixCuda(ty, low, dim, hc, m, xs);
        const raw_unit = unitElems(ty);
        const want_slices = wantsSlices(raw_unit, low);
        // On GPUs with Dynamic Caching (M3+), packing wide-unit K-quants (e.g. Q4_K UNIT=64 -> 2 outputs/simdgroup)
        // skips UNIT32 slicing and cuts loads in half; on M1/M2 keep UNIT32 to avoid register spilling on multi-row.
        const use_wide = self.dev.dynamicCaching() and (low % raw_unit == 0) and (hc * (low / raw_unit) <= SIMD_WIDTH) and (SIMD_WIDTH % (hc * (low / raw_unit)) == 0);
        const unit = if (!use_wide and want_slices) 32 else raw_unit;
        const mv_units = low / unit;
        const packed_lanes = hc * mv_units;
        const use_packed = (low % unit == 0) and packed_lanes <= SIMD_WIDTH and (SIMD_WIDTH % packed_lanes == 0) and (mv_units > 0 and (mv_units & (mv_units - 1)) == 0) and (hc > 0 and (hc & (hc - 1)) == 0);
        const per_sg: usize = if (use_packed) SIMD_WIDTH / packed_lanes else 1;
        const stage = use_packed and m >= 3 and low % 4 == 0;
        const hc_r: usize = if (stage) 2 else 1;
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(low) },
            .{ .name = "N", .value = @intCast(hc * dim) }, .{ .name = "M", .value = @intCast(m) },
            .{ .name = "XS", .value = @intCast(xs) },    .{ .name = "COLS", .value = 0 },
            .{ .name = "HC", .value = @intCast(hc) },    .{ .name = "DIM", .value = @intCast(dim) },
            .{ .name = "HC_STAGE", .value = @intFromBool(stage) }, .{ .name = "HC_R", .value = @intCast(hc_r) },
        });
        if (!use_wide and want_slices) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        const p = try self.get("hc_mix", macros.items);
        const per_tg = SIMDGROUPS * per_sg * hc_r;
        return .{ .pipeline = p, .groups = .{ 1, (dim + per_tg - 1) / per_tg, 1 }, .group = .{ SIMD_WIDTH, SIMDGROUPS, 1 } };
    }

    /// `hcMix` on CUDA (kernels/cuda/hc_mix.cu): a warp packs `32 / (hc * units)` outputs, which needs the low rank's units
    /// to be a power of two that fit: the weight's wide units, or their 32-weight slices, whichever does.
    fn hcMixCuda(self: *Kernels, ty: GgmlType, low: usize, dim: usize, hc: usize, m: usize, xs: usize) !Launch {
        const raw_unit = unitElems(ty);
        const slices = !(low % raw_unit == 0 and std.math.isPowerOfTwo(low / raw_unit) and hc * (low / raw_unit) <= SIMD_WIDTH);
        const lanes = hc * low / (if (slices) 32 else raw_unit);
        var macros: std.ArrayList(Macro) = .empty;
        defer macros.deinit(self.gpa);
        try macros.appendSlice(self.gpa, &.{
            .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(low) },
            .{ .name = "N", .value = @intCast(hc * dim) }, .{ .name = "M", .value = @intCast(m) },
            .{ .name = "XS", .value = @intCast(xs) },    .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "DIM", .value = @intCast(dim) },
        });
        if (slices) try macros.append(self.gpa, .{ .name = "UNIT32", .value = 1 });
        const p = try self.get("hc_mix", macros.items);
        const per_block = CUDA_WARPS * (SIMD_WIDTH / lanes);
        return .{ .pipeline = p, .groups = .{ 1, (dim + per_block - 1) / per_block, 1 }, .group = .{ SIMD_WIDTH, CUDA_WARPS, 1 } };
    }

    /// out[rows, n] = act(a[rows, k] b[n, k]^T) on the matrix units, a and b halfs, out floats or, `half_out`, halfs
    /// (kernels/gemm.metal), `per` rows a token. Buffers:
    /// 0 a, 1 b, 2 out, 3 what the activation reads, 4 the control block. The grid's y counts GEMM_ROWS rows.
    pub fn gemm(self: *Kernels, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) !Launch {
        // Half as wide a tile where that leaves fewer idle columns: the hyper-connections' 260 outputs.
        const cols: usize = if ((n - 1) % GEMM_COLS < GEMM_COLS / 2) GEMM_COLS / 2 else GEMM_COLS;
        const simdgroups = if (metal.is_cuda) GEMM_SIMDGROUPS else GEMM_SIMDGROUPS * cols / GEMM_COLS;
        const p = try self.get("gemm", &.{
            .{ .name = "K", .value = @intCast(k) },         .{ .name = "N", .value = @intCast(n) },
            .{ .name = "ACT", .value = @intFromEnum(act) }, .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },     .{ .name = "TM", .value = GEMM_ROWS },
            .{ .name = "TN", .value = @intCast(cols) },     .{ .name = "SGS", .value = @intCast(simdgroups) },
            .{ .name = "HOUT", .value = @intFromBool(half_out) }, .{ .name = "PER", .value = @intCast(per) },
            self.run(),
        });
        return .{ .pipeline = p, .groups = .{ (n + cols - 1) / cols, 1, 1 }, .group = .{ SIMD_WIDTH * simdgroups, 1, 1 } };
    }

    /// `gemm` in integers on the matrix units (kernels/cuda/gemm_mma.cu), for a type `intMma` takes and a `k` that
    /// `INT_K` divides: buffer 0 holds `quantX`'s records of the rows, buffer 1 the weight's own blocks. The grid's y
    /// counts GEMM_INT_ROWS rows.
    pub fn gemmInt(self: *Kernels, ty: GgmlType, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) !Launch {
        std.debug.assert(k % INT_K == 0);
        const p = try self.get("gemm_mma", &.{
            .{ .name = "TY", .value = @backingInt(ty) },    .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },         .{ .name = "ACT", .value = @intFromEnum(act) },
            .{ .name = "HC", .value = @intCast(hc) },       .{ .name = "LOW", .value = @intCast(low) },
            .{ .name = "TR", .value = GEMM_INT_ROWS },      .{ .name = "HOUT", .value = @intFromBool(half_out) },
            .{ .name = "PER", .value = @intCast(per) },
        });
        return .{ .pipeline = p, .groups = .{ (n + 63) / 64, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// `gemm` split across `sk` K-slices on the matrix units for short chunks where small N starves wide GPUs:
    /// writes `sk` partial float tiles into buffer 2, reduced by `gemmReduce`.
    pub fn gemmSplitK(self: *Kernels, k: usize, n: usize, tm: usize, tn: usize, sgs: usize, sk: usize, per: usize) !Launch {
        const p = try self.get("gemm", &.{
            .{ .name = "K", .value = @intCast(k) },       .{ .name = "N", .value = @intCast(n) },
            .{ .name = "ACT", .value = 0 },               .{ .name = "HC", .value = 0 },
            .{ .name = "LOW", .value = 0 },               .{ .name = "TM", .value = @intCast(tm) },
            .{ .name = "TN", .value = @intCast(tn) },     .{ .name = "SGS", .value = @intCast(sgs) },
            .{ .name = "HOUT", .value = 0 },              .{ .name = "PER", .value = @intCast(per) },
            .{ .name = "SK", .value = @intCast(sk) },     self.run(),
        });
        return .{ .pipeline = p, .groups = .{ (n + tn - 1) / tn, 1, sk }, .group = .{ SIMD_WIDTH * sgs, 1, 1 } };
    }

    /// Reduces `sk` split-K partial float tiles (kernels/gemm_reduce.metal). Buffers: 0 part, 1 out, 2 aux (`.swiglu`),
    /// 3 the control block.
    pub fn gemmReduce(self: *Kernels, n: usize, sk: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize) !Launch {
        const p = try self.get("gemm_reduce", &.{
            .{ .name = "N", .value = @intCast(n) },         .{ .name = "SK", .value = @intCast(sk) },
            .{ .name = "ACT", .value = @intFromEnum(act) }, .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },     .{ .name = "HOUT", .value = @intFromBool(half_out) },
            .{ .name = "PER", .value = @intCast(per) },
        });
        return .{ .pipeline = p, .groups = .{ (n / 4 + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } };
    }

    /// `gemm` straight off a weight of `ty` where there are no matrix units (kernels/qgemm.metal): no dequant pass.
    /// Buffers: 0 a, 1 the weight, 2 out, 3 the gate rows (`.swiglu`), 4 the control block. The grid's y counts
    /// `tr` rows (QGEMM_ROWS or half).
    pub fn qgemm(self: *Kernels, ty: GgmlType, k: usize, n: usize, act: Act, hc: usize, low: usize, half_out: bool, per: usize, tr: usize) !Launch {
        std.debug.assert(k % 64 == 0 and @intFromEnum(act) <= @intFromEnum(Act.swiglu));
        const p = try self.get("qgemm", &.{
            .{ .name = "TY", .value = @backingInt(ty) },   .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },        .{ .name = "TR", .value = @intCast(tr) },
            .{ .name = "NK", .value = MOE_SIMD_STEP },     .{ .name = "HC", .value = @intCast(hc) },
            .{ .name = "LOW", .value = @intCast(low) },    .{ .name = "ACT", .value = @intFromEnum(act) },
            .{ .name = "HOUT", .value = @intFromBool(half_out) }, .{ .name = "PER", .value = @intCast(per) },
        });
        return .{ .pipeline = p, .groups = .{ (n + 63) / 64, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    /// How a lane holds its elements of a matrix multiply's result (kernels/model.h `RUN`): in fours on the matrix
    /// units of an M5, in twos where simdgroup matrices multiply.
    pub fn run(self: *const Kernels) Macro {
        return .{ .name = "RUN", .value = if (self.dev.matrixUnits()) 4 else 2 };
    }

    /// An MoE bank over a chunk's pairs sorted by expert (kernels/moe_gather.metal): `n` outputs
    /// an expert. Buffers: 0 x, 1 the bank, 2 out, 3 the gate rows (`.swiglu`) or, `pair`, the up bank, 4 the picks,
    /// 5 the order, 6 the runs. The grid's y counts tiles of `tile` rows (one of the MOE_*_TILE_ROWS).
    pub fn moeGather(self: *Kernels, ty: GgmlType, k: usize, n: usize, experts: usize, act: Act, pair: bool, tile: usize, xt: usize) !Launch {
        std.debug.assert(k % 64 == 0 and n % 64 == 0);
        const cols: usize = if (pair) 32 else 64;
        if (intMma(ty)) {
            // x is `quantX`'s records: a token's, of which each of `xt` pairs reads one, or (0) a sorted pair's own.
            const p = try self.get("moe_mma", &.{
                .{ .name = "TY", .value = @backingInt(ty) },    .{ .name = "K", .value = @intCast(k) },
                .{ .name = "N", .value = @intCast(n) },         .{ .name = "EXPERTS", .value = @intCast(experts) },
                .{ .name = "ACT", .value = @intFromEnum(act) }, .{ .name = "PAIR", .value = @intFromBool(pair) },
                .{ .name = "TR", .value = @intCast(tile) },     .{ .name = "XT", .value = @intCast(xt) },
            });
            return .{ .pipeline = p, .groups = .{ n / cols, 1, 1 }, .group = .{ 128, 1, 1 } };
        }
        const shape: Macro = if (tile <= MOE_SIMD_TILE_ROWS) .{ .name = "NK", .value = MOE_SIMD_STEP } else self.run();
        const p = try self.get("moe_gather", &.{
            .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(k) },
            .{ .name = "N", .value = @intCast(n) },      .{ .name = "EXPERTS", .value = @intCast(experts) },
            .{ .name = "ACT", .value = @intFromEnum(act) }, .{ .name = "PAIR", .value = @intFromBool(pair) },
            .{ .name = "TR", .value = @intCast(tile) },  shape,
        });
        return .{ .pipeline = p, .groups = .{ n / cols, 1, 1 }, .group = .{ 128, 1, 1 } };
    }

    fn dequantThreads(ty: GgmlType, n: usize) usize {
        // kernels/cuda/dequant.cu has the one layout: a thread a decode unit.
        if (metal.is_cuda) return n / (if (ty.isQuantized()) ty.unitElems() else 4);
        return switch (ty) {
            .q8_0 => n / 4,
            .q4_k, .q5_k, .q6_k, .iq4_xs => n / 8,
            else => n / (if (ty.isQuantized()) ty.unitElems() else 4),
        };
    }

    /// The `n` weights at w as halfs, for `gemm`: buffers w, out.
    pub fn dequantHalf(self: *Kernels, ty: GgmlType, n: usize) !Launch {
        const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
        std.debug.assert(n % unit == 0);
        const threads = dequantThreads(ty, n);
        const coal = ty == .q8_0 or ty == .q4_k or ty == .q5_k or ty == .q6_k or ty == .iq4_xs;
        const tg: usize = if (coal or self.dev.matrixUnits() or !self.dev.dynamicCaching()) 256 else 1024;
        const p = try self.get("dequant", &.{ .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(n) }, .{ .name = "HALF", .value = 1 }, .{ .name = "STAGE", .value = 1 } });
        return .{ .pipeline = p, .groups = .{ (threads + tg - 1) / tg, 1, 1 }, .group = .{ tg, 1, 1 } };
    }

    /// The `n` weights at w as f32: buffers w, out.
    pub fn dequant(self: *Kernels, ty: GgmlType, n: usize) !Launch {
        const unit: usize = if (ty.isQuantized()) ty.unitElems() else 4;
        std.debug.assert(n % unit == 0);
        const threads = dequantThreads(ty, n);
        const p = try self.get("dequant", &.{ .{ .name = "TY", .value = @backingInt(ty) }, .{ .name = "K", .value = @intCast(n) } });
        return .{ .pipeline = p, .groups = .{ (threads + 63) / 64, 1, 1 }, .group = .{ 64, 1, 1 } };
    }

    /// The pipeline of function `file`'s stem in `file`.metal under `macros`, compiled on first use. Thread-safe.
    pub fn get(self: *Kernels, comptime file: []const u8, macros: []const Macro) !metal.Pipeline {
        var kbuf: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&kbuf);
        try w.writeAll(file);
        for (macros) |m| try w.print("|{s}={d}", .{ m.name, m.value });
        const key = w.buffered();

        self.lock.lock();
        if (self.pipelines.get(key)) |p| {
            self.lock.unlock();
            return p;
        }
        const src = self.source(if (metal.is_cuda) "cuda/" ++ file ++ ".cu" else file ++ ".metal") catch |e| {
            self.lock.unlock();
            return e;
        };
        self.lock.unlock();

        const pool = metal.Pool.open();
        defer pool.close();
        var diag: []const u8 = "";
        const lib = self.dev.library(src, macros, &diag) catch |e| {
            std.debug.print("kernel {s}: {s}\n", .{ key, diag });
            return e;
        };
        defer metal.release(lib);
        const p = try self.dev.pipeline(lib, file);

        self.lock.lock();
        defer self.lock.unlock();
        const gop = try self.pipelines.getOrPut(self.gpa, key);
        if (!gop.found_existing) {
            gop.key_ptr.* = try self.gpa.dupe(u8, key);
            gop.value_ptr.* = p;
        }
        return gop.value_ptr.*;
    }
};
