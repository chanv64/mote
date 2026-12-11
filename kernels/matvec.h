// The matvec's walk over raw blocks, for every kernel that multiplies activations by a weight: included inside
// the kernel after GG_STAGE. The kernel defines
//   MV_ROWS    activation rows one instance takes at once
//   MV_W       its weight rows (const device uint8_t *)
//   MV_X       its activations (const device float *), rows XS floats apart (default K)
//   MV_ROW(j)  the weight row of the j-th of a simdgroup's RPT rows (default: consecutive)
//   MV_WEIGHT(j)  the weight that row is of (default: MV_W)
//   MV_LANE    the activations are in lane order (kernels/hc.metal LANE): in each block of 32 units, float4 i of
//              unit q at float4 i * 32 + q, so a simdgroup's lanes, each on its own unit, load 512 contiguous bytes
//              instead of 16 bytes from each of 32 cache lines. Rows of a multiple of 32 units.
// and gets `lid`, `mv_first` (the simdgroup's index times RPT) and `sum[RPT][MV_ROWS]`, the dot products.
// Ported from mlx-serve (src/sdk/quant/gguf/metal/kernels/matvec_body.metal, matvec_cols.metal).
//
// A simdgroup's 32 threads run in lockstep, so a loop costs every thread the longest trip count: the RPT rows are
// striped as ONE run of RPT * units items. COLS (32-weight units, a row of at least 32 of them, few activation
// rows) walks a row's units lane-major instead: a lane loads its unit's activations into registers once for all RPT
// rows (1), two activation rows at a time for more of them (3).
// Every walk gives lane l units l, l + 32, ... in order and sums each one's products the same way, so an output
// is the same float whatever walk, RPT or number of activation rows computed it.
#ifndef XS
#define XS K
#endif
#ifndef MV_ROW
#define MV_ROW(j) (mv_first + (j))
#endif
#ifndef MV_WEIGHT
#define MV_WEIGHT(j) mv_w
#endif
#ifndef KSG
#define KSG 1
#endif
#ifdef MV_LANE
#define MV_XAT(row, u, i) ((row) + ((u) & ~31u) * UNIT + 128 * (i) + 4 * ((u) & 31))
#define MV_DOT GgDotLane<MV_ROWS, XS>
#define MV_DOT_AT(u) (mv_x + ((u) & ~31u) * UNIT + 4 * ((u) & 31))
#else
#define MV_XAT(row, u, i) ((row) + (u) * UNIT + 4 * (i))
#define MV_DOT GgDot<float, MV_ROWS, XS>
#define MV_DOT_AT(u) (mv_x + (u) * UNIT)
#endif
const uint lid = thread_index_in_simdgroup;
#if KSG > 1
const uint mv_first = threadgroup_position_in_grid.y;
#else
const uint mv_first = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
#endif
const uint mv_units = K / UNIT;
const device uint8_t *mv_w = MV_W;
const device float *mv_x = MV_X;
float sum[RPT][MV_ROWS] = {{0}};
#if KSG > 1
for (uint u = simdgroup_index_in_threadgroup * threads_per_simdgroup + lid; u < mv_units; u += KSG * threads_per_simdgroup) {
    if (MV_ROW(0) >= N) break;
    MV_DOT o = {MV_DOT_AT(u), {0}};
    DEQ_AT(MV_WEIGHT(0), MV_ROW(0), u / UPB, u % UPB, o);
    for (uint m = 0; m < MV_ROWS; m++) sum[0][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
}
#elif COLS == 1
for (uint u = lid; u < mv_units; u += threads_per_simdgroup) {
    float4 xr[MV_ROWS * (UNIT / 4)];
    for (uint m = 0; m < MV_ROWS; m++) {
        for (uint i = 0; i < UNIT / 4; i++) xr[m * (UNIT / 4) + i] = *(const device float4 *)MV_XAT(mv_x + m * XS, u, i);
    }
    for (uint r = 0; r < RPT; r++) {
        if (MV_ROW(r) >= N) break;
        GgDotRegs<MV_ROWS, UNIT / 4> o = {xr, {0}};
        DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o);
        for (uint m = 0; m < MV_ROWS; m++) sum[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
    }
}
#elif COLS == 3
// A verify step's 4 to 8 activation rows: too many to hold a unit's of every row in registers, and reloading each
// row's for every weight row instead, a lane's 128 bytes from 32 cache lines a load, makes the walk bound by the
// cache rather than memory. A lane holds MV_GROUP rows' activations of its unit for the RPT weight rows, decoding
// each weight unit once a group.
#define MV_GROUP 2
#define MV_GROUP_AT(G, M0) { \
        float4 xr[(G) * (UNIT / 4)]; \
        for (uint m = 0; m < (G); m++) { \
            for (uint i = 0; i < UNIT / 4; i++) xr[m * (UNIT / 4) + i] = *(const device float4 *)MV_XAT(mv_x + ((M0) + m) * XS, u, i); \
        } \
        for (uint r = 0; r < RPT; r++) { \
            if (MV_ROW(r) >= N) break; \
            GgDotRegs<(G), UNIT / 4> o = {xr, {0}}; \
            DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o); \
            for (uint m = 0; m < (G); m++) sum[r][(M0) + m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w; \
        } \
    }
for (uint u = lid; u < mv_units; u += threads_per_simdgroup) {
    for (uint m0 = 0; m0 + MV_GROUP <= MV_ROWS; m0 += MV_GROUP) MV_GROUP_AT(MV_GROUP, m0)
#if MV_ROWS % MV_GROUP
    MV_GROUP_AT(MV_ROWS % MV_GROUP, MV_ROWS - MV_ROWS % MV_GROUP)
#endif
}
#undef MV_GROUP_AT
#undef MV_GROUP
#elif COLS == 2
#ifdef MV_LANE
#error "lane-order activations need rows of a multiple of 32 units"
#endif
{
    const uint half_sg = lid >> 4;
    const uint u = lid & 15;
    float4 xr[UNIT / 4];
    const device float *xm = mv_x + u * UNIT;
    for (uint i = 0; i < UNIT / 4; i++) xr[i] = *(const device float4 *)(xm + 4 * i);
    for (uint r = half_sg; r < RPT; r += 2) {
        if (MV_ROW(r) >= N) break;
        GgDotRegs<1, UNIT / 4> o = {xr, {0}};
        DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o);
        sum[r][0] = o.acc[0].x + o.acc[0].y + o.acc[0].z + o.acc[0].w;
    }
}
#else
for (uint i = lid; i < RPT * mv_units; i += threads_per_simdgroup) {
    const uint r = i / mv_units;
    const uint u = i % mv_units;
    if (MV_ROW(r) >= N) break;
    MV_DOT o = {MV_DOT_AT(u), {0}};
    DEQ_AT(MV_WEIGHT(r), MV_ROW(r), u / UPB, u % UPB, o);
    for (uint m = 0; m < MV_ROWS; m++) sum[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
}
#endif
for (uint r = 0; r < RPT; r++) {
    for (uint m = 0; m < MV_ROWS; m++) sum[r][m] = simd_sum(sum[r][m]);
}
#if KSG > 1
threadgroup float mv_part[KSG][MV_ROWS];
if (lid == 0) {
    for (uint m = 0; m < MV_ROWS; m++) mv_part[simdgroup_index_in_threadgroup][m] = sum[0][m];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup != 0) return;
if (lid == 0) {
    for (uint m = 0; m < MV_ROWS; m++) {
        float tot = 0;
        for (uint s = 0; s < KSG; s++) tot += mv_part[s][m];
        sum[0][m] = tot;
    }
}
#endif
