/*
 * bb.c  --  Backtracking and Branch & Bound: state-space trees and bounding function
 *
 * Build : gcc -O2 -o bb bb.c
 * Run   : ./bb
 *
 * Main problem : 0/1 Knapsack (maximise value, total weight <= W)
 *   * Brute force      : the complete state-space tree, 2^(n+1)-1 nodes
 *   * Backtracking     : depth-first, prune a node only when it is INFEASIBLE (weight > W)
 *   * Branch and Bound : best-first, prune when the BOUNDING FUNCTION says the node
 *                        cannot beat the best solution found so far
 * Second problem: N-Queens, solved by backtracking (prune a node when a queen is attacked).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 32
#define MAXNODES 4000000

/* ------------------------------------------------------------ knapsack data */
typedef struct { int w, v; } Item;
static Item it[MAXN];
static int n, W;

static int by_ratio(const void *a, const void *b) {       /* sort by v/w, high first */
    const Item *x = a, *y = b;
    long l = (long)x->v * y->w, r = (long)y->v * x->w;
    if (l != r) return (l < r) - (l > r);
    if (x->w != y->w) return x->w - y->w;                 /* tie-break: smaller weight first */
    return x->v - y->v;
}

/* Bounding function: value so far + greedy fill of the remaining capacity, where the
 * first item that does not fit is taken FRACTIONALLY. This relaxation is never smaller
 * than the best real completion, so it is a valid upper bound.                       */
static double bound(int level, int w, int v) {
    double ub = v;
    int cap = W - w;
    for (int i = level; i < n; i++) {
        if (it[i].w <= cap) { cap -= it[i].w; ub += it[i].v; }
        else { ub += (double)it[i].v * cap / it[i].w; break; }
    }
    return ub;
}

/* ------------------------------------------------------------ 1. brute force */
static long brute_nodes;
static int brute_best;
static void brute(int level, int w, int v) {
    brute_nodes++;
    if (level == n) { if (w <= W && v > brute_best) brute_best = v; return; }
    brute(level + 1, w + it[level].w, v + it[level].v);   /* include */
    brute(level + 1, w, v);                               /* exclude */
}

/* ------------------------------------------------------------ 2. backtracking */
static long bt_nodes;
static int bt_best, bt_sel[MAXN], bt_cur[MAXN];
static int bt_trace;                                      /* 1 = print the tree */
static int bt_id;

static void bt(int level, int w, int v, int parent, const char *how) {
    int id = bt_id++;
    bt_nodes++;
    if (w > W) {                                          /* infeasible: reject */
        if (bt_trace) printf("  #%-2d parent #%-2d level %d  %-8s w=%-2d v=%-3d  INFEASIBLE (w > W)\n",
                             id, parent, level, how, w, v);
        return;
    }
    if (v > bt_best) { bt_best = v; memcpy(bt_sel, bt_cur, sizeof(bt_cur)); }
    if (bt_trace) printf("  #%-2d parent #%-2d level %d  %-8s w=%-2d v=%-3d  %s\n",
                         id, parent, level, how, w, v, level == n ? "leaf" : "expand");
    if (level == n) return;
    bt_cur[level] = 1; bt(level + 1, w + it[level].w, v + it[level].v, id, "include");
    bt_cur[level] = 0; bt(level + 1, w, v, id, "exclude");
}

/* ------------------------------------------------------------ 3. branch and bound */
typedef struct { int level, w, v, id; double ub; unsigned sel; } Node;
static Node *live;
static long bb_nodes;
static int bb_best; static unsigned bb_sel;

static void branch_and_bound(int trace) {
    int cnt = 0, id = 0;
    bb_nodes = 0; bb_best = 0; bb_sel = 0;
    Node root = {0, 0, 0, id++, bound(0, 0, 0), 0};
    bb_nodes++;
    live[cnt++] = root;
    if (trace) printf("  #%-2d root                     w=0  v=0   ub=%.1f  expand\n", root.id, root.ub);
    while (cnt > 0) {
        int b = 0;                                        /* best-first: largest bound */
        for (int i = 1; i < cnt; i++) if (live[i].ub > live[b].ub) b = i;
        Node cur = live[b]; live[b] = live[--cnt];
        if (cur.ub <= bb_best) {                          /* cannot beat the incumbent */
            if (trace) printf("      (node #%d popped, ub=%.1f <= best=%d -> pruned)\n", cur.id, cur.ub, bb_best);
            continue;
        }
        if (cur.level == n) continue;
        for (int take = 1; take >= 0; take--) {           /* include first, then exclude */
            Node c = cur;
            c.level = cur.level + 1; c.id = id++;
            if (take) { c.w += it[cur.level].w; c.v += it[cur.level].v; c.sel |= 1u << cur.level; }
            bb_nodes++;
            if (c.w > W) {
                if (trace) printf("  #%-2d parent #%-2d level %d  %-8s w=%-2d v=%-3d  INFEASIBLE (w > W)\n",
                                  c.id, cur.id, c.level, take ? "include" : "exclude", c.w, c.v);
                continue;
            }
            if (c.v > bb_best) { bb_best = c.v; bb_sel = c.sel; }
            c.ub = bound(c.level, c.w, c.v);
            if (c.level < n && c.ub <= bb_best) {
                if (trace) printf("  #%-2d parent #%-2d level %d  %-8s w=%-2d v=%-3d  ub=%-5.1f PRUNED (ub <= best=%d)\n",
                                  c.id, cur.id, c.level, take ? "include" : "exclude", c.w, c.v, c.ub, bb_best);
                continue;
            }
            if (trace) printf("  #%-2d parent #%-2d level %d  %-8s w=%-2d v=%-3d  ub=%-5.1f %s\n",
                              c.id, cur.id, c.level, take ? "include" : "exclude", c.w, c.v, c.ub,
                              c.level == n ? "leaf" : "expand");
            if (c.level < n) live[cnt++] = c;
        }
    }
}

/* ------------------------------------------------------------ random instances */
static unsigned long seed;
static int rnd(int lo, int hi) {                          /* simple reproducible LCG */
    seed = (seed * 1103515245UL + 12345UL) & 0x7fffffffUL;
    return lo + (int)((seed >> 16) % (unsigned long)(hi - lo + 1));
}
static void make_instance(int size, unsigned long s) {
    seed = s; n = size;
    int total = 0;
    for (int i = 0; i < n; i++) { it[i].w = rnd(10, 60); it[i].v = it[i].w + rnd(1, 20); total += it[i].w; }
    W = total / 2;
    qsort(it, n, sizeof(Item), by_ratio);
}

/* ------------------------------------------------------------ N-Queens */
static int q[16], nq, q_solutions;
static long q_nodes;
static int q_trace, q_steps;
static int safe(int r, int c) {
    for (int i = 0; i < r; i++)
        if (q[i] == c || abs(q[i] - c) == r - i) return 0;
    return 1;
}
static void queens(int r, int first_only) {
    if (r == nq) {
        q_solutions++;
        if (q_trace && q_solutions == 1) {
            printf("  first solution: columns =");
            for (int i = 0; i < nq; i++) printf(" %d", q[i] + 1);
            printf("\n");
        }
        return;
    }
    for (int c = 0; c < nq; c++) {
        if (q_trace && q_solutions == 0) {
            q_steps++;
            printf("  try row %d col %d : %s\n", r + 1, c + 1, safe(r, c) ? "place" : "attacked -> prune");
        }
        if (!safe(r, c)) continue;
        q[r] = c; q_nodes++;
        queens(r + 1, first_only);
        if (first_only && q_solutions) return;
    }
}

int main(void) {
    live = malloc(sizeof(Node) * MAXNODES);

    printf("=== Part 1: 0/1 knapsack instance (items sorted by value/weight) ===\n");
    n = 4; W = 10;
    int w0[] = {4, 7, 5, 3}, v0[] = {40, 42, 25, 12};
    for (int i = 0; i < n; i++) { it[i].w = w0[i]; it[i].v = v0[i]; }
    printf("  capacity W = %d\n  item  weight  value  ratio\n", W);
    for (int i = 0; i < n; i++) printf("  %d     %-6d  %-5d  %.2f\n", i + 1, it[i].w, it[i].v, (double)it[i].v / it[i].w);
    printf("  bounding function at the root: ub = %.2f\n", bound(0, 0, 0));
    brute_nodes = 0; brute_best = 0; brute(0, 0, 0);
    printf("  complete state-space tree: %ld nodes (2^(n+1)-1), best value = %d\n", brute_nodes, brute_best);

    printf("\n=== Part 2: Backtracking (prune only infeasible nodes) ===\n");
    bt_nodes = 0; bt_best = 0; bt_trace = 1; bt_id = 0; memset(bt_cur, 0, sizeof(bt_cur));
    bt(0, 0, 0, -1, "root");
    printf("  nodes generated = %ld, best value = %d, items =", bt_nodes, bt_best);
    for (int i = 0; i < n; i++) if (bt_sel[i]) printf(" %d", i + 1);
    printf("\n");

    printf("\n=== Part 3: Branch and Bound (best-first, bounding function) ===\n");
    branch_and_bound(1);
    printf("  nodes generated = %ld, best value = %d, items =", bb_nodes, bb_best);
    for (int i = 0; i < n; i++) if (bb_sel >> i & 1) printf(" %d", i + 1);
    printf("\n");

    printf("\n=== Part 4: Growth of the search (random instances, same optimum checked) ===\n");
    printf("  %3s %12s %14s %14s %10s %s\n", "n", "full tree", "backtracking", "branch&bound", "optimum", "agree");
    for (int size = 8; size <= 20; size += 2) {
        make_instance(size, 2026UL + size);
        brute_nodes = 0; brute_best = 0; brute(0, 0, 0);
        bt_nodes = 0; bt_best = 0; bt_trace = 0; bt_id = 0; memset(bt_cur, 0, sizeof(bt_cur));
        bt(0, 0, 0, -1, "root");
        branch_and_bound(0);
        printf("  %3d %12ld %14ld %14ld %10d %s\n", size, brute_nodes, bt_nodes, bb_nodes, bb_best,
               (brute_best == bt_best && bt_best == bb_best) ? "yes" : "NO");
    }

    printf("\n=== Part 5: N-Queens by backtracking ===\n");
    nq = 4; q_trace = 1; q_solutions = 0; q_nodes = 0;
    printf("  4-queens, search stops at the first solution:\n");
    queens(0, 1);
    printf("\n  %2s %12s %14s %10s\n", "n", "solutions", "valid nodes", "naive tree");
    q_trace = 0;
    for (nq = 4; nq <= 8; nq++) {
        q_solutions = 0; q_nodes = 0;
        queens(0, 0);
        double naive = 0, p = 1;
        for (int d = 0; d <= nq; d++) { naive += p; p *= nq; }
        printf("  %2d %12d %14ld %10.0f\n", nq, q_solutions, q_nodes + 1, naive);
    }
    free(live);
    return 0;
}
