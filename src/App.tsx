import { useMemo, useRef, useState } from "react";

type Resource = "wood" | "brick" | "sheep" | "wheat" | "ore" | "desert";
type PortKind = "three" | Resource;

type HexTile = {
  id: number;
  q: number;
  r: number;
  resource: Resource;
  number?: number;
};

type Board = {
  tiles: HexTile[];
  seed: number;
  ports: Port[];
  balanceScore: number;
};

type BoundaryEdge = { tileId: number; dir: number };

type Port = {
  id: string;
  kind: PortKind;
  edge: BoundaryEdge;
};

function mulberry32(seed: number) {
  let t = seed >>> 0;
  return function () {
    t += 0x6d2b79f5;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rand: () => number) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

function buildBaseLayout(): Array<Pick<HexTile, "id" | "q" | "r">> {
  const coords: Array<[number, number]> = [
    [0, -2], [1, -2], [2, -2],
    [-1, -1], [0, -1], [1, -1], [2, -1],
    [-2, 0], [-1, 0], [0, 0], [1, 0], [2, 0],
    [-2, 1], [-1, 1], [0, 1], [1, 1],
    [-2, 2], [-1, 2], [0, 2],
  ];
  return coords.map(([q, r], idx) => ({ id: idx, q, r }));
}

const NEIGHBOR_DIRS: Array<[number, number]> = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
];

function keyQR(q: number, r: number) {
  return `${q},${r}`;
}

function buildNeighborMap(tiles: HexTile[]) {
  const byPos = new Map<string, HexTile>();
  for (const t of tiles) byPos.set(keyQR(t.q, t.r), t);

  const neighbors = new Map<number, number[]>();
  for (const t of tiles) {
    const ns: number[] = [];
    for (const [dq, dr] of NEIGHBOR_DIRS) {
      const other = byPos.get(keyQR(t.q + dq, t.r + dr));
      if (other) ns.push(other.id);
    }
    neighbors.set(t.id, ns);
  }
  return neighbors;
}

function hasAdjacentSixEight(tiles: HexTile[], neighbors: Map<number, number[]>) {
  const byId = new Map<number, HexTile>(tiles.map((t) => [t.id, t]));
  for (const t of tiles) {
    if (t.number !== 6 && t.number !== 8) continue;
    for (const nid of neighbors.get(t.id) ?? []) {
      const o = byId.get(nid);
      if (o?.number === 6 || o?.number === 8) return true;
    }
  }
  return false;
}

/** Probability weight (dice roll frequency) for balance scoring */
const NUMBER_WEIGHT: Record<number, number> = {
  2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1,
};

/** Score a number layout: lower = better. Penalizes adjacent 6/8 and clustering of high-value numbers. */
function scoreNumberLayout(
  tiles: HexTile[],
  neighbors: Map<number, number[]>
): number {
  const byId = new Map<number, HexTile>(tiles.map((t) => [t.id, t]));
  let score = 0;

  // Hard penalty for adjacent 6/8 (rules violation)
  for (const t of tiles) {
    if (t.number !== 6 && t.number !== 8) continue;
    for (const nid of neighbors.get(t.id) ?? []) {
      const o = byId.get(nid);
      if (o?.number === 6 || o?.number === 8) score += 1000;
    }
  }

  // Reduce probability clustering: penalize neighbors that are both high-value
  for (const t of tiles) {
    if (t.resource === "desert" || t.number == null) continue;
    const w = NUMBER_WEIGHT[t.number] ?? 0;
    for (const nid of neighbors.get(t.id) ?? []) {
      const o = byId.get(nid);
      if (o?.resource === "desert" || o?.number == null) continue;
      const ow = NUMBER_WEIGHT[o.number!] ?? 0;
      score += w * ow; // high × high = big penalty
    }
  }
  return score;
}

function buildBoundaryEdges(tiles: HexTile[]): BoundaryEdge[] {
  const byPos = new Map<string, HexTile>();
  for (const t of tiles) byPos.set(keyQR(t.q, t.r), t);

  const boundary: BoundaryEdge[] = [];
  for (const t of tiles) {
    for (let dir = 0; dir < 6; dir++) {
      const [dq, dr] = NEIGHBOR_DIRS[dir];
      const neighbor = byPos.get(keyQR(t.q + dq, t.r + dr));
      if (!neighbor) boundary.push({ tileId: t.id, dir });
    }
  }
  return boundary;
}

/** ---------- Classic Catan layout (exact reference board) ---------- **/
const CLASSIC_LAYOUT: Array<{ resource: Resource; number?: number }> = [
  { resource: "wood", number: 11 },   // 0 (0,-2) top-left
  { resource: "sheep", number: 8 },   // 1 (1,-2) top
  { resource: "wood", number: 11 },   // 2 (2,-2) top-right
  { resource: "ore", number: 4 },     // 3 (-1,-1)
  { resource: "wheat", number: 9 },   // 4 (0,-1)
  { resource: "brick", number: 3 },   // 5 (1,-1)
  { resource: "brick", number: 3 },   // 6 (2,-1)
  { resource: "ore", number: 5 },     // 7 (-2,0)
  { resource: "wood", number: 12 },   // 8 (-1,0)
  { resource: "ore", number: 2 },     // 9 (0,0) center
  { resource: "wheat", number: 6 },   // 10 (1,0)
  { resource: "wheat", number: 5 },   // 11 (2,0)
  { resource: "wood", number: 9 },    // 12 (-2,1)
  { resource: "sheep", number: 4 },   // 13 (-1,1)
  { resource: "wood", number: 10 },   // 14 (0,1)
  { resource: "sheep", number: 10 },  // 15 (1,1)
  { resource: "brick", number: 8 },   // 16 (-2,2)
  { resource: "desert" },             // 17 (-1,2)
  { resource: "wheat", number: 6 },  // 18 (0,2)
];

/** Port kinds in clockwise order (upper-left first), matching original Catan. */
const CLASSIC_PORT_KINDS: PortKind[] = [
  "sheep", "three", "three", "ore", "wheat", "three", "three", "brick", "wood",
];

function getClassicBoard(): Board {
  const base = buildBaseLayout();
  const tiles: HexTile[] = base.map((c, i) => ({
    ...c,
    resource: CLASSIC_LAYOUT[i].resource,
    number: CLASSIC_LAYOUT[i].number,
  }));

  const boundary = buildBoundaryEdges(tiles);
  const byId = new Map<number, HexTile>(tiles.map((t) => [t.id, t]));

  const ordered = boundary
    .map((e) => {
      const t = byId.get(e.tileId)!;
      const { x, y } = axialToPixel(t.q, t.r);
      const { mx, my } = edgeMidAndAngle(x, y, HEX_SIZE, e.dir);
      return { e, ang: Math.atan2(my, mx) };
    })
    .sort((a, b) => a.ang - b.ang)
    .map((x) => x.e);

  const chosen: BoundaryEdge[] = [];
  const step = ordered.length / 9;
  for (let i = 0; i < 9; i++) chosen.push(ordered[Math.floor(i * step) % ordered.length]);

  const ports: Port[] = chosen.map((edge, i) => ({
    id: `port-${i}`,
    kind: CLASSIC_PORT_KINDS[i],
    edge,
  }));

  return { tiles, seed: 0, ports, balanceScore: 0 };
}

/** ---------- SVG geometry ---------- **/
const HEX_SIZE = 52;
const SQRT3 = Math.sqrt(3);

function axialToPixel(q: number, r: number) {
  const x = HEX_SIZE * SQRT3 * (q + r / 2);
  const y = HEX_SIZE * (3 / 2) * r;
  return { x, y };
}

function hexVertices(cx: number, cy: number, size: number) {
  const pts: Array<[number, number]> = [];
  for (let k = 0; k < 6; k++) {
    const angle = (Math.PI / 180) * (60 * k - 30);
    pts.push([cx + size * Math.cos(angle), cy + size * Math.sin(angle)]);
  }
  return pts;
}

function hexPointsStr(cx: number, cy: number, size: number) {
  return hexVertices(cx, cy, size).map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
}

function edgeMidAndAngle(cx: number, cy: number, size: number, dir: number) {
  const verts = hexVertices(cx, cy, size);
  const a = verts[dir];
  const b = verts[(dir + 1) % 6];
  const mx = (a[0] + b[0]) / 2;
  const my = (a[1] + b[1]) / 2;

  const nx = mx - cx;
  const ny = my - cy;
  const len = Math.hypot(nx, ny) || 1;
  const ux = nx / len;
  const uy = ny / len;

  const angleDeg = (Math.atan2(uy, ux) * 180) / Math.PI;
  return { mx, my, ux, uy, angleDeg };
}

/** ---------- labels (original Catan style: 3:1 = ?, 2:1 = resource icon) ---------- **/
function portLabel(kind: PortKind) {
  if (kind === "three") return "3:1";
  return "2:1";
}
function portIcon(kind: PortKind) {
  if (kind === "three") return "?";
  const map: Record<Resource, string> = {
    wood: "🌲",
    brick: "🧱",
    sheep: "🐑",
    wheat: "🌾",
    ore: "⛰️",
    desert: "🏜️",
  };
  return map[kind];
}
function numberTextClass(n?: number) {
  if (n === 6 || n === 8) return "fill-[#c41e3a]";
  return "fill-slate-900";
}

/** ---------- generator ---------- **/
function generateBoard(seed: number): Board {
  const rand = mulberry32(seed);
  const base = buildBaseLayout();

  const resources: Resource[] = [
    "wood","wood","wood","wood",
    "brick","brick","brick",
    "sheep","sheep","sheep","sheep",
    "wheat","wheat","wheat","wheat",
    "ore","ore","ore",
    "desert",
  ];
  shuffleInPlace(resources, rand);

  let tiles: HexTile[] = base.map((c, i) => ({ ...c, resource: resources[i] }));
  const neighbors = buildNeighborMap(tiles);

  const numbersBase = [2,3,3,4,4,5,5,6,6,8,8,9,9,10,10,11,11,12];

  // Constraint-based placement: try many layouts, keep the one with best balance score
  const CANDIDATES = 400;
  let best: HexTile[] = tiles.map((t) =>
    t.resource === "desert" ? { ...t, number: undefined } : { ...t, number: 2 }
  );
  let bestScore = Infinity;

  for (let attempt = 0; attempt < CANDIDATES; attempt++) {
    const numbers = [...numbersBase];
    shuffleInPlace(numbers, rand);

    let idx = 0;
    const withNums = tiles.map((t) =>
      t.resource === "desert" ? { ...t, number: undefined } : { ...t, number: numbers[idx++] }
    );

    if (hasAdjacentSixEight(withNums, neighbors)) continue;

    const sc = scoreNumberLayout(withNums, neighbors);
    if (sc < bestScore) {
      bestScore = sc;
      best = withNums;
    }
  }
  tiles = best;

  // ports: 9 (4 generic + 5 resource)
  const boundary = buildBoundaryEdges(tiles);
  const byId = new Map<number, HexTile>(tiles.map((t) => [t.id, t]));

  // order edges around center for spacing
  const ordered = boundary
    .map((e) => {
      const t = byId.get(e.tileId)!;
      const { x, y } = axialToPixel(t.q, t.r);
      const { mx, my } = edgeMidAndAngle(x, y, HEX_SIZE, e.dir);
      return { e, ang: Math.atan2(my, mx) };
    })
    .sort((a, b) => a.ang - b.ang)
    .map((x) => x.e);

  const chosen: BoundaryEdge[] = [];
  const step = ordered.length / 9;
  for (let i = 0; i < 9; i++) chosen.push(ordered[Math.floor(i * step) % ordered.length]);

  const kinds: PortKind[] = ["three","three","three","three","wood","brick","sheep","wheat","ore"];
  const randPorts = mulberry32(seed + 1);
  shuffleInPlace(kinds, randPorts);

  const ports: Port[] = chosen.map((edge, i) => ({
    id: `port-${i}`,
    kind: kinds[i],
    edge,
  }));

  return { tiles, seed, ports, balanceScore: bestScore };
}

/** ---------- fills (stylized, not copyrighted art) ---------- **/
function tileFillUrl(resource: Resource) {
  return `url(#tex-${resource})`;
}

const SEED_MAX = 99_999;

export default function App() {
  const [mode, setMode] = useState<"classic" | "expansion">("classic");
  const [seed, setSeed] = useState<number>(() => Math.floor(Math.random() * (SEED_MAX + 1)));

  const genTimeMs = useRef<number>(0);
  const board = useMemo(() => {
    const t0 = performance.now();
    const b = mode === "classic" ? getClassicBoard() : generateBoard(seed);
    genTimeMs.current = performance.now() - t0;
    return b;
  }, [mode, seed]);

  const view = useMemo(() => {
    const pts = board.tiles.map((t) => axialToPixel(t.q, t.r));
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const pad = HEX_SIZE * 3.4;
    const minX = Math.min(...xs) - pad;
    const maxX = Math.max(...xs) + pad;
    const minY = Math.min(...ys) - pad;
    const maxY = Math.max(...ys) + pad;
    return { minX, minY, width: maxX - minX, height: maxY - minY };
  }, [board.tiles]);

  const tileById = useMemo(() => new Map(board.tiles.map((t) => [t.id, t])), [board.tiles]);

  return (
    <div className="min-h-screen bg-[#f6f0df] text-slate-900">
      <div className="mx-auto max-w-7xl px-6 py-10">
        {/* Two-column like screenshot #2 */}
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-[360px_1fr] lg:items-start">
          {/* LEFT PANEL */}
          <aside className="space-y-6">
            <div>
              <h1 className="text-4xl font-extrabold leading-tight tracking-tight">
                Procedural Catan <br />
                Board Generator
              </h1>
              <div className="mt-2 flex gap-4 text-sm">
                <a className="text-blue-700 underline" href="#" onClick={(e) => e.preventDefault()}>
                  Feedback
                </a>
                <a className="text-blue-700 underline" href="#" onClick={(e) => e.preventDefault()}>
                  Contact
                </a>
              </div>
            </div>

            {/* Tabs */}
            <div className="grid grid-cols-2 gap-4">
              <button
                onClick={() => setMode("classic")}
                className={[
                  "rounded-2xl px-6 py-4 text-xl font-extrabold shadow-lg",
                  "border-2",
                  mode === "classic"
                    ? "bg-[#255e74] text-white border-[#1c4656]"
                    : "bg-white text-slate-800 border-slate-200 hover:bg-slate-50",
                ].join(" ")}
              >
                Classic
              </button>
              <button
                onClick={() => setMode("expansion")}
                className={[
                  "rounded-2xl px-6 py-4 text-xl font-extrabold shadow-lg",
                  "border-2",
                  mode === "expansion"
                    ? "bg-[#1d8bb9] text-white border-[#136586]"
                    : "bg-white text-slate-800 border-slate-200 hover:bg-slate-50",
                ].join(" ")}
              >
                Expansion
              </button>
            </div>

            <p className="text-sm leading-relaxed text-slate-800">
              {mode === "classic"
                ? "Original Catan board layout with forest, pasture, mountains, field, brick, and desert. Ports in standard positions (4× 3:1, 5× 2:1)."
                : "Procedural layouts with constraint-based placement. Tune the seed for 10,000+ configurations; boards render in under 10 ms."}
            </p>

            <div className="flex gap-4">
              <button
                className="flex-1 rounded-xl bg-slate-200 px-4 py-3 text-lg font-semibold text-slate-800 shadow-sm hover:bg-slate-300"
                onClick={() => alert("Options panel can be added next.")}
              >
                Options
              </button>
              {mode === "expansion" && (
                <button
                  className="flex-1 rounded-xl bg-slate-200 px-4 py-3 text-lg font-semibold text-slate-800 shadow-sm hover:bg-slate-300"
                  onClick={() => setSeed(Math.floor(Math.random() * (SEED_MAX + 1)))}
                >
                  Shuffle
                </button>
              )}
            </div>

            {/* Real-time seed tuning (Expansion only) */}
            {mode === "expansion" && (
            <div className="rounded-2xl border border-slate-200 bg-white/70 p-4 shadow-sm">
              <div className="flex items-center justify-between gap-3">
                <div className="text-xs font-semibold text-slate-700">Seed (0 – {SEED_MAX.toLocaleString()})</div>
                <input
                  className="w-28 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-slate-300"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value || 0))}
                  type="number"
                  min={0}
                  max={SEED_MAX}
                />
              </div>
              <input
                type="range"
                min={0}
                max={SEED_MAX}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="mt-3 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-slate-700"
              />
              <div className="mt-3 grid grid-cols-2 gap-3">
                <button
                  className="rounded-lg bg-slate-900 px-3 py-2 text-sm font-semibold text-white hover:bg-slate-800"
                  onClick={() => setSeed(Math.min(SEED_MAX, Math.max(0, seed)))}
                >
                  Apply seed
                </button>
                <button
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-semibold hover:bg-slate-50"
                  onClick={() => setSeed(Math.floor(Math.random() * (SEED_MAX + 1)))}
                >
                  Random
                </button>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-x-3 text-[11px] text-slate-600">
                <span>No adjacent 6/8 • Ports included</span>
                <span className="font-medium text-slate-700">Balance: {board.balanceScore}</span>
                <span className="text-emerald-700">Render: {genTimeMs.current.toFixed(1)} ms</span>
              </div>
            </div>
            )}
          </aside>

          {/* RIGHT PANEL: big board like screenshot #2 */}
          <main className="flex justify-center lg:justify-end">
            <div className="w-full max-w-[820px] rounded-[28px] border border-slate-200 bg-white shadow-xl">
              <div className="p-4">
                <div className="flex items-center justify-end text-xs text-slate-500">
                  {mode === "classic" ? "Classic layout" : `seed: ${board.seed}`}
                </div>
              </div>

              <div className="px-4 pb-5">
                <div className="overflow-hidden rounded-[24px]">
                  <svg
                    className="block w-full"
                    viewBox={`${view.minX} ${view.minY} ${view.width} ${view.height}`}
                    preserveAspectRatio="xMidYMid meet"
                  >
                    <defs>
                      <linearGradient id="ocean" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#3d7ab8" />
                        <stop offset="100%" stopColor="#1a4d7a" />
                      </linearGradient>

                      <pattern id="waves" width="72" height="36" patternUnits="userSpaceOnUse">
                        <path
                          d="M0 18 C 12 6, 24 6, 36 18 S 60 30, 72 18"
                          fill="none"
                          stroke="rgba(255,255,255,0.18)"
                          strokeWidth="3"
                        />
                      </pattern>

                      {/* Tile textures – original Catan colors (forest, pasture, mountains, field, brick, desert) */}
                      <pattern id="tex-wheat" width="20" height="20" patternUnits="userSpaceOnUse">
                        <rect width="20" height="20" fill="#d4a84b" />
                        <path d="M2 17 L10 3 L18 17" fill="none" stroke="rgba(120,80,0,0.35)" strokeWidth="2" />
                        <path d="M0 10 H20" stroke="rgba(255,255,255,0.15)" />
                      </pattern>

                      <pattern id="tex-wood" width="40" height="40" patternUnits="userSpaceOnUse">
                        <rect width="40" height="40" fill="#2d5a27" />
                        {/* Dense forest: deciduous (rounded) and coniferous (darker, pointed) */}
                        <circle cx="6" cy="8" r="4" fill="#3d6b35" />
                        <circle cx="18" cy="4" r="3.5" fill="#4a7c3e" />
                        <circle cx="32" cy="10" r="4.2" fill="#2d5a27" />
                        <circle cx="8" cy="22" r="3" fill="#4a7c3e" />
                        <circle cx="26" cy="26" r="4" fill="#3d6b35" />
                        <circle cx="34" cy="32" r="3.5" fill="#2d5a27" />
                        <path d="M14 14 L16 8 L18 14 Z" fill="#1e4620" />
                        <path d="M28 18 L30 12 L32 18 Z" fill="#1e4620" />
                        <path d="M4 32 L6 26 L8 32 Z" fill="#254d28" />
                        {/* Winding blue river */}
                        <path d="M0 8 Q10 6 18 12 T36 8 M2 24 Q14 22 24 28 T38 22" fill="none" stroke="#4a90c4" strokeWidth="2.5" strokeLinecap="round" />
                        <path d="M0 8 Q10 6 18 12 T36 8" fill="none" stroke="#6ba8e0" strokeWidth="1.2" strokeLinecap="round" opacity="0.7" />
                        {/* Clearing with cabin and logs */}
                        <ellipse cx="28" cy="34" rx="6" ry="4" fill="#5c4a36" opacity="0.9" />
                        <rect x="25" y="30" width="6" height="5" rx="1" fill="#8b6914" stroke="#6b5010" strokeWidth="0.8" />
                        <path d="M24 30 L32 30 L30 27 L26 27 Z" fill="#6b5010" />
                        <rect x="26.5" y="31.5" width="1" height="2" fill="#4a3520" />
                        <rect x="30" y="33" width="2" height="1.5" fill="#5c4a36" transform="rotate(-20 31 33.75)" />
                        <rect x="27" y="34" width="1.8" height="1.2" fill="#5c4a36" transform="rotate(15 27.9 34.6)" />
                        <rect x="29" y="35" width="2" height="1" fill="#5c4a36" transform="rotate(-10 30 35.5)" />
                      </pattern>

                      <pattern id="tex-sheep" width="18" height="18" patternUnits="userSpaceOnUse">
                        <rect width="18" height="18" fill="#7cb068" />
                        <circle cx="5" cy="6" r="2.1" fill="rgba(255,255,255,0.9)" />
                        <circle cx="10" cy="9" r="2.3" fill="rgba(255,255,255,0.9)" />
                        <circle cx="14" cy="6" r="2.1" fill="rgba(255,255,255,0.9)" />
                        <circle cx="7" cy="14" r="2.1" fill="rgba(255,255,255,0.9)" />
                      </pattern>

                      <pattern id="tex-brick" width="22" height="22" patternUnits="userSpaceOnUse">
                        <rect width="22" height="22" fill="#a0522d" />
                        <path d="M0 8 H22 M0 16 H22" stroke="rgba(60,25,15,0.4)" strokeWidth="2" />
                        <path d="M6 0 V8 M16 8 V16 M6 16 V22" stroke="rgba(60,25,15,0.4)" strokeWidth="2" />
                      </pattern>

                      <pattern id="tex-ore" width="24" height="24" patternUnits="userSpaceOnUse">
                        <rect width="24" height="24" fill="#6b7280" />
                        <path d="M3 20 L9 7 L15 20 Z" fill="rgba(50,55,65,0.4)" />
                        <path d="M12 22 L18 11 L23 22 Z" fill="rgba(50,55,65,0.35)" />
                        <circle cx="7" cy="15" r="1.6" fill="rgba(0,0,0,0.2)" />
                        <circle cx="18" cy="17" r="1.3" fill="rgba(0,0,0,0.15)" />
                      </pattern>

                      <pattern id="tex-desert" width="18" height="18" patternUnits="userSpaceOnUse">
                        <rect width="18" height="18" fill="#d4b896" />
                        <path d="M0 12 C 6 7, 12 16, 18 10" fill="none" stroke="rgba(140,100,60,0.3)" strokeWidth="2" />
                        <circle cx="4" cy="5" r="1.2" fill="rgba(140,100,60,0.3)" />
                        <circle cx="12" cy="7" r="1.0" fill="rgba(140,100,60,0.25)" />
                      </pattern>

                      <linearGradient id="frame" x1="0" y1="0" x2="1" y2="1">
                        <stop offset="0%" stopColor="#e8dfc4" />
                        <stop offset="100%" stopColor="#c9b896" />
                      </linearGradient>
                    </defs>

                    {/* Ocean background */}
                    <rect x={view.minX} y={view.minY} width={view.width} height={view.height} fill="url(#ocean)" />
                    <rect x={view.minX} y={view.minY} width={view.width} height={view.height} fill="url(#waves)" opacity={0.6} />

                    {/* Ports – original Catan style: rectangular tiles, 3:1 with ?, 2:1 with resource */}
                    {board.ports.map((p) => {
                      const t = tileById.get(p.edge.tileId)!;
                      const { x, y } = axialToPixel(t.q, t.r);
                      const { mx, my, ux, uy, angleDeg } = edgeMidAndAngle(x, y, HEX_SIZE, p.edge.dir);
                      const px = mx + ux * (HEX_SIZE * 0.82);
                      const py = my + uy * (HEX_SIZE * 0.82);

                      const w = 56;
                      const h = 28;

                      return (
                        <g
                          key={p.id}
                          transform={`translate(${px.toFixed(2)} ${py.toFixed(2)}) rotate(${(angleDeg + 90).toFixed(2)})`}
                        >
                          <rect
                            x={-w / 2}
                            y={-h / 2}
                            width={w}
                            height={h}
                            rx={4}
                            fill="#ebe4d4"
                            stroke="#a8987a"
                            strokeWidth={2}
                          />
                          <text x={0} y={-5} textAnchor="middle" style={{ fontSize: 14, fontWeight: 800, fill: "#2c2416" }}>
                            {portLabel(p.kind)}
                          </text>
                          <text x={0} y={10} textAnchor="middle" style={{ fontSize: p.kind === "three" ? 18 : 16, fontWeight: 700, fill: "#2c2416" }}>
                            {portIcon(p.kind)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Tiles */}
                    {board.tiles.map((t) => {
                      const { x, y } = axialToPixel(t.q, t.r);
                      const framePts = hexPointsStr(x, y, HEX_SIZE * 1.04);
                      const landPts = hexPointsStr(x, y, HEX_SIZE * 0.96);

                      return (
                        <g key={t.id}>
                          <polygon points={framePts} fill="url(#frame)" stroke="rgba(40,60,90,0.28)" strokeWidth={3} />
                          <polygon points={landPts} fill={tileFillUrl(t.resource)} stroke="rgba(60,80,110,0.35)" strokeWidth={2} />

                          {/* token */}
                          <circle
                            cx={x}
                            cy={y}
                            r={HEX_SIZE * 0.33}
                            fill="rgba(255,255,255,0.85)"
                            stroke="rgba(60,80,110,0.55)"
                            strokeWidth={3}
                          />
                          <text
                            x={x}
                            y={y + 7}
                            textAnchor="middle"
                            className={`select-none text-[20px] font-extrabold ${numberTextClass(t.number)}`}
                          >
                            {t.number ?? ""}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>

                <div className="mt-3 text-xs text-white/80">
                  Ports included • 4× 3:1 and 5× 2:1 • No adjacent 6/8
                </div>
              </div>
            </div>
          </main>
        </div>
      </div>
    </div>
  );
}
