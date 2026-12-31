import React from 'react';
import { AbsoluteFill, Easing, interpolate, useCurrentFrame, useVideoConfig } from 'remotion';

/**
 * DK FALCON Pitch-Grounded Neon Editorial Design System
 *
 * Strict 3-Color Semantic Palette:
 *  - Focus / Structure: Luminous Lemon-Yellow (#EEFF41 -> #F5FF5C, white-hot core #FFFFEE)
 *  - Movement / Vision / Text: Pure Crisp White (#FFFFFF)
 *  - Threat / Opponent / Blind Spot: Crimson-Red Glow (#FF2E2E -> #FF4433)
 *
 * Zero tolerance: NO vertical spotlight beams, NO diagonally hatched polygons,
 * NO dark-bordered rectangular player pill boxes, NO flat screen-space lines ignoring perspective.
 */

export const DK_COLORS = {
  yellow: '#EEFF41',
  yellowBright: '#F5FF5C',
  yellowHot: '#FFFFEE',
  white: '#FFFFFF',
  red: '#FF2E2E',
  redSoft: '#FF4433',
} as const;

export interface DkGroundDiscSpec {
  id?: string;
  trackId?: number;
  xPct: number;
  yPct: number;
  variant: 'focus' | 'threat' | 'carrier';
  appearAtFrame?: number;
  radiusScale?: number;
  trajectory?: [number, number][];
  visibility?: number[];
}

export interface DkFloatingTagSpec {
  id?: string;
  trackId?: number;
  xPct: number;
  yPct: number;
  label: string;
  variant?: 'player' | 'callout'; // 'player' = pure white + white ▼; 'callout' (+1, 1v1, ?!!) = luminous yellow + yellow ▼
  appearAtFrame?: number;
  endFrame?: number;
  headOffsetPx?: number;
  trajectory?: [number, number][];
  visibility?: number[];
}

export interface DkNeonZoneSpec {
  id?: string;
  /** Ordered outer polygon vertices [xPct, yPct] projected through per-frame 3x3 pitch homography H */
  quadPct: [number, number][];
  /** Subtle internal perspective cell-divider lines [[x1Pct, y1Pct], [x2Pct, y2Pct]] projected through H */
  gridLinesPct?: [[number, number], [number, number]][];
  gridShape?: string;
  label?: string;
  labelPlacement?: 'above' | 'center';
  appearAtFrame?: number;
  cornerRadiusPx?: number;
  isMetricHomographyProjected?: boolean;
}

export interface DkPitchWebLinkSpec {
  id?: string;
  /** Ordered node points [xPct, yPct] linking exact ground disc centers */
  pointsPct: [number, number][];
  variant: 'focus_web' | 'threat_link' | 'sightline';
  dashed?: boolean;
  appearAtFrame?: number;
}

export interface DkTacticalArrowSpec {
  id?: string;
  fromXPct: number;
  fromYPct: number;
  toXPct: number;
  toYPct: number;
  curveLiftPx?: number;
  dashed?: boolean;
  appearAtFrame?: number;
  label?: string;
}

export interface DkVisionRadarSpec {
  id?: string;
  trackId?: number;
  xPct: number;
  yPct: number;
  /** Facing angle in degrees on pitch plane (0 = right +X, 90 = down +Y, 180 = left -X, -90 = up -Y) */
  facingDeg: number;
  fovDeg?: number; // Default 84 deg pure-white FOV wedge
  blindDeg?: number; // Default 116 deg crimson-red blind-spot sector directly behind defender
  radiusPx?: number;
  appearAtFrame?: number;
}

export interface DkFalconSceneSpec {
  discs?: DkGroundDiscSpec[];
  zones?: DkNeonZoneSpec[];
  webs?: DkPitchWebLinkSpec[];
  arrows?: DkTacticalArrowSpec[];
  radars?: DkVisionRadarSpec[];
  tags?: DkFloatingTagSpec[];
}

/**
 * Perspective depth metrics along the wide-broadcast 3D grass plane.
 * Top of pitch (yPct ~ 20%) is smaller & flatter; bottom touchline (yPct ~ 85%) is larger & rounder.
 */
export const perspectiveMetrics = (yPct: number): { depthScale: number; aspectY: number; headOffsetPx: number } => {
  const t = Math.max(0, Math.min(1, (yPct - 18) / 70));
  const depthScale = 0.68 + t * 0.56; // 0.68 -> 1.24
  const aspectY = 0.27 + t * 0.10; // 0.27 -> 0.37 (flat ellipse on grass plane)
  const headOffsetPx = 68 + t * 56; // 68px (far side) -> 124px (near side)
  return { depthScale, aspectY, headOffsetPx };
};

const easeOutCubic = Easing.out(Easing.cubic);

const quadPointAt = (
  p0: [number, number],
  ctrl: [number, number],
  p1: [number, number],
  t: number
): [number, number] => {
  const u = 1 - t;
  return [
    u * u * p0[0] + 2 * u * t * ctrl[0] + t * t * p1[0],
    u * u * p0[1] + 2 * u * t * ctrl[1] + t * t * p1[1],
  ];
};

/**
 * Builds a smooth rounded-corner SVG path for an arbitrary 4-point perspective quadrilateral
 * on the 3D grass plane (top edge naturally foreshortened, ZERO sharp 90-deg boxes, ZERO hatching).
 */
const buildRoundedQuadPath = (pts: [number, number][], cornerRadius: number): { d: string; approxPerimeter: number } => {
  if (pts.length < 3) return { d: '', approxPerimeter: 0 };
  const n = pts.length;
  const segments: string[] = [];
  let perim = 0;

  for (let i = 0; i < n; i++) {
    const prev = pts[(i - 1 + n) % n];
    const curr = pts[i];
    const next = pts[(i + 1) % n];

    const v1x = prev[0] - curr[0];
    const v1y = prev[1] - curr[1];
    const d1 = Math.max(1, Math.hypot(v1x, v1y));
    const v2x = next[0] - curr[0];
    const v2y = next[1] - curr[1];
    const d2 = Math.max(1, Math.hypot(v2x, v2y));

    const r = Math.min(cornerRadius, d1 * 0.34, d2 * 0.34);
    const sx = curr[0] + (v1x / d1) * r;
    const sy = curr[1] + (v1y / d1) * r;
    const ex = curr[0] + (v2x / d2) * r;
    const ey = curr[1] + (v2y / d2) * r;

    if (i === 0) {
      segments.push(`M ${sx.toFixed(1)} ${sy.toFixed(1)}`);
    } else {
      segments.push(`L ${sx.toFixed(1)} ${sy.toFixed(1)}`);
    }
    segments.push(`Q ${curr[0].toFixed(1)} ${curr[1].toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`);
    perim += d1;
  }
  segments.push('Z');
  return { d: segments.join(' '), approxPerimeter: Math.max(120, perim) };
};

/**
 * Computes a perspective-projected circular sector (wedge) on the grass plane around (cx, cy).
 */
const buildEllipticalSectorPath = (
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  startDeg: number,
  endDeg: number,
  steps: number = 22
): string => {
  const pts: string[] = [`M ${cx.toFixed(1)} ${cy.toFixed(1)}`];
  for (let i = 0; i <= steps; i++) {
    const a = ((startDeg + (endDeg - startDeg) * (i / steps)) * Math.PI) / 180;
    const px = cx + Math.cos(a) * rx;
    const py = cy + Math.sin(a) * ry;
    pts.push(`L ${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  pts.push('Z');
  return pts.join(' ');
};

const resolveTrajPct = (
  xPct: number,
  yPct: number,
  trajectory: [number, number][] | undefined,
  frame: number
): [number, number] => {
  if (Array.isArray(trajectory) && trajectory.length > 0) {
    const idx = Math.max(0, Math.min(trajectory.length - 1, Math.round(frame)));
    return [trajectory[idx][0], trajectory[idx][1]];
  }
  return [xPct, yPct];
};

const resolveVis = (visibility: number[] | undefined, frame: number): number => {
  if (Array.isArray(visibility) && visibility.length > 0) {
    const idx = Math.max(0, Math.min(visibility.length - 1, Math.round(frame)));
    return Math.max(0, Math.min(1, Number(visibility[idx] ?? 1)));
  }
  return 1;
};

/**
 * Component A: Perspective Player Ground Disc (`GroundDisc`)
 * Flat ellipse aligned to the 3D grass plane directly under boots.
 */
export const GroundDisc: React.FC<{
  spec: DkGroundDiscSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  absFrame: number;
  uid: string;
}> = ({ spec, relFrame, fps, canvasW, canvasH, absFrame, uid }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0) return null;

  const vis = resolveVis(spec.visibility, absFrame);
  if (vis <= 0.01) return null;

  const [xp, yp] = resolveTrajPct(spec.xPct, spec.yPct, spec.trajectory, absFrame);
  const cx = (xp / 100) * canvasW;
  const cy = (yp / 100) * canvasH;
  const { depthScale, aspectY } = perspectiveMetrics(yp);
  const rScale = spec.radiusScale ?? 1.0;

  // Enter: 0.40s smooth radial wipe + glow bloom
  const enterFrames = Math.max(8, Math.round(fps * 0.42));
  const enterP = interpolate(localF, [0, enterFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  // Idle: subtle slow glow breathing
  const breath = 0.94 + 0.06 * Math.sin((localF / fps) * 3.0);

  const baseRx = 34 * depthScale * rScale * (0.35 + 0.65 * enterP);
  const baseRy = baseRx * aspectY;

  if (spec.variant === 'threat') {
    // Borderless soft feathered crimson-red radial glow pool onto grass
    const poolRx = baseRx * 1.48;
    const poolRy = baseRy * 1.48;
    return (
      <g opacity={enterP * vis * breath}>
        <ellipse
          cx={cx}
          cy={cy}
          rx={poolRx}
          ry={poolRy}
          fill={`url(#dk-threat-grad-${uid})`}
          filter={`url(#dk-glow-red-${uid})`}
        />
        <ellipse
          cx={cx}
          cy={cy}
          rx={baseRx * 0.72}
          ry={baseRy * 0.72}
          fill="rgba(255, 68, 51, 0.36)"
        />
      </g>
    );
  }

  if (spec.variant === 'carrier') {
    // Pure-white radial floor pool
    return (
      <g opacity={enterP * vis * breath}>
        <ellipse
          cx={cx}
          cy={cy}
          rx={baseRx * 1.38}
          ry={baseRy * 1.38}
          fill={`url(#dk-carrier-grad-${uid})`}
          filter={`url(#dk-glow-white-${uid})`}
        />
        <ellipse
          cx={cx}
          cy={cy}
          rx={baseRx * 0.96}
          ry={baseRy * 0.96}
          fill="none"
          stroke={DK_COLORS.white}
          strokeWidth={1.9 * depthScale}
          strokeOpacity={0.92}
        />
      </g>
    );
  }

  // Focus Player: white-hot center -> luminous lemon-yellow light core + crisp thin white outer stroke + yellow spill
  return (
    <g opacity={enterP * vis * breath}>
      <ellipse
        cx={cx}
        cy={cy}
        rx={baseRx * 1.55}
        ry={baseRy * 1.55}
        fill={`url(#dk-focus-spill-${uid})`}
        filter={`url(#dk-glow-yellow-${uid})`}
      />
      <ellipse
        cx={cx}
        cy={cy}
        rx={baseRx}
        ry={baseRy}
        fill={`url(#dk-focus-core-${uid})`}
        stroke={DK_COLORS.white}
        strokeWidth={1.8 * depthScale}
        strokeOpacity={0.95}
      />
    </g>
  );
};

/**
 * Component C: Rounded Glowing Tactical Zone (`NeonZone`)
 * 3D perspective-projected rounded-corner rectangle on the grass — ZERO hatching!
 */
export const NeonZone: React.FC<{
  spec: DkNeonZoneSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  uid: string;
}> = ({ spec, relFrame, fps, canvasW, canvasH, uid }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0 || !spec.quadPct || spec.quadPct.length < 3) return null;

  const ptsPx: [number, number][] = spec.quadPct.map(([xp, yp]) => [(xp / 100) * canvasW, (yp / 100) * canvasH]);
  // V5 True Metric 3D Pitch-Grid Projection: when projected via 3x3 homography H, preserve exact metric vertices!
  // Only apply mild perspective taper for legacy 4-point screen-space fallback quads.
  let perspPts = ptsPx;
  if (!spec.isMetricHomographyProjected && ptsPx.length === 4) {
    const [tl, tr, br, bl] = ptsPx;
    const topW = Math.abs(tr[0] - tl[0]);
    const botW = Math.abs(br[0] - bl[0]);
    if (Math.abs(topW - botW) < 4 && topW > 30) {
      const inset = topW * 0.09;
      perspPts = [
        [tl[0] + inset, tl[1]],
        [tr[0] - inset, tr[1]],
        br,
        bl,
      ];
    }
  }

  const cornerR = spec.cornerRadiusPx ?? (spec.isMetricHomographyProjected ? 10 : 24);
  const { d, approxPerimeter } = buildRoundedQuadPath(perspPts, cornerR);

  // Enter: 0.48s continuous perimeter trace + subtle 8% interior tint + internal perspective grid dividers
  const traceFrames = Math.max(10, Math.round(fps * 0.48));
  const traceP = interpolate(localF, [0, traceFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  const fillP = interpolate(localF, [Math.round(traceFrames * 0.35), traceFrames + 6], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  const gridP = interpolate(localF, [Math.round(traceFrames * 0.45), traceFrames + 10], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  const breath = 0.90 + 0.10 * Math.sin((localF / fps) * 2.6);
  const gridLines = spec.gridLinesPct || [];

  return (
    <g>
      {/* 8% translucent yellow interior tint — zebra mowed grass stripes remain crystal clear underneath */}
      <path d={d} fill="rgba(238, 255, 65, 0.08)" opacity={fillP * breath} />
      {/* Subtle thinner internal cell-divider lines matching the 3D perspective pitch grid */}
      {gridLines.map((seg, gi) => {
        if (!Array.isArray(seg) || seg.length < 2) return null;
        const x1 = (seg[0][0] / 100) * canvasW;
        const y1 = (seg[0][1] / 100) * canvasH;
        const x2 = (seg[1][0] / 100) * canvasW;
        const y2 = (seg[1][1] / 100) * canvasH;
        return (
          <line
            key={`dk-grid-${gi}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={DK_COLORS.yellow}
            strokeWidth={1.25}
            strokeOpacity={0.46 * gridP * breath}
            strokeLinecap="round"
          />
        );
      })}
      {/* Soft outer lemon-yellow neon bloom */}
      <path
        d={d}
        fill="none"
        stroke={DK_COLORS.yellowBright}
        strokeWidth={6.5}
        strokeOpacity={0.34 * breath}
        strokeDasharray={approxPerimeter}
        strokeDashoffset={approxPerimeter * (1 - traceP)}
        strokeLinecap="round"
        strokeLinejoin="round"
        filter={`url(#dk-glow-yellow-${uid})`}
      />
      {/* Crisp luminous neon perimeter */}
      <path
        d={d}
        fill="none"
        stroke={DK_COLORS.yellow}
        strokeWidth={2.4}
        strokeOpacity={0.96}
        strokeDasharray={approxPerimeter}
        strokeDashoffset={approxPerimeter * (1 - traceP)}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </g>
  );
};

/**
 * Component D: Formation Webs & Threat Links (`PitchWeb`)
 * Thin glowing lines linking exact ground disc centers with laser trim-path reveal.
 */
export const PitchWeb: React.FC<{
  spec: DkPitchWebLinkSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  uid: string;
}> = ({ spec, relFrame, fps, canvasW, canvasH, uid }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0 || !spec.pointsPct || spec.pointsPct.length < 2) return null;

  const ptsPx = spec.pointsPct.map(([xp, yp]) => [(xp / 100) * canvasW, (yp / 100) * canvasH]);
  const enterFrames = Math.max(9, Math.round(fps * 0.40));
  const segCount = ptsPx.length - 1;

  const strokeCol =
    spec.variant === 'threat_link'
      ? DK_COLORS.red
      : spec.variant === 'sightline'
      ? DK_COLORS.white
      : DK_COLORS.yellow;
  const glowId =
    spec.variant === 'threat_link'
      ? `dk-glow-red-${uid}`
      : spec.variant === 'sightline'
      ? `dk-glow-white-${uid}`
      : `dk-glow-yellow-${uid}`;

  const isDashed = spec.dashed ?? spec.variant === 'sightline';
  // Idle subtle marching-ants flow on dashed segments
  const dashFlow = isDashed ? -(localF * 1.1) : 0;

  return (
    <g>
      {ptsPx.slice(0, -1).map((p0, idx) => {
        const p1 = ptsPx[idx + 1];
        const segDelay = idx * Math.round(enterFrames * 0.25);
        const segP = interpolate(localF - segDelay, [0, enterFrames], [0, 1], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: easeOutCubic,
        });
        if (segP <= 0.01) return null;

        const ex = p0[0] + (p1[0] - p0[0]) * segP;
        const ey = p0[1] + (p1[1] - p0[1]) * segP;
        const len = Math.max(1, Math.hypot(p1[0] - p0[0], p1[1] - p0[1]));
        const midYPct = (spec.pointsPct[idx][1] + spec.pointsPct[idx + 1][1]) * 0.5;
        const { depthScale } = perspectiveMetrics(midYPct);
        const sw = (spec.variant === 'sightline' ? 1.8 : 2.3) * depthScale;

        return (
          <g key={`web-seg-${idx}`} opacity={0.92}>
            {/* Soft neon bloom underlay */}
            <line
              x1={p0[0]}
              y1={p0[1]}
              x2={ex}
              y2={ey}
              stroke={strokeCol}
              strokeWidth={sw * 2.8}
              strokeOpacity={0.28}
              strokeLinecap="round"
              strokeDasharray={isDashed ? '10 9' : undefined}
              strokeDashoffset={isDashed ? dashFlow : undefined}
              filter={`url(#${glowId})`}
            />
            {/* Crisp laser core */}
            <line
              x1={p0[0]}
              y1={p0[1]}
              x2={ex}
              y2={ey}
              stroke={strokeCol}
              strokeWidth={sw}
              strokeOpacity={spec.variant === 'sightline' ? 0.78 : 0.96}
              strokeLinecap="round"
              strokeDasharray={isDashed ? '10 9' : len}
              strokeDashoffset={isDashed ? dashFlow : 0}
            />
          </g>
        );
      })}
      {/* Tiny bright node pin at each vertex for crisp geometric structure */}
      {spec.variant !== 'sightline' &&
        ptsPx.map((pt, idx) => {
          const nodeP = interpolate(localF - idx * 3, [0, 8], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: easeOutCubic,
          });
          if (nodeP <= 0.01) return null;
          const { depthScale, aspectY } = perspectiveMetrics(spec.pointsPct[idx][1]);
          return (
            <ellipse
              key={`web-node-${idx}`}
              cx={pt[0]}
              cy={pt[1]}
              rx={5.5 * depthScale * nodeP}
              ry={5.5 * depthScale * aspectY * nodeP}
              fill={DK_COLORS.white}
              opacity={0.85 * nodeP}
            />
          );
        })}
    </g>
  );
};

/**
 * Component E: Fading-Tail Movement & Pass Arrow (`TacticalArrow`)
 * Sleek pure-white solid shaft with subtle white glow, fading dotted/dashed origin tail, and sharp compact arrowhead.
 */
export const TacticalArrow: React.FC<{
  spec: DkTacticalArrowSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  uid: string;
}> = ({ spec, relFrame, fps, canvasW, canvasH, uid }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0) return null;

  const p0: [number, number] = [(spec.fromXPct / 100) * canvasW, (spec.fromYPct / 100) * canvasH];
  const p1: [number, number] = [(spec.toXPct / 100) * canvasW, (spec.toYPct / 100) * canvasH];
  const dist = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
  if (dist < 14) return null;

  const lift = spec.curveLiftPx ?? 0;
  const ctrl: [number, number] = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5 - lift];

  // Enter: 0.46s tail-to-tip smooth draw
  const drawFrames = Math.max(10, Math.round(fps * 0.46));
  const drawP = interpolate(localF, [0, drawFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });

  // Sample curve into fading dotted/dashed tail [0..0.38] and crisp solid white shaft [0.36..drawP]
  const tailMaxT = Math.min(drawP, 0.38);
  const tailDots = 7;
  const tailNodes: { pt: [number, number]; alpha: number; r: number }[] = [];
  const dashPhase = ((localF * 0.04) % 1) * (1 / tailDots);

  for (let i = 0; i < tailDots; i++) {
    const t = Math.min(tailMaxT, (i / tailDots) * 0.38 + dashPhase * 0.35);
    if (t > drawP || t <= 0.01) continue;
    const pt = quadPointAt(p0, ctrl, p1, t);
    const fade = Math.max(0.14, Math.min(0.88, t / 0.38));
    tailNodes.push({ pt, alpha: fade, r: 1.8 + fade * 1.4 });
  }

  // Build solid shaft path from tStart=0.34 -> drawP
  const shaftStart = Math.min(drawP, 0.34);
  const shaftSamples = 20;
  const shaftCmds: string[] = [];
  if (drawP > shaftStart + 0.02) {
    for (let i = 0; i <= shaftSamples; i++) {
      const t = shaftStart + (drawP - shaftStart) * (i / shaftSamples);
      const pt = quadPointAt(p0, ctrl, p1, t);
      shaftCmds.push(`${i === 0 ? 'M' : 'L'} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`);
    }
  }
  const shaftD = shaftCmds.join(' ');

  // Compact crisp white arrowhead at exact current tip
  const tipPt = quadPointAt(p0, ctrl, p1, drawP);
  const prevPt = quadPointAt(p0, ctrl, p1, Math.max(0, drawP - 0.04));
  const ang = Math.atan2(tipPt[1] - prevPt[1], tipPt[0] - prevPt[0]);
  const headPop = interpolate(drawP, [0.30, 0.65], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const ahLen = 15 * (0.65 + 0.35 * headPop);
  const ahWid = 6.8 * (0.65 + 0.35 * headPop);
  const backX = tipPt[0] - Math.cos(ang) * ahLen;
  const backY = tipPt[1] - Math.sin(ang) * ahLen;
  const leftX = backX - Math.sin(ang) * ahWid;
  const leftY = backY + Math.cos(ang) * ahWid;
  const rightX = backX + Math.sin(ang) * ahWid;
  const rightY = backY - Math.cos(ang) * ahWid;
  const notchX = tipPt[0] - Math.cos(ang) * (ahLen * 0.72);
  const notchY = tipPt[1] - Math.sin(ang) * (ahLen * 0.72);

  return (
    <g>
      {/* Fading dotted/dashed origin tail */}
      {tailNodes.map((n, idx) => (
        <circle
          key={`arr-tail-${idx}`}
          cx={n.pt[0]}
          cy={n.pt[1]}
          r={n.r}
          fill={DK_COLORS.white}
          opacity={n.alpha * 0.92}
        />
      ))}
      {/* Subtle white glow underlay along shaft */}
      {shaftD && (
        <path
          d={shaftD}
          fill="none"
          stroke={DK_COLORS.white}
          strokeWidth={spec.dashed ? 6.2 : 7.5}
          strokeOpacity={0.28}
          strokeLinecap="round"
          strokeDasharray={spec.dashed ? '12 9' : undefined}
          strokeDashoffset={spec.dashed ? -(localF * 1.1) : undefined}
          filter={`url(#dk-glow-white-${uid})`}
        />
      )}
      {/* Pure crisp white shaft (dashed for pass options, solid for drive/shot lanes) */}
      {shaftD && (
        <path
          d={shaftD}
          fill="none"
          stroke={DK_COLORS.white}
          strokeWidth={spec.dashed ? 2.7 : 3.1}
          strokeOpacity={0.96}
          strokeLinecap="round"
          strokeDasharray={spec.dashed ? '12 9' : undefined}
          strokeDashoffset={spec.dashed ? -(localF * 1.1) : undefined}
        />
      )}
      {/* Sharp compact pure-white arrowhead */}
      {headPop > 0.05 && (
        <polygon
          points={`${tipPt[0].toFixed(1)},${tipPt[1].toFixed(1)} ${leftX.toFixed(1)},${leftY.toFixed(1)} ${notchX.toFixed(1)},${notchY.toFixed(1)} ${rightX.toFixed(1)},${rightY.toFixed(1)}`}
          fill={DK_COLORS.white}
          opacity={headPop * 0.98}
          filter={`url(#dk-glow-white-${uid})`}
        />
      )}
    </g>
  );
};

/**
 * Component F: 360° Scanning Radar & Vision Cone (`VisionRadar`)
 * Perspective-projected white dashed compass circle with inward ticks around feet +
 * soft translucent pure-white FOV wedge + translucent crimson-red blind-spot sector behind defender.
 */
export const VisionRadar: React.FC<{
  spec: DkVisionRadarSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  uid: string;
}> = ({ spec, relFrame, fps, canvasW, canvasH, uid }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0) return null;

  const cx = (spec.xPct / 100) * canvasW;
  const cy = (spec.yPct / 100) * canvasH;
  const { depthScale, aspectY } = perspectiveMetrics(spec.yPct);

  // Enter: 0.50s compass expand + vision/blind-spot sweep open
  const enterFrames = Math.max(12, Math.round(fps * 0.50));
  const expandP = interpolate(localF, [0, enterFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  const sweepP = interpolate(localF, [Math.round(enterFrames * 0.22), enterFrames + 6], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });
  const idleBreath = 0.92 + 0.08 * Math.sin((localF / fps) * 2.4);

  const baseR = (spec.radiusPx ?? 140) * depthScale * (0.45 + 0.55 * expandP);
  const rx = baseR;
  const ry = baseR * aspectY;

  const fovHalf = ((spec.fovDeg ?? 84) * 0.5) * sweepP;
  const blindHalf = ((spec.blindDeg ?? 118) * 0.5) * sweepP;
  const faceDeg = spec.facingDeg;
  const blindDeg = faceDeg + 180;

  const fovPath = sweepP > 0.04 ? buildEllipticalSectorPath(cx, cy, rx * 1.38, ry * 1.38, faceDeg - fovHalf, faceDeg + fovHalf) : '';
  const blindPath = sweepP > 0.04 ? buildEllipticalSectorPath(cx, cy, rx * 1.28, ry * 1.28, blindDeg - blindHalf, blindDeg + blindHalf) : '';

  // 12 crisp inward radial compass ticks around the dashed ellipse
  const tickAngles = Array.from({ length: 12 }, (_, i) => i * 30);
  const dashSpin = -(localF * 0.55);

  return (
    <g opacity={expandP}>
      {/* Translucent crimson-red blind-spot sector behind defender */}
      {blindPath && (
        <path
          d={blindPath}
          fill={`url(#dk-blind-grad-${uid})`}
          opacity={0.92 * idleBreath}
        />
      )}
      {/* Soft translucent pure-white field-of-view wedge */}
      {fovPath && (
        <path
          d={fovPath}
          fill={`url(#dk-fov-grad-${uid})`}
          opacity={0.92 * idleBreath}
        />
      )}
      {/* Outer white dashed 360° compass ring on grass plane */}
      <ellipse
        cx={cx}
        cy={cy}
        rx={rx}
        ry={ry}
        fill="none"
        stroke={DK_COLORS.white}
        strokeWidth={1.6 * depthScale}
        strokeOpacity={0.78}
        strokeDasharray="7 7"
        strokeDashoffset={dashSpin}
      />
      {/* 12 small inward radial compass ticks */}
      {tickAngles.map((deg) => {
        const rad = (deg * Math.PI) / 180;
        const ox = cx + Math.cos(rad) * rx;
        const oy = cy + Math.sin(rad) * ry;
        const ix = cx + Math.cos(rad) * (rx * 0.87);
        const iy = cy + Math.sin(rad) * (ry * 0.87);
        return (
          <line
            key={`tick-${deg}`}
            x1={ox}
            y1={oy}
            x2={ix}
            y2={iy}
            stroke={DK_COLORS.white}
            strokeWidth={1.4 * depthScale}
            strokeOpacity={0.72}
            strokeLinecap="round"
          />
        );
      })}
    </g>
  );
};

/**
 * Component B: Borderless Floating Typography (`FloatingTag`)
 * Rendered ON TOP of `freeze_fg_cutout.png` (Layer 4).
 * Pure crisp white all-caps sans-serif text + tiny solid white ▼ underneath (ZERO box, ZERO border).
 * Callout variant (`+1`, `1v1`, `?!!`) renders bold luminous lemon-yellow + tiny yellow ▼.
 */
export const FloatingTag: React.FC<{
  spec: DkFloatingTagSpec;
  relFrame: number;
  fps: number;
  canvasW: number;
  canvasH: number;
  absFrame: number;
  globalOpacity?: number;
}> = ({ spec, relFrame, fps, canvasW, canvasH, absFrame, globalOpacity = 1 }) => {
  const appear = spec.appearAtFrame ?? 0;
  const localF = relFrame - appear;
  if (localF < 0) return null;
  if (spec.endFrame !== undefined && absFrame > spec.endFrame) return null;

  const vis = resolveVis(spec.visibility, absFrame);
  if (vis <= 0.01) return null;

  const [xp, yp] = resolveTrajPct(spec.xPct, spec.yPct, spec.trajectory, absFrame);
  const { depthScale, headOffsetPx } = perspectiveMetrics(yp);
  const ax = Math.max(90, Math.min(canvasW - 90, (xp / 100) * canvasW));
  const ay = (yp / 100) * canvasH;
  const offset = spec.headOffsetPx ?? headOffsetPx;
  const topY = Math.max(46, Math.min(canvasH * 0.78, ay - offset));

  // Enter: 0.35s micro-slide upward (+10px -> 0px) + clean opacity fade
  const enterF = Math.max(7, Math.round(fps * 0.35));
  const enterP = interpolate(localF, [0, enterF], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: easeOutCubic,
  });

  // Optional smooth exit fade before endFrame (guarded against inverted inputRange on short tags!)
  let endFade = 1;
  if (spec.endFrame !== undefined) {
    const fadeStart = Math.min(spec.endFrame - 1, Math.max(appear, spec.endFrame - 8));
    endFade =
      spec.endFrame > fadeStart
        ? interpolate(absFrame, [fadeStart, spec.endFrame], [1, 0], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
          })
        : 1;
  }

  const alpha = enterP * endFade * vis * globalOpacity;
  if (alpha <= 0.02) return null;

  const slideY = (1 - enterP) * 10;
  const isCallout = spec.variant === 'callout';
  const textColor = isCallout ? DK_COLORS.yellow : DK_COLORS.white;
  const fontSize = isCallout ? Math.round(24 * (0.85 + 0.25 * depthScale)) : Math.round(18 * (0.84 + 0.22 * depthScale));
  const glowShadow = isCallout
    ? '0 2px 12px rgba(0, 0, 0, 0.92), 0 0 16px rgba(238, 255, 65, 0.55)'
    : '0 2px 10px rgba(0, 0, 0, 0.92), 0 0 12px rgba(255, 255, 255, 0.28)';

  return (
    <div
      style={{
        position: 'absolute',
        left: ax,
        top: topY,
        transform: `translate(-50%, ${(-18 + slideY).toFixed(1)}px)`,
        opacity: alpha,
        pointerEvents: 'none',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: 3,
        whiteSpace: 'nowrap',
      }}
    >
      <span
        style={{
          fontFamily: 'Inter, Montserrat, system-ui, -apple-system, sans-serif',
          fontWeight: 900,
          fontSize,
          letterSpacing: isCallout ? '0.04em' : '0.11em',
          textTransform: 'uppercase',
          color: textColor,
          textShadow: glowShadow,
          lineHeight: 1.05,
        }}
      >
        {spec.label}
      </span>
      {/* Tiny crisp downward triangle pointer (ZERO pill box, ZERO border!) */}
      <svg width={10} height={6} viewBox="0 0 10 6" style={{ overflow: 'visible', filter: 'drop-shadow(0 2px 4px rgba(0,0,0,0.85))' }}>
        <polygon points="0,0 10,0 5,6" fill={textColor} />
      </svg>
    </div>
  );
};

/**
 * Layer 2: Unified DK FALCON Pitch-Plane Floor Layer (composited UNDER `freeze_fg_cutout.png`)
 * Uses additive/screen luminosity so neon floor glows blend organically into mowed broadcast grass.
 */
export const DkFalconFloorLayer: React.FC<{
  scene: DkFalconSceneSpec;
  startFrame: number;
  durationFrames: number;
  canvasW: number;
  canvasH: number;
  uid?: string;
}> = ({ scene, startFrame, durationFrames, canvasW, canvasH, uid = 'dkf' }) => {
  const absFrame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const relFrame = absFrame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames) return null;

  // Smooth 0.30s exit dissolve back to clean 1.0x footage
  const exitFrames = Math.max(7, Math.round(fps * 0.30));
  const exitAlpha = interpolate(
    relFrame,
    [Math.max(1, durationFrames - exitFrames), durationFrames],
    [1, 0],
    { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.inOut(Easing.quad) }
  );
  if (exitAlpha <= 0.01) return null;

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', opacity: exitAlpha, mixBlendMode: 'screen' }}>
      <svg width={canvasW} height={canvasH} viewBox={`0 0 ${canvasW} ${canvasH}`} style={{ position: 'absolute', inset: 0 }}>
        <defs>
          {/* Soft neon Gaussian bloom filters (3 semantic colors) */}
          <filter id={`dk-glow-yellow-${uid}`} x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="7" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id={`dk-glow-white-${uid}`} x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <filter id={`dk-glow-red-${uid}`} x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="10" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          {/* GroundDisc Radial Gradients */}
          <radialGradient id={`dk-focus-core-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.yellowHot} stopOpacity="0.92" />
            <stop offset="48%" stopColor={DK_COLORS.yellow} stopOpacity="0.62" />
            <stop offset="100%" stopColor={DK_COLORS.yellow} stopOpacity="0.16" />
          </radialGradient>
          <radialGradient id={`dk-focus-spill-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.yellowBright} stopOpacity="0.46" />
            <stop offset="60%" stopColor={DK_COLORS.yellow} stopOpacity="0.16" />
            <stop offset="100%" stopColor={DK_COLORS.yellow} stopOpacity="0" />
          </radialGradient>
          <radialGradient id={`dk-threat-grad-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.red} stopOpacity="0.72" />
            <stop offset="48%" stopColor={DK_COLORS.redSoft} stopOpacity="0.34" />
            <stop offset="100%" stopColor={DK_COLORS.red} stopOpacity="0" />
          </radialGradient>
          <radialGradient id={`dk-carrier-grad-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.white} stopOpacity="0.76" />
            <stop offset="52%" stopColor={DK_COLORS.white} stopOpacity="0.28" />
            <stop offset="100%" stopColor={DK_COLORS.white} stopOpacity="0" />
          </radialGradient>

          {/* VisionRadar FOV & Blind-Spot Radial Gradients */}
          <radialGradient id={`dk-fov-grad-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.white} stopOpacity="0.34" />
            <stop offset="68%" stopColor={DK_COLORS.white} stopOpacity="0.14" />
            <stop offset="100%" stopColor={DK_COLORS.white} stopOpacity="0.02" />
          </radialGradient>
          <radialGradient id={`dk-blind-grad-${uid}`} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={DK_COLORS.red} stopOpacity="0.46" />
            <stop offset="65%" stopColor={DK_COLORS.redSoft} stopOpacity="0.22" />
            <stop offset="100%" stopColor={DK_COLORS.red} stopOpacity="0.02" />
          </radialGradient>
        </defs>

        {/* 1) Rounded Glowing Tactical Zones (underneath lines & discs) */}
        {(scene.zones || []).map((z, i) => (
          <NeonZone key={z.id || `dk-z-${i}`} spec={z} relFrame={relFrame} fps={fps} canvasW={canvasW} canvasH={canvasH} uid={uid} />
        ))}

        {/* 2) 360° Scanning Radars & Vision Cones (on dilemma defenders) */}
        {(scene.radars || []).map((r, i) => (
          <VisionRadar key={r.id || `dk-r-${i}`} spec={r} relFrame={relFrame} fps={fps} canvasW={canvasW} canvasH={canvasH} uid={uid} />
        ))}

        {/* 3) Formation Webs, Threat Marking Links & Sightlines */}
        {(scene.webs || []).map((w, i) => (
          <PitchWeb key={w.id || `dk-w-${i}`} spec={w} relFrame={relFrame} fps={fps} canvasW={canvasW} canvasH={canvasH} uid={uid} />
        ))}

        {/* 4) Perspective Player Ground Discs under boots */}
        {(scene.discs || []).map((d, i) => (
          <GroundDisc
            key={d.id || `dk-d-${i}`}
            spec={d}
            relFrame={relFrame}
            fps={fps}
            canvasW={canvasW}
            canvasH={canvasH}
            absFrame={absFrame}
            uid={uid}
          />
        ))}

        {/* 5) Sleek Pure-White Fading-Tail Movement & Pass Arrows */}
        {(scene.arrows || []).map((a, i) => (
          <TacticalArrow key={a.id || `dk-a-${i}`} spec={a} relFrame={relFrame} fps={fps} canvasW={canvasW} canvasH={canvasH} uid={uid} />
        ))}
      </svg>
    </AbsoluteFill>
  );
};

export interface RepelledTagPosition {
  x: number;
  y: number;
}

export interface ZoneTitleObstacle {
  cx: number;
  cy: number;
  halfW: number;
  halfH: number;
}

/**
 * Computes the exact screen-space bounding box of a NeonZone floating caption
 * so `computeRepelledTagPositions()` can treat it as a FIXED obstacle (zero overlap!).
 */
export const computeZoneTitleLayout = (
  z: DkNeonZoneSpec,
  canvasW: number,
  canvasH: number
): { cx: number; labelY: number; obstacle: ZoneTitleObstacle } | null => {
  if (!z.label || !z.quadPct || z.quadPct.length < 3) return null;
  const cx = (z.quadPct.reduce((s, p) => s + p[0], 0) / z.quadPct.length / 100) * canvasW;
  const cy = (z.quadPct.reduce((s, p) => s + p[1], 0) / z.quadPct.length / 100) * canvasH;
  const minY = (Math.min(...z.quadPct.map((p) => p[1])) / 100) * canvasH;
  const maxY = (Math.max(...z.quadPct.map((p) => p[1])) / 100) * canvasH;
  const boxH = maxY - minY;
  const placeCenter = z.labelPlacement === 'center' || (minY < 82 && boxH >= 72);
  const labelY = placeCenter
    ? Math.max(54, Math.min(canvasH * 0.72, cy - 9))
    : Math.max(48, Math.min(canvasH * 0.72, minY - 28));
  const estWidth = Math.max(96, z.label.length * 12.2 + 24);
  return {
    cx,
    labelY,
    obstacle: {
      cx,
      cy: labelY + 10,
      halfW: estWidth * 0.5,
      halfH: 18,
    },
  };
};

/**
 * Deterministic 2D Screen-Space Label Collision Repeller.
 * Enforces minimum `minDyPx` (52px) vertical AND `minDxPx` (90px) horizontal clearance
 * between any two FloatingTag labels / callouts (`+1`, `1V1`), nudges labels away
 * from other players' ground discs, AND treats every zone caption bounding box in
 * `zoneObstacles` as a FIXED obstacle so player tags NEVER overlap zone titles.
 */
export const computeRepelledTagPositions = (
  items: { x: number; y: number; trackId?: number; isCallout?: boolean }[],
  discs: { x: number; y: number; trackId?: number }[],
  canvasW: number,
  canvasH: number,
  minDxPx: number = 90,
  minDyPx: number = 52,
  zoneObstacles: ZoneTitleObstacle[] = []
): RepelledTagPosition[] => {
  const pos = items.map((it) => ({
    x: Math.max(96, Math.min(canvasW - 96, it.x)),
    y: Math.max(52, Math.min(canvasH * 0.76, it.y)),
  }));

  const pushClearOfZoneObstacles = () => {
    for (let i = 0; i < pos.length; i++) {
      for (const obs of zoneObstacles) {
        const reqDx = obs.halfW + 52;
        const reqDy = obs.halfH + 26;
        const dx = pos[i].x - obs.cx;
        const dy = pos[i].y - obs.cy;
        if (Math.abs(dx) < reqDx && Math.abs(dy) < reqDy) {
          const penX = reqDx - Math.abs(dx);
          const penY = reqDy - Math.abs(dy);
          if (penY <= penX * 0.85) {
            const dirY = dy >= 0 ? 1 : -1;
            const targetY = obs.cy + dirY * (reqDy + 4);
            if (targetY >= 50 && targetY <= canvasH * 0.76) {
              pos[i].y = targetY;
            } else {
              pos[i].y = Math.max(50, Math.min(canvasH * 0.76, obs.cy - dirY * (reqDy + 4)));
            }
          } else {
            const dirX = dx >= 0 ? 1 : -1;
            pos[i].x = Math.max(96, Math.min(canvasW - 96, obs.cx + dirX * (reqDx + 6)));
          }
        }
      }
    }
  };

  // 1) Push tags clear of OTHER players' feet/discs (prevents CUBARSÍ sitting over CAMAVINGA's boots)
  for (let i = 0; i < pos.length; i++) {
    const it = items[i];
    for (const d of discs) {
      if (it.trackId !== undefined && d.trackId !== undefined && it.trackId === d.trackId) continue;
      const dx = pos[i].x - d.x;
      const dy = pos[i].y - d.y;
      if (Math.abs(dx) < 68 && Math.abs(dy) < 38) {
        // Shift horizontally away from the foreign disc or slightly downward if below
        const dirX = dx >= 0 ? 1 : -1;
        pos[i].x = Math.max(96, Math.min(canvasW - 96, d.x + dirX * 76));
      }
    }
  }

  // 1b) Push tags clear of FIXED zone title bounding boxes before pairwise repulsion
  pushClearOfZoneObstacles();

  // 2) Iterative pairwise 2D repulsion (minDxPx=90, minDyPx=52) + fixed zone obstacle enforcement
  for (let iter = 0; iter < 12; iter++) {
    let moved = false;
    for (let i = 0; i < pos.length; i++) {
      for (let j = i + 1; j < pos.length; j++) {
        const dx = pos[j].x - pos[i].x;
        const dy = pos[j].y - pos[i].y;
        const absDx = Math.abs(dx);
        const absDy = Math.abs(dy);
        if (absDx < minDxPx && absDy < minDyPx) {
          moved = true;
          const overlapY = minDyPx - absDy;
          const overlapX = minDxPx - absDx;
          // Prefer vertical separation when stacked closely; push callouts horizontally if crowded
          if (overlapY <= overlapX * 0.9 || (!items[i].isCallout && !items[j].isCallout)) {
            const pushY = overlapY * 0.55 + 2;
            if (dy >= 0) {
              pos[i].y = Math.max(50, pos[i].y - pushY);
              pos[j].y = Math.min(canvasH * 0.76, pos[j].y + pushY);
            } else {
              pos[i].y = Math.min(canvasH * 0.76, pos[i].y + pushY);
              pos[j].y = Math.max(50, pos[j].y - pushY);
            }
          } else {
            const pushX = overlapX * 0.55 + 4;
            const dirX = dx >= 0 ? 1 : -1;
            if (items[j].isCallout) {
              pos[j].x = Math.max(96, Math.min(canvasW - 96, pos[j].x + dirX * (overlapX + 8)));
            } else if (items[i].isCallout) {
              pos[i].x = Math.max(96, Math.min(canvasW - 96, pos[i].x - dirX * (overlapX + 8)));
            } else {
              pos[i].x = Math.max(96, Math.min(canvasW - 96, pos[i].x - dirX * pushX));
              pos[j].x = Math.max(96, Math.min(canvasW - 96, pos[j].x + dirX * pushX));
            }
          }
        }
      }
    }
    if (zoneObstacles.length > 0) {
      pushClearOfZoneObstacles();
    }
    if (!moved) break;
  }

  return pos;
};

/**
 * Layer 4: Screen-Upright Borderless Floating Typography (`DkFalconForegroundTagsLayer`)
 * Rendered ON TOP of `freeze_fg_cutout.png` with deterministic 2D collision repulsion
 * (min 52px vertical / 90px horizontal clearance between any two tags/callouts).
 */
export const DkFalconForegroundTagsLayer: React.FC<{
  tags?: DkFloatingTagSpec[];
  zones?: DkNeonZoneSpec[];
  discs?: DkGroundDiscSpec[];
  startFrame: number;
  durationFrames: number;
  canvasW: number;
  canvasH: number;
}> = ({ tags = [], zones = [], discs = [], startFrame, durationFrames, canvasW, canvasH }) => {
  const absFrame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const relFrame = absFrame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames) return null;

  const exitFrames = Math.max(7, Math.round(fps * 0.30));
  const exitAlpha = interpolate(
    relFrame,
    [Math.max(1, durationFrames - exitFrames), durationFrames],
    [1, 0],
    { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.inOut(Easing.quad) }
  );
  if (exitAlpha <= 0.01) return null;

  const rawItems = tags.map((t) => {
    const [xp, yp] = resolveTrajPct(t.xPct, t.yPct, t.trajectory, absFrame);
    const { headOffsetPx } = perspectiveMetrics(yp);
    const baseOff = t.headOffsetPx ?? headOffsetPx;
    return {
      x: (xp / 100) * canvasW,
      y: (yp / 100) * canvasH - baseOff,
      trackId: t.trackId,
      isCallout: t.variant === 'callout',
    };
  });
  const discPts = discs.map((d) => {
    const [dxp, dyp] = resolveTrajPct(d.xPct, d.yPct, d.trajectory, absFrame);
    return { x: (dxp / 100) * canvasW, y: (dyp / 100) * canvasH, trackId: d.trackId };
  });
  const zoneLayouts = zones.map((z) => computeZoneTitleLayout(z, canvasW, canvasH));
  const zoneObstacles: ZoneTitleObstacle[] = zoneLayouts
    .filter((zl): zl is NonNullable<typeof zl> => zl !== null)
    .map((zl) => zl.obstacle);
  const repelled = computeRepelledTagPositions(rawItems, discPts, canvasW, canvasH, 90, 52, zoneObstacles);

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 64 }}>
      {/* Borderless floating zone captions — cleanly ABOVE or CENTERED inside polygon with clear padding, NEVER intersecting border stroke or player tags! */}
      {zones.map((z, zi) => {
        const zl = zoneLayouts[zi];
        if (!zl) return null;
        const localF = relFrame - (z.appearAtFrame ?? 0);
        if (localF < 4) return null;
        const zP = interpolate(localF, [4, 16], [0, 1], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: easeOutCubic,
        });
        return (
          <div
            key={`dk-z-lbl-${zi}`}
            style={{
              position: 'absolute',
              left: zl.cx,
              top: zl.labelY,
              transform: `translate(-50%, ${((1 - zP) * 8).toFixed(1)}px)`,
              opacity: zP * exitAlpha * 0.96,
              fontFamily: 'Inter, Montserrat, system-ui, sans-serif',
              fontWeight: 800,
              fontSize: 14,
              letterSpacing: '0.16em',
              textTransform: 'uppercase',
              color: DK_COLORS.yellow,
              textShadow: '0 2px 10px rgba(0,0,0,0.95), 0 0 12px rgba(238,255,65,0.45)',
              whiteSpace: 'nowrap',
            }}
          >
            {z.label}
          </div>
        );
      })}

      {/* Borderless floating player names & +1 / 1v1 / ?!! callouts (2D repelled for zero collisions) */}
      {tags.map((t, idx) => {
        const rp = repelled[idx];
        const [xp, yp] = resolveTrajPct(t.xPct, t.yPct, t.trajectory, absFrame);
        const effXPct = rp ? (rp.x / canvasW) * 100 : xp;
        const effHeadOff = rp ? (yp / 100) * canvasH - rp.y : t.headOffsetPx;
        return (
          <FloatingTag
            key={t.id || `dk-tag-${idx}`}
            spec={{
              ...t,
              xPct: effXPct,
              yPct: yp,
              trajectory: undefined,
              headOffsetPx: effHeadOff,
            }}
            relFrame={relFrame}
            fps={fps}
            canvasW={canvasW}
            canvasH={canvasH}
            absFrame={absFrame}
            globalOpacity={exitAlpha}
          />
        );
      })}
    </AbsoluteFill>
  );
};
