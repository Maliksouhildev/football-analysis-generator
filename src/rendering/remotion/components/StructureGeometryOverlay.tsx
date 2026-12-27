import React from 'react';
import { AbsoluteFill, Easing, interpolate, useCurrentFrame } from 'remotion';

export interface GeometryNode {
  xPct: number;
  yPct: number;
  label?: string;
  shirtNo?: number | string | null;
}

export interface ConnectorLineSpec {
  pointsPct: [number, number][];
  color: string; // Primary team color OR '#F59E0B' (amber/gold) for secondary sub-unit
  isSecondarySubUnit?: boolean;
  label?: string;
  appearAtFrame?: number;
  drawRings?: boolean;
}

export interface PressingCageSpec {
  polygonPct: [number, number][]; // 4-6 defenders
  color?: string;
  label?: string;
  appearAtFrame?: number;
}

export interface HatchedPocketSpec {
  polygonPct: [number, number][]; // Quadrilateral open void between lines
  label?: string;
  labelYPct?: number;
  strokeColor?: string;
  appearAtFrame?: number;
}

export interface WeakSideIsolationSpec {
  centerXPct: number;
  centerYPct: number;
  labelYPct?: number;
  radiusPx?: number;
  label?: string;
  color?: string;
  appearAtFrame?: number;
}

export interface TacticalArrowSpec {
  fromXPct: number;
  fromYPct: number;
  toXPct: number;
  toYPct: number;
  /** Strict arrow grammar: 'ball_straight' | 'ball_curved' = solid thick ball path; 'run_dashed' = off-ball run/press */
  kind: 'ball_straight' | 'ball_curved' | 'run_dashed';
  color?: string;
  curveLiftPx?: number; // Vertical/perpendicular quadratic Bezier lift for lofted switches
  label?: string;
  appearAtFrame?: number;
}

export interface ScreeningBarrierSpec {
  pointsPct: [number, number][]; // Retreating/screening defenders blocking center
  color?: string;
  label?: string;
  labelYPct?: number;
  appearAtFrame?: number;
}

export interface StructureGeometryOverlayProps {
  connectors?: ConnectorLineSpec[];
  screeningBarriers?: ScreeningBarrierSpec[];
  pressingCages?: PressingCageSpec[];
  hatchedPockets?: HatchedPocketSpec[];
  weakSideIsolations?: WeakSideIsolationSpec[];
  arrows?: TacticalArrowSpec[];
  startFrame?: number;
  durationFrames?: number;
  canvasW?: number;
  canvasH?: number;
}

const MAX_PILL_Y_PCT = 68;
const SUPPRESS_ZONE_CENTER_Y_PCT = 72;

const clampPillY = (yPct: number, canvasH: number): number => {
  const clamped = Math.max(8, Math.min(MAX_PILL_Y_PCT, yPct));
  return (clamped / 100) * canvasH;
};

/**
 * StructureGeometryOverlay (LiveTag Pro Formation, Sub-Units, Pressing Cages, Hatched Zones & Arrow Grammar)
 *
 * Implements strict tactical visual grammar:
 *  - Thick black-bordered solid bars connecting grounded player rings (team color vs. amber/gold `#F59E0B` sub-units).
 *  - Closed pressing-cage polygons (4-6 pressers).
 *  - Diagonal white-hatched polygons for between-the-lines pockets + concentric rings for weak-side 1v1 isolations.
 *  - Solid thick arrows (straight = ground pass, quadratic Bezier curved = lofted switch); dashed arrows = off-ball runs/presses.
 */
export const StructureGeometryOverlay: React.FC<StructureGeometryOverlayProps> = ({
  connectors = [],
  screeningBarriers = [],
  pressingCages = [],
  hatchedPockets = [],
  weakSideIsolations = [],
  arrows = [],
  startFrame = 0,
  durationFrames = 135,
  canvasW = 1920,
  canvasH = 1080,
}) => {
  const frame = useCurrentFrame();
  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 8) return null;

  const fadeIn = interpolate(relFrame, [0, 10], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const fadeOut = interpolate(relFrame, [Math.max(11, durationFrames - 10), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const masterOpacity = Math.min(fadeIn, fadeOut);
  const pulse = 0.5 + 0.5 * Math.sin(relFrame * 0.14);

  const floatingLabels: { key: string; x: number; y: number; text: string; color: string }[] = [];

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 48, opacity: masterOpacity }}>
      <svg
        width={canvasW}
        height={canvasH}
        viewBox={`0 0 ${canvasW} ${canvasH}`}
        style={{ position: 'absolute', inset: 0, overflow: 'visible' }}
      >
        <defs>
          {/* Diagonal white hatch pattern for open between-the-lines pockets */}
          <pattern
            id="livetag-white-hatch"
            width="16"
            height="16"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <line x1="0" y1="0" x2="0" y2="16" stroke="rgba(255, 255, 255, 0.62)" strokeWidth="4" />
          </pattern>
          <marker id="lt-arrow-solid-white" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#FFFFFF" stroke="#050912" strokeWidth="1" />
          </marker>
          <marker id="lt-arrow-solid-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#10B981" stroke="#050912" strokeWidth="1" />
          </marker>
          <marker id="lt-arrow-solid-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#F59E0B" stroke="#050912" strokeWidth="1" />
          </marker>
          <marker id="lt-arrow-dashed-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#EF4444" />
          </marker>
          <marker id="lt-arrow-dashed-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
            <path d="M 0 1 L 9 5 L 0 9 z" fill="#38BDF8" />
          </marker>
        </defs>

        {/* 1) Hatched Pockets (open voids between defensive & midfield lines) */}
        {hatchedPockets.map((pk, idx) => {
          const appear = Math.max(0, pk.appearAtFrame ?? 4);
          if (relFrame < appear || pk.polygonPct.length < 3) return null;
          const p = interpolate(relFrame - appear, [0, 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const pts = pk.polygonPct
            .map(([x, y]) => `${((x / 100) * canvasW).toFixed(1)},${((y / 100) * canvasH).toFixed(1)}`)
            .join(' ');
          const cxPct = pk.polygonPct.reduce((s, pt) => s + pt[0], 0) / pk.polygonPct.length;
          const cyPct = pk.polygonPct.reduce((s, pt) => s + pt[1], 0) / pk.polygonPct.length;
          if (pk.label && cyPct <= SUPPRESS_ZONE_CENTER_Y_PCT) {
            floatingLabels.push({
              key: `pk-lbl-${idx}`,
              x: (cxPct / 100) * canvasW,
              y: clampPillY(pk.labelYPct ?? cyPct, canvasH),
              text: pk.label,
              color: pk.strokeColor || '#F8FAFC',
            });
          }
          return (
            <g key={`hatched-${idx}`} opacity={p}>
              <polygon points={pts} fill="rgba(248, 250, 252, 0.14)" />
              <polygon
                points={pts}
                fill="url(#livetag-white-hatch)"
                stroke={pk.strokeColor || 'rgba(255, 255, 255, 0.85)'}
                strokeWidth={2.5}
                strokeDasharray="10 6"
              />
            </g>
          );
        })}

        {/* 2) Closed Pressing-Cage Polygons (4-6 pressers) */}
        {pressingCages.map((cg, idx) => {
          const appear = Math.max(0, cg.appearAtFrame ?? 2);
          if (relFrame < appear || cg.polygonPct.length < 3) return null;
          const p = interpolate(relFrame - appear, [0, 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const col = cg.color || '#EF4444';
          const pts = cg.polygonPct
            .map(([x, y]) => `${((x / 100) * canvasW).toFixed(1)},${((y / 100) * canvasH).toFixed(1)}`)
            .join(' ');
          return (
            <g key={`cage-${idx}`} opacity={p}>
              <polygon points={pts} fill="rgba(239, 68, 68, 0.15)" stroke="#050912" strokeWidth={7} strokeLinejoin="round" />
              <polygon points={pts} fill="none" stroke={col} strokeWidth={3.5} strokeLinejoin="round" />
              {cg.polygonPct.map(([x, y], pi) => (
                <ellipse
                  key={`cage-v-${idx}-${pi}`}
                  cx={(x / 100) * canvasW}
                  cy={(y / 100) * canvasH}
                  rx={32}
                  ry={11}
                  fill="rgba(239, 68, 68, 0.18)"
                  stroke={col}
                  strokeWidth={2.8}
                />
              ))}
            </g>
          );
        })}

        {/* 3) Weak-Side 1v1 Isolation Concentric Ring Zones */}
        {weakSideIsolations.map((iso, idx) => {
          const appear = Math.max(0, iso.appearAtFrame ?? 6);
          if (relFrame < appear) return null;
          const p = interpolate(relFrame - appear, [0, 16], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: Easing.out(Easing.cubic),
          });
          const cx = (iso.centerXPct / 100) * canvasW;
          const cy = (iso.centerYPct / 100) * canvasH;
          const rx = (iso.radiusPx ?? 108) * (0.7 + 0.3 * p);
          const ry = rx * 0.42;
          const col = iso.color || '#F59E0B';
          if (iso.centerYPct > SUPPRESS_ZONE_CENTER_Y_PCT) return null;
          if (iso.label) {
            floatingLabels.push({
              key: `iso-lbl-${idx}`,
              x: Math.max(140, Math.min(canvasW - 140, cx)),
              y: clampPillY(iso.labelYPct ?? iso.centerYPct - 8, canvasH),
              text: iso.label,
              color: col,
            });
          }
          return (
            <g key={`iso-${idx}`} opacity={p}>
              <ellipse cx={cx} cy={cy} rx={rx + pulse * 6} ry={ry + pulse * 2.5} fill="rgba(245, 158, 11, 0.12)" stroke={col} strokeWidth={2.5} strokeDasharray="10 7" />
              <ellipse cx={cx} cy={cy} rx={rx * 0.68} ry={ry * 0.68} fill="rgba(245, 158, 11, 0.16)" stroke={col} strokeWidth={3} />
              <ellipse cx={cx} cy={cy} rx={rx * 0.36} ry={ry * 0.36} fill="rgba(255, 255, 255, 0.16)" stroke="#FFFFFF" strokeWidth={2.2} />
            </g>
          );
        })}

        {/* 4) Formation Line & Secondary Sub-Unit Connectors (black-bordered solid bars + grounded rings) */}
        {connectors.map((cn, idx) => {
          const appear = Math.max(0, cn.appearAtFrame ?? idx * 4);
          if (relFrame < appear || cn.pointsPct.length < 2) return null;
          const p = interpolate(relFrame - appear, [0, 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const col = cn.isSecondarySubUnit ? '#F59E0B' : cn.color;
          const polyPts = cn.pointsPct
            .map(([x, y]) => `${((x / 100) * canvasW).toFixed(1)},${((y / 100) * canvasH).toFixed(1)}`)
            .join(' ');
          return (
            <g key={`conn-${idx}`} opacity={p}>
              {/* Thick black outer border for broadcast contrast over bright grass */}
              <polyline points={polyPts} fill="none" stroke="#050912" strokeWidth={11} strokeLinecap="round" strokeLinejoin="round" />
              <polyline points={polyPts} fill="none" stroke={col} strokeWidth={5.5} strokeLinecap="round" strokeLinejoin="round" />
              {(cn.drawRings ?? true) &&
                cn.pointsPct.map(([x, y], pi) => (
                  <g key={`cn-r-${idx}-${pi}`}>
                    <ellipse cx={(x / 100) * canvasW} cy={(y / 100) * canvasH} rx={34} ry={12} fill="rgba(5,9,18,0.22)" stroke="#050912" strokeWidth={6} />
                    <ellipse cx={(x / 100) * canvasW} cy={(y / 100) * canvasH} rx={34} ry={12} fill="none" stroke={col} strokeWidth={3.2} />
                  </g>
                ))}
            </g>
          );
        })}

        {/* 4b) Red Screening Barrier Lines (Milestone F1: retreating block sealing central lanes) */}
        {screeningBarriers.map((sb, idx) => {
          const appear = Math.max(0, sb.appearAtFrame ?? 10);
          if (relFrame < appear || sb.pointsPct.length < 2) return null;
          const p = interpolate(relFrame - appear, [0, 16], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const col = sb.color || '#EF4444';
          const polyPts = sb.pointsPct
            .map(([x, y]) => `${((x / 100) * canvasW).toFixed(1)},${((y / 100) * canvasH).toFixed(1)}`)
            .join(' ');
          const midX = sb.pointsPct.reduce((s, pt) => s + pt[0], 0) / sb.pointsPct.length;
          const midY = sb.pointsPct.reduce((s, pt) => s + pt[1], 0) / sb.pointsPct.length;
          if (sb.label && midY <= SUPPRESS_ZONE_CENTER_Y_PCT) {
            floatingLabels.push({
              key: `sb-lbl-${idx}`,
              x: Math.max(130, Math.min(canvasW - 130, (midX / 100) * canvasW)),
              y: clampPillY(sb.labelYPct ?? midY - 6, canvasH),
              text: sb.label,
              color: col,
            });
          }
          return (
            <g key={`barrier-${idx}`} opacity={p}>
              <polyline points={polyPts} fill="none" stroke="#050912" strokeWidth={13} strokeLinecap="round" strokeLinejoin="round" />
              <polyline points={polyPts} fill="none" stroke={col} strokeWidth={6.5} strokeLinecap="round" strokeLinejoin="round" />
              {sb.pointsPct.map(([x, y], pi) => (
                <g key={`sb-r-${idx}-${pi}`}>
                  <ellipse cx={(x / 100) * canvasW} cy={(y / 100) * canvasH} rx={34 + pulse * 3} ry={12 + pulse * 1} fill="rgba(239,68,68,0.22)" stroke="#050912" strokeWidth={6} />
                  <ellipse cx={(x / 100) * canvasW} cy={(y / 100) * canvasH} rx={34 + pulse * 3} ry={12 + pulse * 1} fill="none" stroke={col} strokeWidth={3.2} />
                </g>
              ))}
            </g>
          );
        })}

        {/* 5) Strict Arrow Grammar: solid thick (straight/curved Bezier) = ball; dashed = off-ball runs */}
        {arrows.map((ar, idx) => {
          const appear = Math.max(0, ar.appearAtFrame ?? 6 + idx * 5);
          if (relFrame < appear) return null;
          const drawP = interpolate(relFrame - appear, [0, 22], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: Easing.out(Easing.cubic),
          });
          const x1 = (ar.fromXPct / 100) * canvasW;
          const y1 = (ar.fromYPct / 100) * canvasH;
          const x2 = (ar.toXPct / 100) * canvasW;
          const y2 = (ar.toYPct / 100) * canvasH;
          const len = Math.max(1, Math.hypot(x2 - x1, y2 - y1));

          if (ar.kind === 'run_dashed') {
            const col = ar.color || '#EF4444';
            const mk = col === '#38BDF8' ? 'url(#lt-arrow-dashed-cyan)' : 'url(#lt-arrow-dashed-red)';
            const ex = x1 + (x2 - x1) * drawP;
            const ey = y1 + (y2 - y1) * drawP;
            return (
              <line
                key={`ar-dash-${idx}`}
                x1={x1}
                y1={y1}
                x2={ex}
                y2={ey}
                stroke={col}
                strokeWidth={4}
                strokeDasharray="12 8"
                markerEnd={drawP > 0.15 ? mk : undefined}
              />
            );
          }

          const col = ar.color || '#FFFFFF';
          const mk =
            col === '#10B981'
              ? 'url(#lt-arrow-solid-emerald)'
              : col === '#F59E0B'
              ? 'url(#lt-arrow-solid-amber)'
              : 'url(#lt-arrow-solid-white)';

          // Curved quadratic Bezier for lofted switches vs straight line for ground passes
          let pathD: string;
          let pathLen = len;
          if (ar.kind === 'ball_curved') {
            const lift = ar.curveLiftPx ?? Math.min(180, Math.max(85, len * 0.24));
            const ctrlX = (x1 + x2) * 0.5;
            const ctrlY = Math.min(y1, y2) - lift;
            pathD = `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
            pathLen = len * 1.25;
          } else {
            pathD = `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`;
          }

          return (
            <g key={`ar-solid-${idx}`}>
              <path
                d={pathD}
                fill="none"
                stroke="#050912"
                strokeWidth={11}
                strokeLinecap="round"
                strokeDasharray={pathLen}
                strokeDashoffset={pathLen * (1 - drawP)}
              />
              <path
                d={pathD}
                fill="none"
                stroke={col}
                strokeWidth={5.5}
                strokeLinecap="round"
                strokeDasharray={pathLen}
                strokeDashoffset={pathLen * (1 - drawP)}
                markerEnd={drawP > 0.2 ? mk : undefined}
              />
            </g>
          );
        })}
      </svg>

      {/* Clamped floating labels (always yPct <= 68% so zero subtitle collision) */}
      {floatingLabels.map((lb) => (
        <div
          key={lb.key}
          style={{
            position: 'absolute',
            left: Math.max(120, Math.min(canvasW - 120, lb.x)),
            top: lb.y,
            transform: 'translate(-50%, -50%)',
            padding: '5px 12px',
            borderRadius: 6,
            background: 'rgba(6, 10, 18, 0.92)',
            border: `1.5px solid ${lb.color}`,
            color: '#F8FAFC',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontWeight: 900,
            fontSize: 13,
            letterSpacing: '0.09em',
            textTransform: 'uppercase',
            whiteSpace: 'nowrap',
            boxShadow: '0 8px 20px rgba(0,0,0,0.55)',
          }}
        >
          {lb.text}
        </div>
      ))}
    </AbsoluteFill>
  );
};
