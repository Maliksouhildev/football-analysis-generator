import React from 'react';
import { AbsoluteFill, Easing, interpolate, useCurrentFrame, useVideoConfig } from 'remotion';

export interface GhostDefenderSpec {
  label: string;
  shirtNo?: number | string | null;
  startXPct: number; // 0..100 cover coords
  startYPct: number;
  ghostXPct: number;
  ghostYPct: number;
  shiftMeters?: number;
}

export interface GhostLaneSpec {
  fromXPct: number;
  fromYPct: number;
  toXPct: number;
  toYPct: number;
  carrierLabel?: string;
  targetLabel?: string;
  probBefore: number;
  probAfter: number;
}

export interface GhostCounterfactualOverlayProps {
  defender: GhostDefenderSpec;
  lane: GhostLaneSpec;
  startFrame?: number;
  durationFrames?: number;
  slideDelayFrames?: number;
  slideDurationFrames?: number;
  canvasW?: number;
  canvasH?: number;
}

const formatShirt = (n?: number | string | null): string | null => {
  if (n === undefined || n === null) return null;
  const s = String(n).trim();
  if (!s || s === '0' || s.toLowerCase() === 'null') return null;
  return s;
};

const shortName = (label?: string): string => {
  const s = (label || '').trim();
  if (!s) return '';
  const l = s.toLowerCase();
  if (/^(?:a|an|the)\s+/.test(l) || /\b(midfielder|forward|defender|goalkeeper|keeper|player|teammate|carrier|unknown)\b/.test(l)) {
    return '';
  }
  const parts = s.split(/\s+/);
  return parts[parts.length - 1].toUpperCase();
};

const blendRgb = (p: number): [number, number, number] => {
  // 0 = emerald (#10B981), 0.5 = amber (#F59E0B), 1 = red (#EF4444)
  const clamped = Math.max(0, Math.min(1, p));
  if (clamped < 0.5) {
    const t = clamped * 2;
    return [
      Math.round(16 + (245 - 16) * t),
      Math.round(185 + (158 - 185) * t),
      Math.round(129 + (11 - 129) * t),
    ];
  }
  const t = (clamped - 0.5) * 2;
  return [
    Math.round(245 + (239 - 245) * t),
    Math.round(158 + (68 - 158) * t),
    Math.round(11 + (68 - 11) * t),
  ];
};

const blendColor = (p: number, alpha: number = 1): string => {
  const [r, g, b] = blendRgb(p);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
};

/**
 * GhostCounterfactualOverlay
 *
 * Animates a translucent dashed silhouette of the late defender sliding along a curved
 * tactical arrow into the passing lane while the lane openness badge ticks down live
 * (e.g., `99% -> 0%`).
 */
export const GhostCounterfactualOverlay: React.FC<GhostCounterfactualOverlayProps> = ({
  defender,
  lane,
  startFrame = 0,
  durationFrames = 132,
  slideDelayFrames = 18,
  slideDurationFrames = 56,
  canvasW = 1920,
  canvasH = 1080,
}) => {
  const frame = useCurrentFrame();
  const { fps: _fps } = useVideoConfig();

  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 12) return null;

  const fadeIn = interpolate(relFrame, [0, 12], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const fadeOut = interpolate(relFrame, [Math.max(13, durationFrames - 12), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const masterOpacity = Math.min(fadeIn, fadeOut);

  // Slide progress 0 -> 1 along curved arrow
  const slideP = interpolate(relFrame, [slideDelayFrames, slideDelayFrames + slideDurationFrames], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.inOut(Easing.cubic),
  });

  // Lane endpoints
  const lx1 = (lane.fromXPct / 100) * canvasW;
  const ly1 = (lane.fromYPct / 100) * canvasH;
  const lx2 = (lane.toXPct / 100) * canvasW;
  const ly2 = (lane.toYPct / 100) * canvasH;
  const lMidX = (lx1 + lx2) * 0.5;
  const lMidY = (ly1 + ly2) * 0.5;

  // Defender start/ghost positions
  const sx = (defender.startXPct / 100) * canvasW;
  const sy = (defender.startYPct / 100) * canvasH;
  const gx = (defender.ghostXPct / 100) * canvasW;
  const gy = (defender.ghostYPct / 100) * canvasH;

  // Curved path control point perpendicular to shift vector
  const sdx = gx - sx;
  const sdy = gy - sy;
  const sLen = Math.max(1, Math.hypot(sdx, sdy));
  const cpx = (sx + gx) * 0.5 + (-sdy / sLen) * Math.min(48, sLen * 0.34);
  const cpy = (sy + gy) * 0.5 + (sdx / sLen) * Math.min(48, sLen * 0.34) - 18;
  const slidePathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)} ${gx.toFixed(1)} ${gy.toFixed(1)}`;
  const slideApproxLen = sLen * 1.18;

  // Quadratic bezier instantaneous ghost coordinates
  const t = slideP;
  const curX = (1 - t) * (1 - t) * sx + 2 * (1 - t) * t * cpx + t * t * gx;
  const curY = (1 - t) * (1 - t) * sy + 2 * (1 - t) * t * cpy + t * t * gy;

  // Live countdown probability badge
  const liveProb = Math.round(lane.probBefore + (lane.probAfter - lane.probBefore) * slideP);
  const laneColor = blendColor(slideP);
  const isBlocked = slideP > 0.72;
  const shirt = formatShirt(defender.shirtNo);
  const shiftTxt = defender.shiftMeters ? `${defender.shiftMeters.toFixed(1)}m` : 'SHIFT';

  // Position arrow head slightly back from ghost end
  const tanX = 2 * (1 - t) * (cpx - sx) + 2 * t * (gx - cpx);
  const tanY = 2 * (1 - t) * (cpy - sy) + 2 * t * (gy - cpy);
  const angDeg = (Math.atan2(tanY, tanX) * 180) / Math.PI;

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 56, opacity: masterOpacity }}>
      <svg
        width={canvasW}
        height={canvasH}
        viewBox={`0 0 ${canvasW} ${canvasH}`}
        style={{ position: 'absolute', inset: 0, overflow: 'visible' }}
      >
        <defs>
          <filter id="ghost-glow" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Original passing lane: shifts emerald -> coral dashed as ghost blocks it */}
        <line
          x1={lx1}
          y1={ly1}
          x2={lx2}
          y2={ly2}
          stroke={laneColor}
          strokeWidth={isBlocked ? 3.5 : 5.5}
          strokeLinecap="round"
          strokeDasharray={isBlocked ? '10 9' : 'none'}
          opacity={isBlocked ? 0.65 : 0.92}
          filter="url(#ghost-glow)"
        />

        {/* Carrier & Receiver rings */}
        <ellipse cx={lx1} cy={ly1} rx={36} ry={13} fill="rgba(56,189,248,0.16)" stroke="#38BDF8" strokeWidth={3} />
        <ellipse cx={lx2} cy={ly2} rx={34} ry={12} fill={blendColor(slideP, 0.16)} stroke={laneColor} strokeWidth={2.8} />

        {/* Stationary REAL defender start anchor */}
        <ellipse
          cx={sx}
          cy={sy}
          rx={30}
          ry={11}
          fill="rgba(255,255,255,0.08)"
          stroke="rgba(255,255,255,0.55)"
          strokeWidth={2}
          strokeDasharray="6 5"
        />

        {/* Curved ghost slide trajectory arrow */}
        <path
          d={slidePathD}
          fill="none"
          stroke="#38BDF8"
          strokeWidth={4.2}
          strokeLinecap="round"
          strokeDasharray="10 8"
          opacity={0.9}
          filter="url(#ghost-glow)"
        />
        <path
          d={slidePathD}
          fill="none"
          stroke="#E0F2FE"
          strokeWidth={2.2}
          strokeLinecap="round"
          strokeDasharray={slideApproxLen}
          strokeDashoffset={slideApproxLen * (1 - slideP)}
          opacity={0.95}
        />

        {/* Moving arrowhead along slide */}
        <g transform={`translate(${curX}, ${curY}) rotate(${angDeg})`}>
          <polygon points="8,0 -10,-7 -6,0 -10,7" fill="#38BDF8" stroke="#FFFFFF" strokeWidth={1.2} opacity={slideP > 0.05 ? 1 : 0.4} />
        </g>

        {/* Translucent dashed silhouette of the late defender sliding into the lane */}
        <g transform={`translate(${curX}, ${curY})`} opacity={0.92}>
          {/* Ground ring */}
          <ellipse
            cx={0}
            cy={0}
            rx={38}
            ry={14}
            fill="rgba(56, 189, 248, 0.24)"
            stroke="#38BDF8"
            strokeWidth={3}
            strokeDasharray="7 5"
            filter="url(#ghost-glow)"
          />
          {/* Head + jersey silhouette */}
          <g transform="translate(0, -10)">
            <path
              d="M -18 0 L -15 -42 L -25 -32 L -31 -40 L -18 -58 C -12 -64 12 -64 18 -58 L 31 -40 L 25 -32 L 15 -42 L 18 0 Z"
              fill="rgba(56, 189, 248, 0.28)"
              stroke="#7DD3FC"
              strokeWidth={2.6}
              strokeDasharray="6 4"
            />
            <circle
              cx={0}
              cy={-78}
              r={12}
              fill="rgba(56, 189, 248, 0.30)"
              stroke="#7DD3FC"
              strokeWidth={2.6}
              strokeDasharray="5 4"
            />
            {shirt && (
              <text
                x={0}
                y={-28}
                textAnchor="middle"
                fill="#FFFFFF"
                fontFamily="Inter, system-ui, sans-serif"
                fontWeight={900}
                fontSize={16}
              >
                {shirt}
              </text>
            )}
          </g>
        </g>
      </svg>

      {/* Live lane probability countdown badge */}
      <div
        style={{
          position: 'absolute',
          left: Math.max(170, Math.min(canvasW - 170, lMidX)),
          top: Math.max(115, Math.min(canvasH * 0.74, lMidY - 58)),
          transform: 'translate(-50%, -50%)',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 3,
          padding: '10px 20px',
          borderRadius: 15,
          background: 'rgba(8, 13, 24, 0.94)',
          border: `2.2px solid ${laneColor}`,
          boxShadow: `0 12px 34px rgba(0,0,0,0.62), 0 0 24px ${laneColor}48`,
          backdropFilter: 'blur(14px)',
          whiteSpace: 'nowrap',
        }}
      >
        <div
          style={{
            color: '#E2E8F0',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontWeight: 800,
            fontSize: 13,
            letterSpacing: '0.1em',
          }}
        >
          {isBlocked ? 'LANE BLOCKED' : 'PASSING LANE'}
        </div>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 9 }}>
          <span
            style={{
              color: '#94A3B8',
              fontFamily: 'Inter, system-ui, sans-serif',
              fontWeight: 700,
              fontSize: 17,
              textDecoration: slideP > 0.15 ? 'line-through' : 'none',
            }}
          >
            {lane.probBefore}%
          </span>
          <span style={{ color: '#64748B', fontSize: 16 }}>→</span>
          <span
            style={{
              color: laneColor,
              fontFamily: 'Inter, system-ui, sans-serif',
              fontWeight: 900,
              fontSize: 34,
              fontVariantNumeric: 'tabular-nums',
            }}
          >
            {liveProb}%
          </span>
        </div>
      </div>

      {/* Ghost defender tag */}
      <div
        style={{
          position: 'absolute',
          left: Math.max(120, Math.min(canvasW - 120, curX)),
          top: Math.max(85, Math.min(canvasH * 0.74, curY - 124)),
          transform: 'translate(-50%, 0)',
          padding: '5px 13px',
          borderRadius: 999,
          background: 'rgba(8, 28, 48, 0.94)',
          border: '2px solid #7DD3FC',
          color: '#F0F9FF',
          fontFamily: 'Inter, system-ui, sans-serif',
          fontWeight: 800,
          fontSize: 15,
          letterSpacing: '0.06em',
          whiteSpace: 'nowrap',
          boxShadow: '0 8px 22px rgba(0,0,0,0.55)',
        }}
      >
        GHOST {shortName(defender.label)} (+{shiftTxt})
      </div>

      {/* Stationary top-right callout */}
      <div
        style={{
          position: 'absolute',
          right: 44,
          top: 42,
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          padding: '8px 14px',
          borderRadius: 10,
          background: 'rgba(11, 18, 32, 0.84)',
          border: '1px solid rgba(125, 211, 252, 0.45)',
          backdropFilter: 'blur(12px)',
        }}
      >
        <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#38BDF8' }} />
        <span
          style={{
            color: '#E2E8F0',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontWeight: 800,
            fontSize: 12,
            letterSpacing: '0.1em',
          }}
        >
          COUNTERFACTUAL FIX
        </span>
      </div>
    </AbsoluteFill>
  );
};
