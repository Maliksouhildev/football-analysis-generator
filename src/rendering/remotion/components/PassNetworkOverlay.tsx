import React from 'react';
import { AbsoluteFill, Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';

export interface PassNetworkNode {
  xPct: number; // 0..100 in 1920x1080 cover space
  yPct: number; // 0..100 in 1920x1080 cover space
  label: string;
  shirtNo?: number | string | null;
  color?: string;
}

export interface PassNetworkOption {
  xPct: number;
  yPct: number;
  label: string;
  shortLabel?: string;
  opennessPct: number; // 0..99
  distanceM?: number;
  shirtNo?: number | string | null;
  tier?: string;
}

export interface PassNetworkOverlayProps {
  carrier: PassNetworkNode;
  options: PassNetworkOption[];
  startFrame?: number;
  durationFrames?: number;
  title?: string;
  canvasW?: number;
  canvasH?: number;
}

const getOpennessColor = (pct: number): string => {
  if (pct >= 75) return '#10B981'; // Emerald - wide open
  if (pct >= 45) return '#F59E0B'; // Amber - moderate pressure
  return '#EF4444'; // Coral - tight lane
};

const formatShirtBadge = (shirtNo?: number | string | null): string | null => {
  if (shirtNo === undefined || shirtNo === null) return null;
  const s = String(shirtNo).trim();
  if (!s || s === '0' || s.toLowerCase() === 'null' || s.toLowerCase() === 'nan') return null;
  return s;
};

const shortenName = (label: string): string => {
  const s = (label || '').trim();
  if (!s) return '';
  const lower = s.toLowerCase();
  if (/^(?:a|an|the)\s+/.test(lower) || /\b(midfielder|forward|defender|goalkeeper|keeper|player|teammate|carrier|unknown)\b/.test(lower)) {
    return '';
  }
  const parts = s.split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '';
  return parts[parts.length - 1].toUpperCase();
};

/**
 * PassNetworkOverlay (TacticAI Style)
 *
 * Draws sleek glowing lines from the ball carrier to their top 3 passing options
 * with animated percentage pills (`Diomande 99%`, `Silva 98%`, `Cucurella 95%`),
 * subtle traveling pulse dots, and crisp perspective ground rings.
 */
export const PassNetworkOverlay: React.FC<PassNetworkOverlayProps> = ({
  carrier,
  options = [],
  startFrame = 0,
  durationFrames = 300,
  title = 'PASSING-LANE OPENNESS',
  canvasW = 1920,
  canvasH = 1080,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 12) return null;

  const topOptions = options.slice(0, 3);
  if (topOptions.length === 0) return null;

  const cx = (carrier.xPct / 100) * canvasW;
  const cy = (carrier.yPct / 100) * canvasH;

  const fadeIn = interpolate(relFrame, [0, 14], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const fadeOut = interpolate(relFrame, [Math.max(15, durationFrames - 16), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const masterOpacity = Math.min(fadeIn, fadeOut);
  const pulse = 0.5 + 0.5 * Math.sin(relFrame * 0.14);
  const carrierShirt = formatShirtBadge(carrier.shirtNo);

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 54, opacity: masterOpacity }}>
      <svg
        width={canvasW}
        height={canvasH}
        viewBox={`0 0 ${canvasW} ${canvasH}`}
        style={{ position: 'absolute', inset: 0, overflow: 'visible' }}
      >
        <defs>
          <filter id="tacticai-glow" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Carrier anchor ground ellipse */}
        <g transform={`translate(${cx}, ${cy})`}>
          <ellipse
            cx={0}
            cy={0}
            rx={44 + pulse * 4}
            ry={16 + pulse * 1.5}
            fill="rgba(56, 189, 248, 0.14)"
            stroke="#38BDF8"
            strokeWidth={3.5}
            filter="url(#tacticai-glow)"
          />
          <ellipse cx={0} cy={0} rx={28} ry={10} fill="none" stroke="rgba(255,255,255,0.65)" strokeWidth={1.6} />
        </g>

        {/* Top 3 passing lane vectors */}
        {topOptions.map((opt, idx) => {
          const staggerStart = 6 + idx * 9;
          const drawP = interpolate(relFrame, [staggerStart, staggerStart + 26], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: Easing.out(Easing.cubic),
          });
          const tx = (opt.xPct / 100) * canvasW;
          const ty = (opt.yPct / 100) * canvasH;
          const dx = tx - cx;
          const dy = ty - cy;
          const segLen = Math.max(1, Math.hypot(dx, dy));

          // Slight perpendicular arch so parallel lanes never stack
          const nx = -dy / segLen;
          const ny = dx / segLen;
          const curveSign = idx === 1 ? -1 : 1;
          const curveOffset = Math.min(34, segLen * 0.09) * curveSign;
          const midX = (cx + tx) * 0.5 + nx * curveOffset;
          const midY = (cy + ty) * 0.5 + ny * curveOffset;
          const pathD = `M ${cx.toFixed(1)} ${cy.toFixed(1)} Q ${midX.toFixed(1)} ${midY.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`;
          const approxLen = segLen * 1.08;
          const laneColor = getOpennessColor(opt.opennessPct);

          // Traveling pulse along quadratic bezier
          const tPulse = ((relFrame * 0.02 + idx * 0.33) % 1);
          const px = (1 - tPulse) * (1 - tPulse) * cx + 2 * (1 - tPulse) * tPulse * midX + tPulse * tPulse * tx;
          const py = (1 - tPulse) * (1 - tPulse) * cy + 2 * (1 - tPulse) * tPulse * midY + tPulse * tPulse * ty;

          return (
            <g key={`pn-lane-${idx}`}>
              {/* Soft glow halo */}
              <path
                d={pathD}
                fill="none"
                stroke={laneColor}
                strokeWidth={9}
                strokeLinecap="round"
                opacity={0.22 * drawP}
                strokeDasharray={approxLen}
                strokeDashoffset={approxLen * (1 - drawP)}
              />
              {/* Crisp lane core */}
              <path
                d={pathD}
                fill="none"
                stroke={laneColor}
                strokeWidth={3.5}
                strokeLinecap="round"
                strokeDasharray={approxLen}
                strokeDashoffset={approxLen * (1 - drawP)}
                filter="url(#tacticai-glow)"
              />
              {/* Receiver ground ring */}
              <ellipse
                cx={tx}
                cy={ty}
                rx={34}
                ry={12}
                fill={`${laneColor}22`}
                stroke={laneColor}
                strokeWidth={2.6}
                opacity={drawP}
              />
              {/* Traveling pulse dot */}
              {drawP > 0.85 && (
                <circle cx={px} cy={py} r={5.5} fill="#FFFFFF" stroke={laneColor} strokeWidth={2.5} opacity={0.95} />
              )}
            </g>
          );
        })}
      </svg>

      {/* Carrier badge (ring-only when UNKNOWN/generic) */}
      {shortenName(carrier.label) && (
      <div
        style={{
          position: 'absolute',
          left: cx,
          top: cy + 24,
          transform: 'translate(-50%, 0)',
          display: 'flex',
          alignItems: 'center',
          gap: 7,
          padding: '6px 14px',
          borderRadius: 999,
          background: 'rgba(8, 13, 24, 0.94)',
          border: '2px solid rgba(56, 189, 248, 0.90)',
          boxShadow: '0 10px 28px rgba(0,0,0,0.58)',
          backdropFilter: 'blur(12px)',
        }}
      >
        {carrierShirt ? (
          <span
            style={{
              width: 26,
              height: 26,
              borderRadius: '50%',
              background: '#38BDF8',
              color: '#0B1220',
              fontFamily: 'Inter, system-ui, sans-serif',
              fontWeight: 900,
              fontSize: 14,
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            {carrierShirt}
          </span>
        ) : (
          <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#38BDF8' }} />
        )}
        <span
          style={{
            color: '#F8FAFC',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontWeight: 800,
            fontSize: 17,
            letterSpacing: '0.05em',
            whiteSpace: 'nowrap',
          }}
        >
          {shortenName(carrier.label)}
        </span>
      </div>
      )}

      {/* Animated percentage pills for top 3 teammates (vertical anti-overlap repulsion >= 38px) */}
      {(() => {
        const placed: { x: number; y: number }[] = [];
        return topOptions.map((opt, idx) => {
          const staggerStart = 12 + idx * 9;
          const pop = spring({
            frame: Math.max(0, relFrame - staggerStart),
            fps,
            config: { damping: 14, stiffness: 150, mass: 0.7 },
          });
          const countP = interpolate(relFrame, [staggerStart, staggerStart + 28], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: Easing.out(Easing.cubic),
          });
          const shownPct = Math.round(opt.opennessPct * countP);
          const laneColor = getOpennessColor(opt.opennessPct);
          const tx = (opt.xPct / 100) * canvasW;
          const ty = (opt.yPct / 100) * canvasH;
          const offsetY = ty < canvasH * 0.22 ? 26 : -48 - (idx === 1 ? 18 : 0);
          const offsetX = idx === 2 ? 22 : idx === 1 ? -18 : 0;
          const maxPillTop = canvasH * 0.74; // Strictly above subtitle & TV lower-third zone (yPct <= 74%)
          const safeLeft = Math.max(120, Math.min(canvasW - 120, tx + offsetX));
          let safeTop = Math.max(96, Math.min(maxPillTop, ty + offsetY));
          for (const pl of placed) {
            if (Math.abs(safeLeft - pl.x) < 185 && Math.abs(safeTop - pl.y) < 38) {
              safeTop = safeTop >= pl.y ? Math.min(maxPillTop, pl.y + 38) : Math.max(96, pl.y - 38);
            }
          }
          placed.push({ x: safeLeft, y: safeTop });
          const shortName = opt.shortLabel || shortenName(opt.label);

          return (
            <div
              key={`pn-pill-${idx}`}
              style={{
                position: 'absolute',
                left: safeLeft,
                top: safeTop,
                transform: `translate(-50%, -50%) scale(${0.75 + 0.25 * pop})`,
                opacity: Math.min(1, pop),
                display: 'flex',
                alignItems: 'center',
                gap: 9,
                padding: '7px 14px',
                borderRadius: 999,
                background: 'rgba(8, 13, 24, 0.94)',
                border: `2px solid ${laneColor}`,
                boxShadow: `0 8px 24px rgba(0,0,0,0.58), 0 0 16px ${laneColor}44`,
                backdropFilter: 'blur(14px)',
                whiteSpace: 'nowrap',
              }}
            >
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: '50%',
                  background: laneColor,
                  boxShadow: `0 0 8px ${laneColor}`,
                }}
              />
              {shortName && (
                <span
                  style={{
                    color: '#F8FAFC',
                    fontFamily: 'Inter, system-ui, sans-serif',
                    fontWeight: 800,
                    fontSize: 16,
                    letterSpacing: '0.04em',
                  }}
                >
                  {shortName}
                </span>
              )}
              <span
                style={{
                  color: laneColor,
                  fontFamily: 'Inter, system-ui, sans-serif',
                  fontWeight: 900,
                  fontSize: 20,
                  fontVariantNumeric: 'tabular-nums',
                }}
              >
                {shownPct}%
              </span>
            </div>
          );
        });
      })()}

      {/* Compact legend pill top-right */}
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
          background: 'rgba(11, 18, 32, 0.80)',
          border: '1px solid rgba(56, 189, 248, 0.35)',
          backdropFilter: 'blur(12px)',
        }}
      >
        <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#10B981' }} />
        <span
          style={{
            color: '#E2E8F0',
            fontFamily: 'Inter, system-ui, sans-serif',
            fontWeight: 800,
            fontSize: 12,
            letterSpacing: '0.1em',
          }}
        >
          {title}
        </span>
      </div>
    </AbsoluteFill>
  );
};
