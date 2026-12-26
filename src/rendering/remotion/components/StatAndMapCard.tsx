import React from 'react';
import { AbsoluteFill, Easing, interpolate, useCurrentFrame } from 'remotion';

export interface StatRowItem {
  label: string;
  value: string;
}

export interface MiniPassVector {
  x: number; // 0..100 WhoScored pitch X
  y: number; // 0..100 WhoScored pitch Y
  endX: number;
  endY: number;
  outcome: 'Successful' | 'Unsuccessful' | string;
  isLongBall?: boolean;
  isProgressive?: boolean;
}

export interface StatAndMapCardProps {
  playerName: string;
  teamName: string;
  shirtNo?: number | string | null;
  position?: string;
  headlineStatLabel: string;
  headlineStatValue: string;
  secondaryStats?: StatRowItem[];
  heatmap12x8?: number[][]; // 8 rows x 12 cols normalized [0..1]
  passMap?: MiniPassVector[];
  mode?: 'heatmap' | 'passmap' | 'both';
  accentColor?: string;
  startFrame?: number;
  durationFrames?: number;
}

const heatColor = (v: number): string => {
  const c = Math.max(0, Math.min(1, v));
  if (c < 0.08) return 'transparent';
  if (c < 0.35) return `rgba(34, 211, 238, ${(c * 1.15).toFixed(2)})`;
  if (c < 0.70) return `rgba(250, 204, 21, ${(0.35 + c * 0.55).toFixed(2)})`;
  return `rgba(239, 68, 68, ${(0.55 + c * 0.42).toFixed(2)})`;
};

const formatShirt = (n?: number | string | null): string | null => {
  if (n === undefined || n === null) return null;
  const s = String(n).trim();
  if (!s || s === '0' || s.toLowerCase() === 'null') return null;
  return s;
};

/**
 * StatAndMapCard
 *
 * Sleek broadcast lower-right glass card displaying a real WhoScored match stat
 * (e.g. `Long Balls Lost: 6/7 (86%)`) alongside a crisp 2D mini-pitch SVG rendering
 * either the player's 12x8 heatmap or pass map (with failed long balls highlighted).
 */
export const StatAndMapCard: React.FC<StatAndMapCardProps> = ({
  playerName,
  teamName,
  shirtNo,
  position,
  headlineStatLabel,
  headlineStatValue,
  secondaryStats = [],
  heatmap12x8,
  passMap = [],
  mode = 'both',
  accentColor = '#38BDF8',
  startFrame = 10,
  durationFrames = 320,
}) => {
  const frame = useCurrentFrame();
  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 12) return null;

  const slideIn = interpolate(relFrame, [0, 18], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });
  const fadeOut = interpolate(relFrame, [Math.max(19, durationFrames - 18), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const opacity = Math.min(slideIn, fadeOut);
  const translateX = (1 - slideIn) * 44;

  const shirt = formatShirt(shirtNo);
  const hasHeat = Array.isArray(heatmap12x8) && heatmap12x8.length > 0;
  const hasPasses = Array.isArray(passMap) && passMap.length > 0;
  const showHeat = hasHeat && (mode === 'heatmap' || mode === 'both');
  const showPasses = hasPasses && (mode === 'passmap' || mode === 'both');

  // Cap drawn pass vectors for visual clarity: prioritize long balls & progressive passes
  const prioritizedPasses = [...passMap]
    .sort((a, b) => Number(Boolean(b.isLongBall)) - Number(Boolean(a.isLongBall)))
    .slice(0, 18);

  const pitchW = 360;
  const pitchH = 216;

  // Normalize heatmap if values aren't already in [0, 1]
  let maxHeat = 1e-6;
  if (showHeat && heatmap12x8) {
    for (const row of heatmap12x8) {
      for (const val of row) {
        if (val > maxHeat) maxHeat = val;
      }
    }
  }

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 66 }}>
      <div
        style={{
          position: 'absolute',
          right: 48,
          bottom: 128, // Safely above 1080p bottom-center captions
          width: 404,
          borderRadius: 18,
          padding: 20,
          background: 'linear-gradient(155deg, rgba(11, 18, 32, 0.90) 0%, rgba(15, 23, 42, 0.84) 100%)',
          border: `1.5px solid rgba(148, 163, 184, 0.28)`,
          boxShadow: '0 24px 60px rgba(0,0,0,0.58), inset 0 1px 0 rgba(255,255,255,0.08)',
          backdropFilter: 'blur(18px)',
          opacity,
          transform: `translateX(${translateX.toFixed(1)}px)`,
          fontFamily: 'Inter, system-ui, sans-serif',
        }}
      >
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div
              style={{
                width: 40,
                height: 40,
                borderRadius: 10,
                background: `${accentColor}22`,
                border: `1.5px solid ${accentColor}`,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#F8FAFC',
                fontWeight: 900,
                fontSize: 18,
              }}
            >
              {shirt || playerName.slice(0, 1).toUpperCase()}
            </div>
            <div>
              <div style={{ color: '#F8FAFC', fontWeight: 900, fontSize: 19, letterSpacing: '0.01em', lineHeight: 1.1 }}>
                {playerName}
              </div>
              <div style={{ color: '#94A3B8', fontWeight: 700, fontSize: 11, letterSpacing: '0.1em', marginTop: 2 }}>
                {teamName.toUpperCase()}{position ? ` // ${position.toUpperCase()}` : ''}
              </div>
            </div>
          </div>
          <div
            style={{
              padding: '4px 9px',
              borderRadius: 6,
              background: 'rgba(239, 68, 68, 0.16)',
              border: '1px solid rgba(239, 68, 68, 0.45)',
              color: '#FCA5A5',
              fontSize: 10,
              fontWeight: 800,
              letterSpacing: '0.1em',
            }}
          >
            90-MIN
          </div>
        </div>

        {/* Headline Stat Callout */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '10px 14px',
            borderRadius: 11,
            background: 'rgba(239, 68, 68, 0.12)',
            border: '1px solid rgba(239, 68, 68, 0.35)',
            marginBottom: 14,
          }}
        >
          <span style={{ color: '#E2E8F0', fontSize: 12, fontWeight: 700, letterSpacing: '0.04em' }}>
            {headlineStatLabel}
          </span>
          <span style={{ color: '#F87171', fontSize: 19, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
            {headlineStatValue}
          </span>
        </div>

        {/* Mini 2D Pitch Heatmap + Pass Map SVG */}
        <div
          style={{
            borderRadius: 12,
            overflow: 'hidden',
            border: '1px solid rgba(255,255,255,0.14)',
            background: '#0F291E',
            marginBottom: secondaryStats.length > 0 ? 12 : 0,
          }}
        >
          <svg width={pitchW} height={pitchH} viewBox={`0 0 ${pitchW} ${pitchH}`} style={{ display: 'block', width: '100%', height: 'auto' }}>
            <defs>
              <filter id="heat-blur" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="11" />
              </filter>
              <marker id="pass-ok" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
                <path d="M 0 0 L 8 4 L 0 8 z" fill="#10B981" />
              </marker>
              <marker id="pass-fail" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto">
                <path d="M 0 0 L 8 4 L 0 8 z" fill="#EF4444" />
              </marker>
            </defs>

            {/* Alternating turf stripes */}
            {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => (
              <rect key={`stripe-${i}`} x={i * (pitchW / 8)} y={0} width={pitchW / 8} height={pitchH} fill={i % 2 === 0 ? '#0E2D20' : '#123526'} />
            ))}

            {/* 12x8 Heatmap layer */}
            {showHeat && heatmap12x8 && (
              <g filter="url(#heat-blur)" opacity={0.82}>
                {heatmap12x8.map((row, rIdx) => {
                  const rows = heatmap12x8.length;
                  const cols = row.length || 12;
                  const cw = pitchW / cols;
                  const ch = pitchH / rows;
                  return row.map((val, cIdx) => {
                    const norm = val / maxHeat;
                    if (norm < 0.08) return null;
                    return (
                      <rect
                        key={`hm-${rIdx}-${cIdx}`}
                        x={cIdx * cw}
                        y={(rows - 1 - rIdx) * ch}
                        width={cw + 2}
                        height={ch + 2}
                        fill={heatColor(norm)}
                      />
                    );
                  });
                })}
              </g>
            )}

            {/* Pitch markings */}
            <rect x={8} y={8} width={pitchW - 16} height={pitchH - 16} fill="none" stroke="rgba(255,255,255,0.42)" strokeWidth={1.3} />
            <line x1={pitchW / 2} y1={8} x2={pitchW / 2} y2={pitchH - 8} stroke="rgba(255,255,255,0.38)" strokeWidth={1.2} />
            <circle cx={pitchW / 2} cy={pitchH / 2} r={24} fill="none" stroke="rgba(255,255,255,0.38)" strokeWidth={1.2} />
            <rect x={8} y={pitchH * 0.23} width={pitchW * 0.145} height={pitchH * 0.54} fill="none" stroke="rgba(255,255,255,0.36)" strokeWidth={1.2} />
            <rect x={pitchW - 8 - pitchW * 0.145} y={pitchH * 0.23} width={pitchW * 0.145} height={pitchH * 0.54} fill="none" stroke="rgba(255,255,255,0.36)" strokeWidth={1.2} />

            {/* 2D Pass map arrows */}
            {showPasses &&
              prioritizedPasses.map((pm, idx) => {
                const stagger = 8 + idx * 2;
                const p = interpolate(relFrame, [stagger, stagger + 16], [0, 1], {
                  extrapolateLeft: 'clamp',
                  extrapolateRight: 'clamp',
                });
                const x1 = 8 + (pm.x / 100) * (pitchW - 16);
                const y1 = 8 + ((100 - pm.y) / 100) * (pitchH - 16);
                const x2 = 8 + (pm.endX / 100) * (pitchW - 16);
                const y2 = 8 + ((100 - pm.endY) / 100) * (pitchH - 16);
                const ok = String(pm.outcome).toLowerCase() === 'successful';
                const col = ok ? '#10B981' : '#EF4444';
                const isLong = Boolean(pm.isLongBall);
                return (
                  <g key={`pm-${idx}`} opacity={(isLong ? 0.96 : 0.42) * p}>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={x1 + (x2 - x1) * p}
                      y2={y1 + (y2 - y1) * p}
                      stroke={col}
                      strokeWidth={isLong ? 2.6 : 1.2}
                      strokeDasharray={!ok && isLong ? '5 4' : 'none'}
                      markerEnd={isLong ? (ok ? 'url(#pass-ok)' : 'url(#pass-fail)') : undefined}
                    />
                    {isLong && <circle cx={x1} cy={y1} r={2.8} fill="#FFFFFF" />}
                  </g>
                );
              })}
          </svg>
        </div>

        {/* Mini Legend + Secondary Stats */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: secondaryStats.length > 0 ? 10 : 0 }}>
          <div style={{ display: 'flex', gap: 12, fontSize: 10, fontWeight: 700, color: '#94A3B8', letterSpacing: '0.06em' }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <span style={{ width: 8, height: 2.5, background: '#10B981', borderRadius: 2 }} /> COMPLETE
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <span style={{ width: 8, height: 2.5, background: '#EF4444', borderRadius: 2 }} /> LONG BALL LOST
            </span>
          </div>
          <span style={{ color: '#64748B', fontSize: 10, fontWeight: 700, letterSpacing: '0.08em' }}>WHO SCORED</span>
        </div>

        {secondaryStats.length > 0 && (
          <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.min(3, secondaryStats.length)}, 1fr)`, gap: 8 }}>
            {secondaryStats.slice(0, 3).map((st, idx) => (
              <div
                key={`sec-st-${idx}`}
                style={{
                  padding: '8px 10px',
                  borderRadius: 9,
                  background: 'rgba(255,255,255,0.05)',
                  border: '1px solid rgba(255,255,255,0.08)',
                  textAlign: 'center',
                }}
              >
                <div style={{ color: '#F8FAFC', fontSize: 16, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                  {st.value}
                </div>
                <div style={{ color: '#94A3B8', fontSize: 10, fontWeight: 700, letterSpacing: '0.06em', marginTop: 2 }}>
                  {st.label}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </AbsoluteFill>
  );
};
