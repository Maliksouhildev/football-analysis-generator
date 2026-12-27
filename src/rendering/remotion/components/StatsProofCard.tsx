import React from 'react';
import { AbsoluteFill, Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';

export interface StatsProofPassVector {
  x: number;
  y: number;
  endX: number;
  endY: number;
  outcome: string;
  isLongBall?: boolean;
  isProgressive?: boolean;
}

export interface TeamComparisonRow {
  label: string;
  homeValue: string;
  awayValue: string;
  homeNumeric: number;
  awayNumeric: number;
}

export interface FeaturedPlayerProof {
  playerName: string;
  teamName: string;
  shirtNo?: number | string | null;
  position?: string;
  headlineStatLabel: string;
  headlineStatValue: string;
  heatmap12x8?: number[][];
  passMap?: StatsProofPassVector[];
}

export interface StatsProofCardProps {
  title?: string;
  homeTeam: string;
  awayTeam: string;
  scoreline?: string;
  homeColor?: string;
  awayColor?: string;
  comparisonRows: TeamComparisonRow[];
  featuredPlayer?: FeaturedPlayerProof | null;
  startFrame?: number;
  durationFrames?: number;
}

/**
 * StatsProofCard (Full-Screen Sofascore-Style Broadcast Proof Card)
 *
 * Always renders over a heavily dimmed & frosted full-screen backdrop so statistical
 * evidence NEVER clashes with unrelated close-up player footage.
 */
export const StatsProofCard: React.FC<StatsProofCardProps> = ({
  title = 'MATCH TELEMETRY PROOF',
  homeTeam,
  awayTeam,
  scoreline = '',
  homeColor = '#A855F7',
  awayColor = '#38BDF8',
  comparisonRows = [],
  featuredPlayer,
  startFrame = 0,
  durationFrames = 300,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 8) return null;

  const cardPop = spring({
    frame: relFrame,
    fps,
    config: { damping: 16, stiffness: 110, mass: 0.85 },
  });
  const fadeOut = interpolate(relFrame, [Math.max(18, durationFrames - 16), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const opacity = Math.min(Math.min(1, cardPop), fadeOut);

  const pitchW = 460;
  const pitchH = 290;
  const rows = comparisonRows.slice(0, 8);
  const hasPlayerPanel = Boolean(featuredPlayer);

  return (
    <AbsoluteFill
      style={{
        pointerEvents: 'none',
        zIndex: 66,
        opacity,
        background: 'radial-gradient(ellipse 90% 85% at 50% 45%, rgba(11, 18, 32, 0.86) 0%, rgba(4, 7, 15, 0.95) 100%)',
        backdropFilter: 'blur(12px)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '64px 96px 150px 96px',
        fontFamily: 'Inter, system-ui, sans-serif',
      }}
    >
      {/* Header Bar */}
      <div
        style={{
          width: '100%',
          maxWidth: 1460,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: 22,
          padding: '16px 28px',
          borderRadius: 16,
          background: 'rgba(15, 23, 42, 0.88)',
          border: '1px solid rgba(148, 163, 184, 0.24)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <span style={{ width: 14, height: 14, borderRadius: '50%', background: homeColor }} />
          <span style={{ color: '#F8FAFC', fontSize: 28, fontWeight: 900, textTransform: 'uppercase' }}>{homeTeam}</span>
        </div>

        <div style={{ textAlign: 'center' }}>
          <div style={{ color: '#94A3B8', fontSize: 12, fontWeight: 900, letterSpacing: '0.18em' }}>{title}</div>
          {scoreline && (
            <div style={{ color: '#F8FAFC', fontSize: 32, fontWeight: 900, letterSpacing: '0.08em', marginTop: 2 }}>
              {scoreline}
            </div>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <span style={{ color: '#F8FAFC', fontSize: 28, fontWeight: 900, textTransform: 'uppercase' }}>{awayTeam}</span>
          <span style={{ width: 14, height: 14, borderRadius: '50%', background: awayColor }} />
        </div>
      </div>

      {/* Main Two-Column Proof Layout */}
      <div
        style={{
          width: '100%',
          maxWidth: 1460,
          display: 'flex',
          gap: 28,
          alignItems: 'stretch',
          transform: `translateY(${((1 - Math.min(1, cardPop)) * 22).toFixed(1)}px)`,
        }}
      >
        {/* Left: Sofascore-Style Team Comparison Bars */}
        <div
          style={{
            flex: hasPlayerPanel ? 1.15 : 1,
            padding: '24px 28px',
            borderRadius: 18,
            background: 'rgba(11, 18, 32, 0.92)',
            border: '1px solid rgba(148, 163, 184, 0.22)',
            display: 'flex',
            flexDirection: 'column',
            gap: 16,
            boxShadow: '0 22px 50px rgba(0,0,0,0.55)',
          }}
        >
          {rows.map((row, idx) => {
            const barP = interpolate(relFrame, [8 + idx * 4, 28 + idx * 4], [0, 1], {
              extrapolateLeft: 'clamp',
              extrapolateRight: 'clamp',
              easing: Easing.out(Easing.cubic),
            });
            const tot = Math.max(1e-3, row.homeNumeric + row.awayNumeric);
            const hShare = (row.homeNumeric / tot) * 100 * barP;
            const aShare = (row.awayNumeric / tot) * 100 * barP;
            return (
              <div key={`cmp-${idx}`}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
                  <span style={{ color: '#F8FAFC', fontSize: 20, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                    {row.homeValue}
                  </span>
                  <span style={{ color: '#94A3B8', fontSize: 13, fontWeight: 800, letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                    {row.label}
                  </span>
                  <span style={{ color: '#F8FAFC', fontSize: 20, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                    {row.awayValue}
                  </span>
                </div>
                <div style={{ display: 'flex', gap: 6, height: 10 }}>
                  <div style={{ flex: 1, background: 'rgba(148,163,184,0.16)', borderRadius: 999, overflow: 'hidden', display: 'flex', justifyContent: 'flex-end' }}>
                    <div style={{ width: `${Math.min(100, hShare * 1.4).toFixed(1)}%`, height: '100%', background: homeColor, borderRadius: 999 }} />
                  </div>
                  <div style={{ flex: 1, background: 'rgba(148,163,184,0.16)', borderRadius: 999, overflow: 'hidden' }}>
                    <div style={{ width: `${Math.min(100, aShare * 1.4).toFixed(1)}%`, height: '100%', background: awayColor, borderRadius: 999 }} />
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Right: Featured Player Heatmap + Pass-Map Proof Panel */}
        {featuredPlayer && (
          <div
            style={{
              flex: 0.85,
              padding: '24px 26px',
              borderRadius: 18,
              background: 'rgba(11, 18, 32, 0.92)',
              border: '1px solid rgba(56, 189, 248, 0.35)',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
              boxShadow: '0 22px 50px rgba(0,0,0,0.55)',
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14 }}>
                {featuredPlayer.shirtNo && String(featuredPlayer.shirtNo) !== '0' && (
                  <div
                    style={{
                      width: 44,
                      height: 44,
                      borderRadius: 12,
                      background: 'rgba(56, 189, 248, 0.16)',
                      border: '1.5px solid #38BDF8',
                      color: '#38BDF8',
                      fontSize: 20,
                      fontWeight: 900,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}
                  >
                    {String(featuredPlayer.shirtNo)}
                  </div>
                )}
                <div>
                  <div style={{ color: '#F8FAFC', fontSize: 22, fontWeight: 900 }}>{featuredPlayer.playerName}</div>
                  <div style={{ color: '#94A3B8', fontSize: 13, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                    {featuredPlayer.teamName} {featuredPlayer.position ? `· ${featuredPlayer.position}` : ''}
                  </div>
                </div>
              </div>

              <div
                style={{
                  padding: '12px 16px',
                  borderRadius: 12,
                  background: 'rgba(239, 68, 68, 0.14)',
                  border: '1px solid rgba(239, 68, 68, 0.42)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'baseline',
                  marginBottom: 16,
                }}
              >
                <span style={{ color: '#CBD5E1', fontSize: 13, fontWeight: 800, letterSpacing: '0.08em', textTransform: 'uppercase' }}>
                  {featuredPlayer.headlineStatLabel}
                </span>
                <span style={{ color: '#FCA5A5', fontSize: 24, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                  {featuredPlayer.headlineStatValue}
                </span>
              </div>
            </div>

            {/* 2D Pitch Heatmap + Pass Map SVG */}
            <div style={{ borderRadius: 12, overflow: 'hidden', border: '1px solid rgba(255,255,255,0.16)', background: '#0E2D1E' }}>
              <svg width="100%" viewBox={`0 0 ${pitchW} ${pitchH}`} style={{ display: 'block' }}>
                <defs>
                  <filter id="sp-heat-blur" x="-30%" y="-30%" width="160%" height="160%">
                    <feGaussianBlur stdDeviation="11" />
                  </filter>
                  <marker id="sp-arr-ok" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
                    <path d="M 0 0 L 8 4 L 0 8 z" fill="#10B981" />
                  </marker>
                  <marker id="sp-arr-bad" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
                    <path d="M 0 0 L 8 4 L 0 8 z" fill="#EF4444" />
                  </marker>
                </defs>
                <rect x={0} y={0} width={pitchW} height={pitchH} fill="#0F3422" />
                <g stroke="rgba(255,255,255,0.34)" strokeWidth={1.3} fill="none">
                  <rect x={10} y={10} width={pitchW - 20} height={pitchH - 20} />
                  <line x1={pitchW / 2} y1={10} x2={pitchW / 2} y2={pitchH - 10} />
                  <circle cx={pitchW / 2} cy={pitchH / 2} r={34} />
                  <rect x={10} y={pitchH * 0.24} width={62} height={pitchH * 0.52} />
                  <rect x={pitchW - 72} y={pitchH * 0.24} width={62} height={pitchH * 0.52} />
                </g>

                {featuredPlayer.heatmap12x8 && (
                  <g filter="url(#sp-heat-blur)">
                    {featuredPlayer.heatmap12x8.map((row, r) =>
                      row.map((val, c) => {
                        if (val <= 0.08) return null;
                        const cx = 10 + ((c + 0.5) / 12) * (pitchW - 20);
                        const cy = 10 + ((r + 0.5) / 8) * (pitchH - 20);
                        const fill = val > 0.72 ? '#EF4444' : val > 0.42 ? '#F59E0B' : '#22C55E';
                        return <circle key={`sh-${r}-${c}`} cx={cx} cy={cy} r={16 + val * 14} fill={fill} opacity={0.22 + val * 0.55} />;
                      })
                    )}
                  </g>
                )}

                {featuredPlayer.passMap &&
                  featuredPlayer.passMap.slice(0, 18).map((pv, i) => {
                    const x1 = 10 + (pv.x / 100) * (pitchW - 20);
                    const y1 = 10 + ((100 - pv.y) / 100) * (pitchH - 20);
                    const x2 = 10 + (pv.endX / 100) * (pitchW - 20);
                    const y2 = 10 + ((100 - pv.endY) / 100) * (pitchH - 20);
                    const ok = pv.outcome === 'Successful';
                    return (
                      <line
                        key={`spm-${i}`}
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={ok ? '#10B981' : '#EF4444'}
                        strokeWidth={pv.isLongBall ? 2.4 : 1.5}
                        strokeDasharray={ok ? undefined : '5 4'}
                        markerEnd={ok ? 'url(#sp-arr-ok)' : 'url(#sp-arr-bad)'}
                        opacity={0.9}
                      />
                    );
                  })}
              </svg>
            </div>
          </div>
        )}
      </div>
    </AbsoluteFill>
  );
};
