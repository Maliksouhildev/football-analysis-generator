import React from 'react';
import {
  AbsoluteFill,
  Easing,
  Img,
  OffthreadVideo,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

export interface ParadoxStatChip {
  label: string;
  value: string;
  accentColor?: string;
}

export interface ParadoxHookIntroProps {
  homeTeam: string;
  awayTeam: string;
  scoreline?: string; // e.g. '1 - 2'
  paradoxHeadline: string; // e.g. 'REAL MADRID WON DESPITE 62% BARCELONA POSSESSION & 18 SHOTS'
  subtitle?: string;
  statChips?: ParadoxStatChip[];
  backgroundFrameUrl?: string | null;
  backgroundVideoUrl?: string | null;
  durationFrames?: number; // 10-14s (300-420f @ 30fps)
}

/**
 * ParadoxHookIntro (LiveTag Pro Broadcast Hook Intro)
 *
 * Eliminates dead 12s empty intro footage: slow Ken Burns zoom (`1.0 -> 1.12`) over a
 * darkened match frame with bold centered broadcast match card + paradox stat badges so
 * viewers are hooked from frame 0.
 */
export const ParadoxHookIntro: React.FC<ParadoxHookIntroProps> = ({
  homeTeam,
  awayTeam,
  scoreline = '',
  paradoxHeadline,
  subtitle = 'TACTICAL BREAKDOWN',
  statChips = [],
  backgroundFrameUrl,
  backgroundVideoUrl,
  durationFrames = 360,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const dur = Math.max(60, durationFrames);
  const kenBurnsScale = interpolate(frame, [0, dur], [1.0, 1.12], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const fadeOut = interpolate(frame, [Math.max(20, dur - 18), dur], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const titlePop = spring({
    frame,
    fps,
    config: { damping: 16, stiffness: 105, mass: 0.9 },
  });
  const paradoxSlide = interpolate(frame, [10, 28], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });

  return (
    <AbsoluteFill style={{ backgroundColor: '#050811', overflow: 'hidden', opacity: fadeOut, zIndex: 60 }}>
      {/* Ken Burns slow-zooming darkened match backdrop */}
      <AbsoluteFill
        style={{
          transform: `scale(${kenBurnsScale.toFixed(4)})`,
          filter: 'brightness(0.40) contrast(1.08) saturate(0.75)',
        }}
      >
        {backgroundFrameUrl ? (
          <Img src={backgroundFrameUrl} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : backgroundVideoUrl ? (
          <OffthreadVideo src={backgroundVideoUrl} muted style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : null}
      </AbsoluteFill>

      {/* Deep cinematic radial vignette */}
      <AbsoluteFill
        style={{
          background:
            'radial-gradient(ellipse 75% 68% at 50% 45%, rgba(11, 18, 32, 0.35) 0%, rgba(5, 8, 17, 0.88) 100%)',
        }}
      />

      {/* Centered Broadcast Title Card + Paradox Hook Badge */}
      <AbsoluteFill
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '0 120px 90px 120px',
          fontFamily: 'Inter, system-ui, sans-serif',
        }}
      >
        {/* Top eyebrow tag */}
        <div
          style={{
            padding: '7px 20px',
            borderRadius: 999,
            background: 'rgba(250, 204, 21, 0.16)',
            border: '1.5px solid rgba(250, 204, 21, 0.85)',
            color: '#FDE047',
            fontSize: 15,
            fontWeight: 900,
            letterSpacing: '0.2em',
            textTransform: 'uppercase',
            marginBottom: 22,
            opacity: Math.min(1, titlePop),
            transform: `translateY(${((1 - Math.min(1, titlePop)) * -18).toFixed(1)}px)`,
          }}
        >
          {subtitle}
        </div>

        {/* Bold Matchup Header */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 28,
            transform: `scale(${0.92 + 0.08 * Math.min(1, titlePop)})`,
            opacity: Math.min(1, titlePop),
          }}
        >
          <span
            style={{
              color: '#F8FAFC',
              fontSize: 64,
              fontWeight: 900,
              letterSpacing: '0.04em',
              textTransform: 'uppercase',
              textShadow: '0 10px 32px rgba(0,0,0,0.75)',
            }}
          >
            {homeTeam}
          </span>
          <span
            style={{
              padding: '8px 22px',
              borderRadius: 12,
              background: 'rgba(15, 23, 42, 0.92)',
              border: '2px solid rgba(56, 189, 248, 0.7)',
              color: '#38BDF8',
              fontSize: scoreline ? 42 : 30,
              fontWeight: 900,
              letterSpacing: '0.08em',
            }}
          >
            {scoreline || 'VS'}
          </span>
          <span
            style={{
              color: '#F8FAFC',
              fontSize: 64,
              fontWeight: 900,
              letterSpacing: '0.04em',
              textTransform: 'uppercase',
              textShadow: '0 10px 32px rgba(0,0,0,0.75)',
            }}
          >
            {awayTeam}
          </span>
        </div>

        {/* Key Paradox Stat Callout Card */}
        <div
          style={{
            marginTop: 30,
            maxWidth: 1180,
            padding: '20px 34px',
            borderRadius: 16,
            background: 'rgba(8, 13, 24, 0.88)',
            border: '1.5px solid rgba(248, 250, 252, 0.22)',
            backdropFilter: 'blur(14px)',
            boxShadow: '0 22px 48px rgba(0,0,0,0.6)',
            textAlign: 'center',
            opacity: paradoxSlide,
            transform: `translateY(${((1 - paradoxSlide) * 24).toFixed(1)}px)`,
          }}
        >
          <div
            style={{
              color: '#F8FAFC',
              fontSize: 28,
              fontWeight: 800,
              lineHeight: 1.32,
              letterSpacing: '0.01em',
            }}
          >
            {paradoxHeadline}
          </div>

          {statChips.length > 0 && (
            <div
              style={{
                marginTop: 18,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 18,
                flexWrap: 'wrap',
              }}
            >
              {statChips.slice(0, 4).map((ch, idx) => {
                const accent = ch.accentColor || '#38BDF8';
                return (
                  <div
                    key={`chip-${idx}`}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 10,
                      padding: '8px 18px',
                      borderRadius: 999,
                      background: 'rgba(15, 23, 42, 0.92)',
                      border: `1.5px solid ${accent}`,
                    }}
                  >
                    <span style={{ color: '#94A3B8', fontSize: 13, fontWeight: 800, letterSpacing: '0.08em', textTransform: 'uppercase' }}>
                      {ch.label}
                    </span>
                    <span style={{ color: accent, fontSize: 20, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                      {ch.value}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
