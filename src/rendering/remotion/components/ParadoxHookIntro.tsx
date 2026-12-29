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
  durationFrames?: number; // Hard cap <= 10.0s (<= 300f @ 30fps)
}

/**
 * ParadoxHookIntro (Moving-Footage Lower-Third Broadcast Hook)
 *
 * Plays crisp full-bleed moving highlight/build-up footage underneath a sleek dark-glass
 * lower-third title card (2.0s–2.5s tight hook; ZERO static dark wall and ZERO dip-to-black!).
 */
export const ParadoxHookIntro: React.FC<ParadoxHookIntroProps> = ({
  homeTeam,
  awayTeam,
  scoreline = '',
  paradoxHeadline,
  subtitle = 'LE COACH · TACTICAL BREAKDOWN',
  statChips = [],
  backgroundFrameUrl,
  backgroundVideoUrl,
  durationFrames = 72,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const dur = Math.max(30, Math.min(Math.round(fps * 10.0), durationFrames));
  // Fade ONLY the HUD card out at the end — NEVER dip the underlying moving video to black!
  const hudFadeOut = interpolate(frame, [Math.max(12, dur - 8), dur], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const slidePop = spring({
    frame,
    fps,
    config: { damping: 16, stiffness: 120, mass: 0.8 },
  });
  const slideP = Math.min(1, slidePop) * hudFadeOut;
  const chipAlpha =
    interpolate(frame, [6, 16], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.out(Easing.cubic),
    }) * hudFadeOut;

  return (
    <AbsoluteFill style={{ overflow: 'hidden', zIndex: 60, pointerEvents: 'none' }}>
      {/* Crisp moving football footage full-bleed (video first; frame fallback only if missing) */}
      <AbsoluteFill style={{ filter: 'brightness(0.94) contrast(1.04) saturate(1.06)' }}>
        {backgroundVideoUrl ? (
          <OffthreadVideo src={backgroundVideoUrl} muted style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : backgroundFrameUrl ? (
          <Img src={backgroundFrameUrl} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : null}
      </AbsoluteFill>

      {/* Subtle bottom gradient scrim ONLY behind lower-third card (top 60% pitch stays wide open!) */}
      <AbsoluteFill
        style={{
          opacity: hudFadeOut,
          background:
            'linear-gradient(180deg, rgba(4,8,16,0.0) 0%, rgba(4,8,16,0.0) 52%, rgba(4,8,16,0.68) 78%, rgba(4,8,16,0.88) 100%)',
        }}
      />

      {/* Top-center compact eyebrow pill */}
      <div
        style={{
          position: 'absolute',
          top: 26,
          left: '50%',
          transform: `translate(-50%, ${((1 - Math.min(1, slidePop)) * -14).toFixed(1)}px)`,
          opacity: slideP,
          padding: '6px 18px',
          borderRadius: 999,
          background: 'rgba(8, 13, 24, 0.84)',
          border: '1.5px solid rgba(250, 204, 21, 0.88)',
          backdropFilter: 'blur(12px)',
          color: '#FDE047',
          fontFamily: 'Inter, system-ui, sans-serif',
          fontSize: 13,
          fontWeight: 900,
          letterSpacing: '0.18em',
          textTransform: 'uppercase',
          boxShadow: '0 8px 24px rgba(0,0,0,0.45)',
        }}
      >
        {subtitle}
      </div>

      {/* Sleek Dark-Glass Lower-Third Match Thesis Card (clears bottom subtitles) */}
      <div
        style={{
          position: 'absolute',
          left: '50%',
          bottom: 126,
          width: '84%',
          maxWidth: 1460,
          transform: `translate(-50%, ${((1 - Math.min(1, slidePop)) * 28).toFixed(1)}px)`,
          opacity: slideP,
          padding: '18px 28px',
          borderRadius: 16,
          background: 'rgba(8, 13, 24, 0.82)',
          border: '1.5px solid rgba(248, 250, 252, 0.22)',
          backdropFilter: 'blur(16px)',
          boxShadow: '0 18px 44px rgba(0,0,0,0.58)',
          fontFamily: 'Inter, system-ui, sans-serif',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 28,
        }}
      >
        {/* Left: Compact Matchup + Score */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexShrink: 0 }}>
          <span style={{ color: '#F8FAFC', fontSize: 28, fontWeight: 900, letterSpacing: '0.03em', textTransform: 'uppercase' }}>
            {homeTeam}
          </span>
          <span
            style={{
              padding: '4px 12px',
              borderRadius: 8,
              background: 'rgba(15, 23, 42, 0.92)',
              border: '1.5px solid rgba(56, 189, 248, 0.78)',
              color: '#38BDF8',
              fontSize: scoreline ? 24 : 18,
              fontWeight: 900,
              letterSpacing: '0.06em',
            }}
          >
            {scoreline || 'VS'}
          </span>
          <span style={{ color: '#F8FAFC', fontSize: 28, fontWeight: 900, letterSpacing: '0.03em', textTransform: 'uppercase' }}>
            {awayTeam}
          </span>
        </div>

        {/* Center divider */}
        <div style={{ width: 1.5, height: 54, background: 'rgba(148, 163, 184, 0.30)', flexShrink: 0 }} />

        {/* Right: Thesis Headline + Stat Chips */}
        <div style={{ flex: 1, minWidth: 0 }}>
          <div
            style={{
              color: '#F8FAFC',
              fontSize: 21,
              fontWeight: 800,
              lineHeight: 1.24,
              letterSpacing: '0.005em',
            }}
          >
            {paradoxHeadline}
          </div>
          {statChips.length > 0 && (
            <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', opacity: chipAlpha }}>
              {statChips.slice(0, 4).map((ch, idx) => {
                const accent = ch.accentColor || '#38BDF8';
                return (
                  <div
                    key={`chip-${idx}`}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 7,
                      padding: '4px 12px',
                      borderRadius: 999,
                      background: 'rgba(15, 23, 42, 0.90)',
                      border: `1px solid ${accent}`,
                    }}
                  >
                    <span style={{ color: '#94A3B8', fontSize: 11, fontWeight: 800, letterSpacing: '0.08em', textTransform: 'uppercase' }}>
                      {ch.label}
                    </span>
                    <span style={{ color: accent, fontSize: 14, fontWeight: 900, fontVariantNumeric: 'tabular-nums' }}>
                      {ch.value}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </AbsoluteFill>
  );
};
