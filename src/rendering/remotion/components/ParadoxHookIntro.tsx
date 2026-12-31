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
import { DK_COLORS } from './DkFalconPitchOverlay';

export interface ParadoxStatChip {
  label: string;
  value: string;
  accentColor?: string;
}

export type TacticalActionType =
  | 'goal'
  | 'build_up_break'
  | 'pressing_trap'
  | 'defensive_recovery'
  | 'chance_created';

const ACTION_BADGE_MAP: Record<TacticalActionType, string> = {
  goal: 'KEY GOAL',
  build_up_break: 'BUILD-UP PROGRESSION',
  pressing_trap: 'PRESSING TRAP',
  defensive_recovery: 'DEFENSIVE STOP',
  chance_created: 'BIG CHANCE CREATED',
};

export interface ParadoxHookIntroProps {
  homeTeam: string;
  awayTeam: string;
  scoreline?: string;
  actionType?: TacticalActionType;
  isGoal?: boolean;
  paradoxHeadline: string;
  subtitle?: string;
  statChips?: ParadoxStatChip[];
  backgroundFrameUrl?: string | null;
  backgroundVideoUrl?: string | null;
  durationFrames?: number;
}

/**
 * ParadoxHookIntro — Clean Upper-Third DK FALCON Editorial Hook
 *
 * Plays full-bleed moving football footage with a phone-readable upper-third editorial title
 * supporting BOTH goals (`87' WINNER`) and non-goal tactical sequences (`BUILD-UP PROGRESSION`,
 * `PRESSING TRAP`, `DEFENSIVE STOP`, `BIG CHANCE CREATED`), completely clear of bottom subtitles.
 */
export const ParadoxHookIntro: React.FC<ParadoxHookIntroProps> = ({
  scoreline = '',
  actionType = 'goal',
  isGoal,
  paradoxHeadline,
  subtitle = 'TACTICAL BREAKDOWN',
  backgroundFrameUrl,
  backgroundVideoUrl,
  durationFrames = 75,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const dur = Math.max(30, Math.min(Math.round(fps * 10.0), durationFrames));
  const hudFadeOut = interpolate(frame, [Math.max(12, dur - 9), dur], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.inOut(Easing.quad),
  });

  const enterSpring = spring({
    frame,
    fps,
    config: { damping: 18, stiffness: 120, mass: 0.85 },
  });
  const enterP = Math.min(1, enterSpring);
  const opacity = enterP * hudFadeOut;

  const resolvedIsGoal = isGoal ?? actionType === 'goal';
  const defaultBadge = ACTION_BADGE_MAP[actionType] || (resolvedIsGoal ? 'KEY GOAL' : 'TACTICAL SEQUENCE');
  const safeBadge =
    !resolvedIsGoal && /\bWINNER\b/i.test(scoreline || '')
      ? defaultBadge
      : scoreline || defaultBadge;

  // Compact eyebrow: e.g. "28' · BUILD-UP PROGRESSION · EL CLÁSICO" or "87' WINNER · EL CLÁSICO"
  const cleanSub = (subtitle || 'TACTICAL BREAKDOWN').replace(/\s*·\s*TACTICAL BREAKDOWN/i, '').trim();
  const eyebrow = safeBadge && cleanSub ? `${safeBadge} · ${cleanSub}` : safeBadge || cleanSub;

  return (
    <AbsoluteFill style={{ overflow: 'hidden', zIndex: 60, pointerEvents: 'none' }}>
      {/* Full-bleed moving football footage */}
      <AbsoluteFill style={{ filter: 'brightness(0.92) contrast(1.04) saturate(1.05)' }}>
        {backgroundVideoUrl ? (
          <OffthreadVideo src={backgroundVideoUrl} muted style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : backgroundFrameUrl ? (
          <Img src={backgroundFrameUrl} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : null}
      </AbsoluteFill>

      {/* Soft upper-middle gradient scrim (keeps top scoreboard/LED boards & bottom subtitle zone 100% clean) */}
      <AbsoluteFill
        style={{
          opacity: hudFadeOut,
          background:
            'linear-gradient(180deg, rgba(4,8,14,0.28) 0%, rgba(4,8,14,0.68) 22%, rgba(4,8,14,0.42) 40%, rgba(4,8,14,0.0) 56%, rgba(4,8,14,0.0) 100%)',
        }}
      />

      {/* Crisp Phone-Readable Upper-Middle Safe-Zone Editorial Title (never crowds top scoreboard or stadium LED boards) */}
      <div
        style={{
          position: 'absolute',
          top: '18.5%',
          left: '50%',
          width: '86%',
          maxWidth: 1480,
          transform: `translate(-50%, ${((1 - enterP) * -18).toFixed(1)}px)`,
          opacity,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          textAlign: 'center',
          gap: 10,
          fontFamily: 'Inter, Montserrat, system-ui, sans-serif',
        }}
      >
        <div
          style={{
            color: DK_COLORS.yellow,
            fontSize: 22,
            fontWeight: 900,
            letterSpacing: '0.22em',
            textTransform: 'uppercase',
            textShadow: '0 2px 14px rgba(0, 0, 0, 0.92), 0 0 18px rgba(238, 255, 65, 0.45)',
          }}
        >
          {eyebrow}
        </div>
        <div
          style={{
            color: DK_COLORS.white,
            fontSize: 48,
            fontWeight: 900,
            lineHeight: 1.08,
            letterSpacing: '0.03em',
            textTransform: 'uppercase',
            textShadow: '0 4px 22px rgba(0, 0, 0, 0.95)',
            maxWidth: 1220,
          }}
        >
          {paradoxHeadline}
        </div>
        {/* Sleek luminous lemon-yellow accent rule */}
        <div
          style={{
            width: Math.round(140 * enterP),
            height: 3.5,
            borderRadius: 999,
            background: DK_COLORS.yellow,
            boxShadow: '0 0 16px rgba(238, 255, 65, 0.75)',
            marginTop: 4,
          }}
        />
      </div>
    </AbsoluteFill>
  );
};
