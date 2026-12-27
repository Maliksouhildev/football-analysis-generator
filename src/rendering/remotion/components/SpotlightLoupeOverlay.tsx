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

export interface LoupeTargetSpec {
  trackId?: number;
  xPct: number; // 0..100
  yPct: number; // 0..100
  label: string; // Compact short tag e.g. 'Valv', 'Cama', 'Tchou', 'Cucu'
  radiusPx?: number; // Default 96px on 1920x1080
  appearAtFrame?: number;
  borderColor?: string;
  trajectory?: [number, number][]; // Per-composition-frame [xPct, yPct]
  visibility?: number[]; // Per-composition-frame 0..1 fade-out on track loss / edge exit
}

export interface SpotlightLoupeOverlayProps {
  videoUrl?: string | null;
  freezeFrameUrl?: string | null;
  isFrozen?: boolean;
  targets: LoupeTargetSpec[]; // 1-2 tracked color lenses
  startFrame?: number;
  durationFrames?: number;
  dimBrightness?: number; // Default 0.68
  canvasW?: number;
  canvasH?: number;
}

const MAX_PILL_Y_PCT = 78;

const resolvePos = (t: LoupeTargetSpec, frame: number): [number, number] => {
  if (Array.isArray(t.trajectory) && t.trajectory.length > 0) {
    const idx = Math.max(0, Math.min(t.trajectory.length - 1, Math.round(frame)));
    return [t.trajectory[idx][0], t.trajectory[idx][1]];
  }
  return [t.xPct, t.yPct];
};

const resolveVisibility = (t: LoupeTargetSpec, frame: number): number => {
  if (Array.isArray(t.visibility) && t.visibility.length > 0) {
    const idx = Math.max(0, Math.min(t.visibility.length - 1, Math.round(frame)));
    return Math.max(0, Math.min(1, Number(t.visibility[idx] ?? 1)));
  }
  return 1;
};

const compactLoupeTag = (raw: string): string => {
  const s = (raw || '').trim();
  if (!s) return '';
  if (/^(?:a|an|the)\s+/i.test(s) || /\b(midfielder|forward|defender|goalkeeper|keeper|unknown|player)\b/i.test(s)) {
    return '';
  }
  const parts = s.replace(/#\d+|\([^)]*\)/g, '').trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '';
  const last = parts[parts.length - 1];
  return last.length > 10 ? `${last.slice(0, 5)}.` : last;
};

/**
 * SpotlightLoupeOverlay (LiveTag Pro Grayscale + Tracked Color Loupe)
 *
 * Desaturates and dims the full broadcast pitch (`grayscale(100%) brightness(0.68)`),
 * then composites 1-2 full-color circular clips (`clipPath: circle(r at x% y%)`)
 * tracked per-frame to player trajectories with crisp white rings & compact dark pills.
 */
export const SpotlightLoupeOverlay: React.FC<SpotlightLoupeOverlayProps> = ({
  videoUrl,
  freezeFrameUrl,
  isFrozen = false,
  targets = [],
  startFrame = 0,
  durationFrames = 180,
  dimBrightness = 0.68,
  canvasW = 1920,
  canvasH = 1080,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 8) return null;

  const activeTargets = targets.slice(0, 2);
  if (activeTargets.length === 0) return null;

  const fadeIn = interpolate(relFrame, [0, 12], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const fadeOut = interpolate(relFrame, [Math.max(13, durationFrames - 12), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const masterOpacity = Math.min(fadeIn, fadeOut);
  const useImg = Boolean(isFrozen && freezeFrameUrl);

  const renderMediaLayer = (style: React.CSSProperties) => {
    if (useImg && freezeFrameUrl) {
      return <Img src={freezeFrameUrl} style={{ width: '100%', height: '100%', objectFit: 'cover', ...style }} />;
    }
    if (videoUrl) {
      return <OffthreadVideo src={videoUrl} muted style={{ width: '100%', height: '100%', objectFit: 'cover', ...style }} />;
    }
    return null;
  };

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 42, opacity: masterOpacity }}>
      {/* Desaturated & dimmed full-pitch base */}
      <AbsoluteFill style={{ filter: `grayscale(100%) brightness(${dimBrightness.toFixed(2)})` }}>
        {renderMediaLayer({})}
      </AbsoluteFill>

      {/* 1-2 Full-color tracked circular lenses */}
      {activeTargets.map((t, idx) => {
        const appear = Math.max(0, t.appearAtFrame ?? idx * 8);
        if (relFrame < appear) return null;
        const vis = resolveVisibility(t, frame);
        if (vis <= 0.01) return null;
        const pop = spring({
          frame: Math.max(0, relFrame - appear),
          fps,
          config: { damping: 14, stiffness: 120, mass: 0.75 },
        });
        const [xp, yp] = resolvePos(t, frame);
        const radius = Math.max(48, Math.min(180, t.radiusPx ?? 96)) * Math.min(1, pop);
        const cx = (xp / 100) * canvasW;
        const cy = (yp / 100) * canvasH;
        const tag = compactLoupeTag(t.label);
        const ringColor = t.borderColor || '#FFFFFF';

        // Clamp pill strictly above bottom subtitle zone (yPct <= 78%)
        const rawPillYPct = yp - ((radius + 26) / canvasH) * 100;
        const clampedPillYPct = Math.max(8, Math.min(MAX_PILL_Y_PCT, rawPillYPct));
        const pillX = Math.max(110, Math.min(canvasW - 110, cx));
        const pillY = (clampedPillYPct / 100) * canvasH;

        const revealOpacity =
          interpolate(relFrame - appear, [0, 8], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
            easing: Easing.out(Easing.cubic),
          }) * vis;

        return (
          <React.Fragment key={`loupe-${idx}`}>
            {/* Full-color clipped video/frame lens */}
            <AbsoluteFill
              style={{
                clipPath: `circle(${radius.toFixed(1)}px at ${xp.toFixed(2)}% ${yp.toFixed(2)}%)`,
                opacity: revealOpacity,
              }}
            >
              {renderMediaLayer({})}
            </AbsoluteFill>

            {/* Crisp white circular lens border */}
            <svg
              width={canvasW}
              height={canvasH}
              viewBox={`0 0 ${canvasW} ${canvasH}`}
              style={{ position: 'absolute', inset: 0, overflow: 'visible', opacity: revealOpacity }}
            >
              <circle
                cx={cx}
                cy={cy}
                r={radius}
                fill="none"
                stroke="rgba(5, 9, 18, 0.75)"
                strokeWidth={7}
              />
              <circle
                cx={cx}
                cy={cy}
                r={radius}
                fill="none"
                stroke={ringColor}
                strokeWidth={3.2}
              />
            </svg>

            {/* Compact high-contrast black name pill (clamped yPct <= 78%) */}
            {tag && (
              <div
                style={{
                  position: 'absolute',
                  left: pillX,
                  top: pillY,
                  transform: `translate(-50%, -50%) scale(${0.85 + 0.15 * Math.min(1, pop)})`,
                  opacity: revealOpacity,
                  padding: '5px 13px',
                  borderRadius: 6,
                  background: 'rgba(6, 10, 18, 0.94)',
                  border: `1.8px solid ${ringColor}`,
                  color: '#FFFFFF',
                  fontFamily: 'Inter, system-ui, sans-serif',
                  fontWeight: 900,
                  fontSize: 16,
                  letterSpacing: '0.06em',
                  textTransform: 'uppercase',
                  whiteSpace: 'nowrap',
                  boxShadow: '0 8px 22px rgba(0,0,0,0.62)',
                }}
              >
                {tag}
              </div>
            )}
          </React.Fragment>
        );
      })}
    </AbsoluteFill>
  );
};
