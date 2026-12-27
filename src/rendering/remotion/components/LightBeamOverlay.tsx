import React from 'react';
import { AbsoluteFill, Easing, interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';

export interface LightBeamSpec {
  trackId?: number;
  xPct: number;
  yPct: number;
  label?: string;
  shirtNo?: number | string | null;
  appearAtFrame?: number;
  beamWidthPx?: number; // Default 92px
  beamHeightPx?: number; // Default 340px
  color?: string; // Default gold/yellow '#FACC15'
  trajectory?: [number, number][];
}

export interface LightBeamOverlayProps {
  beams: LightBeamSpec[];
  startFrame?: number;
  durationFrames?: number;
  canvasW?: number;
  canvasH?: number;
}

const MAX_PILL_Y_PCT = 74;

const resolveBeamPos = (b: LightBeamSpec, frame: number): [number, number] => {
  if (Array.isArray(b.trajectory) && b.trajectory.length > 0) {
    const idx = Math.max(0, Math.min(b.trajectory.length - 1, Math.round(frame)));
    return [b.trajectory[idx][0], b.trajectory[idx][1]];
  }
  return [b.xPct, b.yPct];
};

/**
 * LightBeamOverlay (LiveTag Pro Vertical Yellow Spotlight Cylinder)
 *
 * Shines a tall translucent gold/yellow vertical light cylinder straight down onto a
 * highlighted player's ground ring with progressive `appearAtFrame` reveal timing.
 */
export const LightBeamOverlay: React.FC<LightBeamOverlayProps> = ({
  beams = [],
  startFrame = 0,
  durationFrames = 135,
  canvasW = 1920,
  canvasH = 1080,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const relFrame = frame - startFrame;
  if (relFrame < 0 || relFrame > durationFrames + 8) return null;
  if (beams.length === 0) return null;

  const fadeOut = interpolate(relFrame, [Math.max(10, durationFrames - 12), durationFrames], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const pulse = 0.5 + 0.5 * Math.sin(relFrame * 0.14);

  return (
    <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 52, opacity: fadeOut }}>
      {beams.map((b, idx) => {
        const appear = Math.max(0, b.appearAtFrame ?? 0);
        if (relFrame < appear) return null;

        const localF = relFrame - appear;
        const dropP = interpolate(localF, [0, 14], [0, 1], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: Easing.out(Easing.cubic),
        });
        const ringPop = spring({
          frame: localF,
          fps,
          config: { damping: 14, stiffness: 130, mass: 0.7 },
        });

        const [xp, yp] = resolveBeamPos(b, frame);
        const cx = (xp / 100) * canvasW;
        const cy = (yp / 100) * canvasH;
        const bw = b.beamWidthPx ?? 92;
        const bh = (b.beamHeightPx ?? 340) * dropP;
        const col = b.color || '#FACC15';

        const clampedPillYPct = Math.max(8, Math.min(MAX_PILL_Y_PCT, yp - 14));
        const pillX = Math.max(120, Math.min(canvasW - 120, cx));
        const pillY = (clampedPillYPct / 100) * canvasH;

        return (
          <React.Fragment key={`beam-${idx}`}>
            {/* Vertical translucent yellow spotlight cylinder */}
            <div
              style={{
                position: 'absolute',
                left: cx - bw * 0.5,
                top: cy - bh,
                width: bw,
                height: bh,
                background:
                  'linear-gradient(180deg, rgba(250, 204, 21, 0.0) 0%, rgba(250, 204, 21, 0.24) 48%, rgba(250, 204, 21, 0.54) 100%)',
                borderLeft: '1.5px solid rgba(250, 204, 21, 0.36)',
                borderRight: '1.5px solid rgba(250, 204, 21, 0.36)',
                boxShadow: '0 0 38px rgba(250, 204, 21, 0.28)',
                opacity: dropP,
              }}
            />

            {/* Glowing ground ellipse anchored directly beneath the beam */}
            <svg
              width={canvasW}
              height={canvasH}
              viewBox={`0 0 ${canvasW} ${canvasH}`}
              style={{ position: 'absolute', inset: 0, overflow: 'visible', opacity: dropP }}
            >
              <ellipse
                cx={cx}
                cy={cy}
                rx={(bw * 0.52 + pulse * 4) * Math.min(1, ringPop)}
                ry={(bw * 0.19 + pulse * 1.5) * Math.min(1, ringPop)}
                fill="rgba(250, 204, 21, 0.26)"
                stroke={col}
                strokeWidth={3.5}
              />
              <ellipse
                cx={cx}
                cy={cy}
                rx={bw * 0.34}
                ry={bw * 0.12}
                fill="none"
                stroke="#FFFFFF"
                strokeWidth={1.6}
              />
            </svg>

            {/* Compact label pill clamped above subtitle safe zone (yPct <= 78%) */}
            {b.label && (
              <div
                style={{
                  position: 'absolute',
                  left: pillX,
                  top: pillY,
                  transform: `translate(-50%, -50%) scale(${0.85 + 0.15 * Math.min(1, ringPop)})`,
                  opacity: dropP,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '6px 14px',
                  borderRadius: 999,
                  background: 'rgba(8, 13, 24, 0.94)',
                  border: `2px solid ${col}`,
                  color: '#FEF9C3',
                  fontFamily: 'Inter, system-ui, sans-serif',
                  fontWeight: 900,
                  fontSize: 16,
                  letterSpacing: '0.06em',
                  textTransform: 'uppercase',
                  whiteSpace: 'nowrap',
                  boxShadow: '0 8px 24px rgba(0,0,0,0.62)',
                }}
              >
                {b.shirtNo && String(b.shirtNo) !== '0' && (
                  <span
                    style={{
                      minWidth: 22,
                      height: 22,
                      padding: '0 5px',
                      borderRadius: '50%',
                      background: col,
                      color: '#0B1220',
                      fontSize: 13,
                      fontWeight: 900,
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}
                  >
                    {String(b.shirtNo)}
                  </span>
                )}
                <span>{b.label}</span>
              </div>
            )}
          </React.Fragment>
        );
      })}
    </AbsoluteFill>
  );
};
