import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  interpolate,
  OffthreadVideo,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import { PassNetworkOverlay, PassNetworkOverlayProps } from './PassNetworkOverlay';
import { GhostCounterfactualOverlay, GhostCounterfactualOverlayProps } from './GhostCounterfactualOverlay';
import { StatAndMapCard, StatAndMapCardProps } from './StatAndMapCard';

export interface DirectorSpotlightActor {
  xPct: number;
  yPct: number;
  label: string;
  shirtNo?: number | string | null;
  color?: string;
  role?: 'carrier' | 'presser' | 'receiver' | 'defender' | string;
}

export interface DirectorPressZoneSpec {
  carrierXPct: number;
  carrierYPct: number;
  carrierLabel: string;
  carrierShirtNo?: number | string | null;
  defenders: DirectorSpotlightActor[];
  polygonPct?: [number, number][];
  pressLabel?: string;
}

export interface DirectorBeatSegmentData {
  beatId: string;
  beatIndex: number;
  totalBeats: number;
  title: string;
  clock: string;
  playbackMode: 'speed_1.4x' | 'normal_1.0x' | 'slowmo_0.4x' | 'freeze';
  statBacking?: string;
  videoUrl: string; // clean raw sub-clip (already speed-ramped via ffmpeg)
  freezeFrameUrl?: string; // sharpest Laplacian frame for freeze beats
  freezeFrames?: number; // strictly <= 4.5s * fps
  durationInFrames: number;
  audioUrl?: string;
  visualLayers: string[];
  zoomTarget?: { xPct: number; yPct: number; maxScale?: number };
  spotlightActors?: DirectorSpotlightActor[];
  pressZone?: DirectorPressZoneSpec;
  passNetwork?: Omit<PassNetworkOverlayProps, 'startFrame' | 'durationFrames'>;
  ghostSimulation?: Omit<GhostCounterfactualOverlayProps, 'startFrame' | 'durationFrames'>;
  statAndMapCard?: Omit<StatAndMapCardProps, 'startFrame' | 'durationFrames'>;
}

const modeBadgeText = (mode: string): { text: string; color: string } => {
  if (mode === 'freeze') return { text: 'FREEZE BREAKDOWN', color: '#38BDF8' };
  if (mode === 'slowmo_0.4x') return { text: '0.4× SLOW-MO', color: '#10B981' };
  if (mode === 'speed_1.4x') return { text: '1.4× BUILD-UP', color: '#F59E0B' };
  return { text: '1.0× MATCH RECEIPT', color: '#A78BFA' };
};

const safeShirt = (n?: number | string | null): string | null => {
  if (n === undefined || n === null) return null;
  const s = String(n).trim();
  if (!s || s === '0' || s.toLowerCase() === 'null' || s.toLowerCase() === 'nan') return null;
  return s;
};

/**
 * DirectorBeatView
 *
 * Clean broadcast beat renderer driven directly by `director_storyboard.json` +
 * `tactical_analysis_enriched.json` + `match_dossier.json`.
 */
export const DirectorBeatView: React.FC<{ data: DirectorBeatSegmentData }> = ({ data }) => {
  const frame = useCurrentFrame();
  const { fps, width, height } = useVideoConfig();

  const dur = Math.max(1, data.durationInFrames);
  const layers = new Set(data.visualLayers || []);
  const isFreezeBeat = (data.playbackMode === 'freeze' || data.visualLayers?.includes('pass_network')) && Boolean(data.freezeFrameUrl);
  const maxFreezeF = Math.min(Math.round(fps * 4.5), Math.max(0, data.freezeFrames ?? Math.round(fps * 4.2)));
  const crossF = 12;

  // Smooth fade from sharpest freeze image into active slow-mo clip (never dead freeze > 4.5s!)
  const freezeOpacity = isFreezeBeat
    ? interpolate(frame, [Math.max(0, maxFreezeF - crossF), maxFreezeF], [1, 0], {
        extrapolateLeft: 'clamp',
        extrapolateRight: 'clamp',
      })
    : 0;
  const showFreezeOverlay = !isFreezeBeat || frame < maxFreezeF + 6;

  // Subtle Ken Burns zoom toward active focal point (clamped so no black edges reveal)
  let zoomScale = 1.0;
  let tx = 0;
  let ty = 0;
  if (layers.has('zoom_target') && data.zoomTarget) {
    const targetScale = Math.min(1.10, Math.max(1.02, data.zoomTarget.maxScale ?? 1.07));
    const zoomEnd = isFreezeBeat ? Math.max(24, maxFreezeF) : Math.min(dur, Math.round(fps * 5));
    const zp = interpolate(frame, [0, zoomEnd], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.inOut(Easing.cubic),
    });
    const release = isFreezeBeat
      ? interpolate(frame, [maxFreezeF, maxFreezeF + 28], [1, 0.35], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
        })
      : 1;
    zoomScale = 1.0 + (targetScale - 1.0) * zp * release;
    const txMax = (width * (zoomScale - 1.0)) * 0.5;
    const tyMax = (height * (zoomScale - 1.0)) * 0.5;
    const dx = ((data.zoomTarget.xPct - 50) / 100) * width;
    const dy = ((data.zoomTarget.yPct - 50) / 100) * height;
    const wPan = Math.min(1, (zoomScale - 1) / 0.14);
    tx = Math.max(-txMax, Math.min(txMax, -dx * wPan));
    ty = Math.max(-tyMax, Math.min(tyMax, -dy * wPan));
  }

  // Spotlight vignette when focal players exist
  const spotlightActive = layers.has('spotlight') && (data.spotlightActors?.length || 0) > 0;
  const spotActor = data.spotlightActors?.[0];
  const badge = modeBadgeText(data.playbackMode);

  // Subtle chapter card entrance
  const hudIn = interpolate(frame, [0, 14], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });

  return (
    <AbsoluteFill style={{ backgroundColor: '#05070a', overflow: 'hidden' }}>
      {/* Exact Kokoro TTS audio for this beat (never clipped/truncated) */}
      {data.audioUrl && (
        <Audio
          src={data.audioUrl}
          volume={1.0}
        />
      )}

      {/* Camera-transformed clean raw video + spatial overlays */}
      <AbsoluteFill
        style={{
          transform: `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${zoomScale.toFixed(5)})`,
          transformOrigin: '50% 50%',
        }}
      >
        {/* Clean raw broadcast footage (pre-warped to 1.4x / 1.0x / 0.4x slow-mo) */}
        <OffthreadVideo
          src={data.videoUrl}
          muted
          style={{ width: '100%', height: '100%', objectFit: 'cover' }}
        />

        {/* Sharpest Laplacian freeze image held <= 4.5s, then dissolved smoothly into 0.4x slow-mo */}
        {isFreezeBeat && data.freezeFrameUrl && freezeOpacity > 0.005 && (
          <AbsoluteFill style={{ opacity: freezeOpacity }}>
            <Img
              src={data.freezeFrameUrl}
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </AbsoluteFill>
        )}

        {/* Spotlight vignette focused cleanly on active carrier */}
        {spotlightActive && spotActor && (
          <AbsoluteFill
            style={{
              pointerEvents: 'none',
              background: `radial-gradient(ellipse 32% 38% at ${spotActor.xPct}% ${Math.max(10, spotActor.yPct - 6)}%, rgba(0,0,0,0) 0%, rgba(4,9,18,0.44) 100%)`,
              opacity: isFreezeBeat ? Math.max(0.25, freezeOpacity) : 0.72,
            }}
          />
        )}

        {/* Spotlight actor ground rings & crisp badges (zero "0" circles!) */}
        {spotlightActive && data.spotlightActors && !layers.has('pass_network') && !layers.has('ghost_simulation') && (
          <AbsoluteFill style={{ pointerEvents: 'none', opacity: isFreezeBeat ? Math.max(0.0, freezeOpacity) : 0.92 }}>
            <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ position: 'absolute', inset: 0 }}>
              {data.spotlightActors.map((a, idx) => {
                const ax = (a.xPct / 100) * width;
                const ay = (a.yPct / 100) * height;
                const col = a.color || (a.role === 'presser' ? '#EF4444' : '#38BDF8');
                const p = 0.5 + 0.5 * Math.sin((frame + idx * 9) * 0.14);
                return (
                  <g key={`spot-ring-${idx}`}>
                    <ellipse cx={ax} cy={ay} rx={38 + p * 4} ry={13 + p * 1.5} fill={`${col}24`} stroke={col} strokeWidth={3} />
                    <ellipse cx={ax} cy={ay} rx={24} ry={8} fill="none" stroke="rgba(255,255,255,0.55)" strokeWidth={1.5} />
                  </g>
                );
              })}
            </svg>
            {data.spotlightActors.map((a, idx) => {
              const ax = (a.xPct / 100) * width;
              const ay = (a.yPct / 100) * height;
              const col = a.color || (a.role === 'presser' ? '#EF4444' : '#38BDF8');
              const sNo = safeShirt(a.shirtNo);
              // Keep carrier badge cleanly below feet; stagger presser badges above/outward to prevent overlap
              const isCarrier = a.role === 'carrier';
              const badgeTop = isCarrier ? ay + 24 : ay - (idx % 2 === 1 ? 52 : 24);
              const badgeLeft = isCarrier ? ax : ax + (idx % 2 === 1 ? -46 : 46);
              return (
                <div
                  key={`spot-bdg-${idx}`}
                  style={{
                    position: 'absolute',
                    left: Math.max(120, Math.min(width - 120, badgeLeft)),
                    top: Math.max(70, Math.min(height - 150, badgeTop)),
                    transform: 'translate(-50%, 0)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                    padding: '4px 10px',
                    borderRadius: 999,
                    background: 'rgba(11,18,32,0.88)',
                    border: `1.5px solid ${col}`,
                    color: '#F8FAFC',
                    fontFamily: 'Inter, system-ui, sans-serif',
                    fontWeight: 800,
                    fontSize: 12,
                    letterSpacing: '0.05em',
                    whiteSpace: 'nowrap',
                    boxShadow: '0 6px 18px rgba(0,0,0,0.45)',
                  }}
                >
                  {sNo ? (
                    <span
                      style={{
                        minWidth: 19,
                        height: 19,
                        padding: '0 4px',
                        borderRadius: '50%',
                        background: col,
                        color: '#0B1220',
                        fontSize: 11,
                        fontWeight: 900,
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}
                    >
                      {sNo}
                    </span>
                  ) : (
                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: col }} />
                  )}
                  <span>{a.label.toUpperCase()}</span>
                </div>
              );
            })}
          </AbsoluteFill>
        )}

        {/* Pressing Zone polygon + opposing defender closing arrows */}
        {layers.has('press_zone') && data.pressZone && freezeOpacity > 0.02 && (
          <AbsoluteFill style={{ pointerEvents: 'none', opacity: freezeOpacity }}>
            <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ position: 'absolute', inset: 0 }}>
              <defs>
                <marker id="press-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 0 L 8 4 L 0 8 z" fill="#EF4444" />
                </marker>
              </defs>
              {data.pressZone.polygonPct && data.pressZone.polygonPct.length >= 3 && (
                <polygon
                  points={data.pressZone.polygonPct
                    .map(([x, y]) => `${((x / 100) * width).toFixed(1)},${((y / 100) * height).toFixed(1)}`)
                    .join(' ')}
                  fill="rgba(239, 68, 68, 0.14)"
                  stroke="rgba(239, 68, 68, 0.72)"
                  strokeWidth={2.4}
                  strokeDasharray="8 6"
                />
              )}
              {data.pressZone.defenders.map((d, i) => {
                const x1 = (d.xPct / 100) * width;
                const y1 = (d.yPct / 100) * height;
                const x2 = (data.pressZone!.carrierXPct / 100) * width;
                const y2 = (data.pressZone!.carrierYPct / 100) * height;
                const ang = Math.atan2(y2 - y1, x2 - x1);
                const len = Math.max(0, Math.hypot(x2 - x1, y2 - y1) - 42);
                const ex = x1 + Math.cos(ang) * len;
                const ey = y1 + Math.sin(ang) * len;
                const arrowP = interpolate(frame, [6 + i * 5, 28 + i * 5], [0, 1], {
                  extrapolateLeft: 'clamp',
                  extrapolateRight: 'clamp',
                });
                return (
                  <line
                    key={`pa-${i}`}
                    x1={x1}
                    y1={y1}
                    x2={x1 + (ex - x1) * arrowP}
                    y2={y1 + (ey - y1) * arrowP}
                    stroke="#EF4444"
                    strokeWidth={3.2}
                    strokeDasharray="9 7"
                    markerEnd="url(#press-arrow)"
                    opacity={0.92}
                  />
                );
              })}
            </svg>
          </AbsoluteFill>
        )}

        {/* Overlay 1: TacticAI Pass Network (anchored tightly during sharp freeze <= 4.5s, zero drift!) */}
        {layers.has('pass_network') && data.passNetwork && showFreezeOverlay && (
          <PassNetworkOverlay
            {...data.passNetwork}
            startFrame={0}
            durationFrames={Math.max(48, maxFreezeF + 8)}
            canvasW={width}
            canvasH={height}
          />
        )}

        {/* Overlay 2: Counterfactual Ghost Defender Slide (lives cleanly during freeze <= 4.5s) */}
        {layers.has('ghost_simulation') && data.ghostSimulation && showFreezeOverlay && (
          <GhostCounterfactualOverlay
            {...data.ghostSimulation}
            startFrame={0}
            durationFrames={Math.max(40, maxFreezeF + 8)}
            slideDelayFrames={14}
            slideDurationFrames={Math.max(36, Math.round(maxFreezeF * 0.50))}
            canvasW={width}
            canvasH={height}
          />
        )}
      </AbsoluteFill>

      {/* Overlay 3: Lower-right WhoScored Stat + Mini 2D Pitch Heatmap/Pass-Map Card (stationary HUD) */}
      {(layers.has('stat_card') || layers.has('heatmap_card')) && data.statAndMapCard && (
        <StatAndMapCard
          {...data.statAndMapCard}
          startFrame={10}
          durationFrames={Math.max(60, dur - 18)}
        />
      )}

      {/* Sleek stationary top-left chapter card */}
      <div
        style={{
          position: 'absolute',
          left: 44,
          top: 40,
          display: 'flex',
          flexDirection: 'column',
          gap: 6,
          opacity: hudIn,
          transform: `translateY(${(1 - hudIn) * -10}px)`,
          zIndex: 70,
          pointerEvents: 'none',
          fontFamily: 'Inter, system-ui, sans-serif',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span
            style={{
              padding: '4px 10px',
              borderRadius: 6,
              background: 'rgba(11, 18, 32, 0.88)',
              border: `1px solid ${badge.color}`,
              color: badge.color,
              fontSize: 11,
              fontWeight: 900,
              letterSpacing: '0.1em',
            }}
          >
            {badge.text}
          </span>
          <span
            style={{
              padding: '4px 9px',
              borderRadius: 6,
              background: 'rgba(11, 18, 32, 0.78)',
              border: '1px solid rgba(255,255,255,0.16)',
              color: '#E2E8F0',
              fontSize: 11,
              fontWeight: 800,
              letterSpacing: '0.08em',
            }}
          >
            {data.beatIndex}/{data.totalBeats} · {data.clock}
          </span>
        </div>
        <div
          style={{
            padding: '9px 16px',
            borderRadius: 10,
            background: 'rgba(11, 18, 32, 0.82)',
            border: '1px solid rgba(255,255,255,0.14)',
            backdropFilter: 'blur(12px)',
            boxShadow: '0 10px 28px rgba(0,0,0,0.40)',
          }}
        >
          <div style={{ color: '#F8FAFC', fontSize: 22, fontWeight: 900, letterSpacing: '0.01em' }}>
            {data.title}
          </div>
          {data.statBacking && (
            <div style={{ color: '#94A3B8', fontSize: 12, fontWeight: 700, letterSpacing: '0.05em', marginTop: 2 }}>
              {data.statBacking}
            </div>
          )}
        </div>
      </div>
    </AbsoluteFill>
  );
};
