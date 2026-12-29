import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  interpolate,
  OffthreadVideo,
  Sequence,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import { PassNetworkOverlay, PassNetworkOverlayProps } from './PassNetworkOverlay';
import { GhostCounterfactualOverlay, GhostCounterfactualOverlayProps } from './GhostCounterfactualOverlay';
import { StatAndMapCard, StatAndMapCardProps } from './StatAndMapCard';
import { SpotlightLoupeOverlay, SpotlightLoupeOverlayProps } from './SpotlightLoupeOverlay';
import { StructureGeometryOverlay, StructureGeometryOverlayProps } from './StructureGeometryOverlay';
import { LightBeamOverlay, LightBeamOverlayProps } from './LightBeamOverlay';
import { ParadoxHookIntro, ParadoxHookIntroProps } from './ParadoxHookIntro';
import { StatsProofCard, StatsProofCardProps } from './StatsProofCard';

export interface DirectorSpotlightActor {
  trackId?: number;
  xPct: number;
  yPct: number;
  label: string;
  showPill?: boolean;
  pillOffsetY?: number;
  shirtNo?: number | string | null;
  color?: string;
  role?: 'carrier' | 'presser' | 'receiver' | 'defender' | string;
  trajectory?: [number, number][]; // Per-composition-frame [xPct, yPct]
  visibility?: number[]; // Per-composition-frame 0..1 fade-out on track loss / edge exit
}

export interface DirectorSpokenPlayerTag {
  trackId: number;
  playerName: string;
  label: string; // Compact uppercase last name
  shirtNo?: number | string | null;
  team?: string;
  color?: string;
  startFrame: number; // max(0, word_start_frame - 9)
  endFrame: number; // word_end_frame + 36
  wordStartFrame: number;
  wordEndFrame: number;
  xPct: number;
  yPct: number;
  trajectory: [number, number][]; // Per-composition-frame kinematic smoothed [xPct, yPct]
  visibility: number[]; // Per-composition-frame 0..1 track-loss & edge fade-out
}

export interface DirectorTurnoverMarker {
  xPct: number;
  yPct: number;
  label?: string;
  startFrame: number;
  endFrame: number;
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

export interface ChapterTimelineSpec {
  isContinuousChapter: boolean;
  isWhatIfRewind: boolean;
  whatIfLabel?: string | null;
  sourceStartFrame: number;
  freezeFrame?: number | null;
  resumeStartFrame: number;
  sourceEndFrame: number;
  preRollFrames: number;
  rewindFlashFrames: number;
  freezeFrames: number;
  resumeFrames: number;
  preRollSpeed: number;
  resumeSlowmoSec: number;
  resumeSlowmoSpeed: number;
  resumeNormalSpeed: number;
}

export interface DirectorBeatSegmentData {
  beatId: string;
  beatRole?: string | null;
  beatType?: 'live' | 'freeze' | 'outro' | string;
  beatIndex: number;
  totalBeats: number;
  title: string;
  clock: string;
  playbackMode: 'speed_1.4x' | 'normal_1.0x' | 'slowmo_0.4x' | 'freeze';
  statBacking?: string;
  preRollVideoUrl?: string | null;
  videoUrl: string; // Phase C continuous resume clip (F+1 -> end) or full moving clip
  freezeFrameUrl?: string | null; // sharpest Laplacian frame F (+-4f)
  preRollFrames?: number;
  rewindFlashFrames?: number;
  freezeFrames?: number; // strictly <= 4.5s * fps
  resumeFrames?: number;
  durationInFrames: number;
  audioUrl?: string;
  audioTracks?: { audioUrl: string; startFrame: number }[];
  visualLayers: string[];
  revealSchedule?: { element: string; appear_at_frame: number; role?: string }[];
  chapterBannerPosition?: 'top-center';
  chapterBannerDurationSec?: number;
  captionBottomOffsetPx?: number;
  backdropDimOpacity?: number;
  chapterTimeline?: ChapterTimelineSpec;
  zoomTarget?: { xPct: number; yPct: number; maxScale?: number };
  spotlightActors?: DirectorSpotlightActor[];
  spokenTags?: DirectorSpokenPlayerTag[];
  turnoverMarker?: DirectorTurnoverMarker | null;
  pressZone?: DirectorPressZoneSpec;
  passNetwork?: Omit<PassNetworkOverlayProps, 'startFrame' | 'durationFrames'>;
  ghostSimulation?: Omit<GhostCounterfactualOverlayProps, 'startFrame' | 'durationFrames'>;
  statAndMapCard?: Omit<StatAndMapCardProps, 'startFrame' | 'durationFrames'>;
  spotlightLoupe?: Omit<SpotlightLoupeOverlayProps, 'videoUrl' | 'freezeFrameUrl' | 'isFrozen' | 'startFrame' | 'durationFrames'>;
  structureGeometry?: Omit<StructureGeometryOverlayProps, 'startFrame' | 'durationFrames'>;
  lightBeams?: Omit<LightBeamOverlayProps, 'startFrame' | 'durationFrames'>;
  paradoxHookIntro?: Omit<ParadoxHookIntroProps, 'durationFrames'>;
  statsProofCard?: Omit<StatsProofCardProps, 'startFrame' | 'durationFrames'>;
}

const modeBadgeText = (mode: string, isWhatIf: boolean = false): { text: string; color: string } => {
  if (isWhatIf) return { text: 'WHAT-IF SIMULATION', color: '#38BDF8' };
  if (mode === 'freeze') return { text: 'TACTICAL FREEZE', color: '#38BDF8' };
  if (mode === 'slowmo_0.4x') return { text: 'PASSING NETWORK', color: '#10B981' };
  if (mode === 'speed_1.4x') return { text: '1.2× BUILD-UP', color: '#F59E0B' };
  return { text: 'LIVE PLAY', color: '#38BDF8' };
};

const safeShirt = (n?: number | string | null): string | null => {
  if (n === undefined || n === null) return null;
  const s = String(n).trim();
  if (!s || s === '0' || s.toLowerCase() === 'null' || s.toLowerCase() === 'nan') return null;
  return s;
};

const GENERIC_ROLE_RE = /^(?:a|an|the)\s+|^(?:track\s*[:#]?\s*\w+)$|\b(midfielder|forward|defender|goalkeeper|keeper|winger|striker|fullback|wingback|player|teammate|carrier|unknown)\b$/i;

const compactLastName = (raw?: string): string => {
  const s = (raw || '').trim();
  if (!s) return '';
  const low = s.toLowerCase();
  if (low === 'player' || low === 'teammate' || low === 'carrier' || low === 'defender' || low === 'unknown') return '';
  if (GENERIC_ROLE_RE.test(s)) return '';
  const cleaned = s.replace(/#\d+|\([^)]*\)/g, '').trim();
  const parts = cleaned.split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '';
  let last = parts[parts.length - 1];
  if (parts.length >= 2 && /^(jr|sr|ii|iii)\.?$/i.test(last)) {
    last = `${parts[parts.length - 2]} ${last}`;
  }
  return last.toUpperCase();
};

const resolveActorPct = (actor: DirectorSpotlightActor, frame: number): [number, number] => {
  const traj = actor.trajectory;
  if (Array.isArray(traj) && traj.length > 0) {
    const idx = Math.max(0, Math.min(traj.length - 1, Math.round(frame)));
    return [traj[idx][0], traj[idx][1]];
  }
  return [actor.xPct, actor.yPct];
};

const resolveActorVisibility = (actor: DirectorSpotlightActor, frame: number): number => {
  const vis = actor.visibility;
  if (Array.isArray(vis) && vis.length > 0) {
    const idx = Math.max(0, Math.min(vis.length - 1, Math.round(frame)));
    return Math.max(0, Math.min(1, Number(vis[idx] ?? 1)));
  }
  return 1;
};

const computeRepelledPills = (
  actors: DirectorSpotlightActor[],
  frame: number,
  width: number,
  height: number,
  maxPills: number = 3,
  minDyPx: number = 34,
  minDxPx: number = 190
): Map<number, { x: number; y: number; label: string }> => {
  const priority = (r?: string) => (r === 'carrier' ? 0 : r === 'receiver' ? 1 : r === 'defender' ? 2 : 3);
  const candidates = actors
    .map((a, idx) => ({ a, idx, lbl: compactLastName(a.label), vis: resolveActorVisibility(a, frame) }))
    .filter(({ a, lbl, vis }) => Boolean(lbl) && a.showPill !== false && vis > 0.05)
    .sort((p, q) => priority(p.a.role) - priority(q.a.role) || p.idx - q.idx)
    .slice(0, maxPills);

  const maxPillY = height * 0.74; // Strictly above subtitle & TV lower-third zone (yPct <= 74%)
  const items = candidates
    .map(({ a, idx, lbl }) => {
      const [xp, yp] = resolveActorPct(a, frame);
      const ax = Math.max(120, Math.min(width - 120, (xp / 100) * width));
      const ay = (yp / 100) * height;
      const baseY = a.role === 'carrier' ? ay + 24 : ay - 44;
      return { idx, x: ax, y: Math.max(88, Math.min(maxPillY, baseY)), label: lbl };
    })
    .sort((p, q) => p.y - q.y);

  const placed: { x: number; y: number }[] = [];
  const result = new Map<number, { x: number; y: number; label: string }>();
  for (const it of items) {
    let curY = it.y;
    for (const pl of placed) {
      if (Math.abs(it.x - pl.x) < minDxPx && Math.abs(curY - pl.y) < minDyPx) {
        curY = Math.min(maxPillY, pl.y + minDyPx);
      }
    }
    if (placed.some((pl) => Math.abs(it.x - pl.x) < minDxPx && Math.abs(curY - pl.y) < minDyPx)) {
      for (let i = placed.length - 1; i >= 0; i--) {
        const pl = placed[i];
        if (Math.abs(it.x - pl.x) < minDxPx && Math.abs(curY - pl.y) < minDyPx) {
          curY = Math.max(88, pl.y - minDyPx);
        }
      }
    }
    placed.push({ x: it.x, y: curY });
    result.set(it.idx, { x: it.x, y: curY, label: it.label });
  }
  return result;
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
  const ct = data.chapterTimeline;
  const isWhatIf = Boolean(ct?.isWhatIfRewind);
  const preRollF = Math.max(0, data.preRollFrames ?? ct?.preRollFrames ?? 0);
  const rewindF = Math.max(0, data.rewindFlashFrames ?? ct?.rewindFlashFrames ?? 0);
  const isStructuredL3Freeze = data.beatRole === 'causal_freeze' || data.beatRole === 'board_state_freeze';
  // Hard surgical freeze cap: <= 7.5s per tactical freeze beat (legacy non-L3 beats remain <= 4.5s)
  const hardFreezeCapF = isStructuredL3Freeze ? Math.round(fps * 7.5) : Math.round(fps * 4.5);
  const maxFreezeF = Math.min(hardFreezeCapF, Math.max(0, data.freezeFrames ?? ct?.freezeFrames ?? 0));
  const hasFreezePhase = maxFreezeF > 0 && Boolean(data.freezeFrameUrl);
  const isLiveMovingBeat = data.beatType === 'live' && !hasFreezePhase;
  const freezeStartF = preRollF + rewindF;
  const freezeEndF = freezeStartF + (hasFreezePhase ? maxFreezeF : 0);
  const resumeStartCompF = freezeEndF;
  const resumeDurF = Math.max(1, dur - resumeStartCompF);

  const inPreRoll = preRollF > 0 && frame < preRollF;
  const inRewindFlash = rewindF > 0 && frame < rewindF;
  const inFreeze = hasFreezePhase && frame >= freezeStartF && frame < freezeEndF;
  const freezeRelF = Math.max(0, frame - freezeStartF);
  const freezeOverlayOpacity = hasFreezePhase
    ? interpolate(
        frame,
        [freezeStartF, freezeStartF + 8, Math.max(freezeStartF + 9, freezeEndF - 8), freezeEndF],
        [0, 1, 1, 0],
        { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }
      )
    : 0;

  // Smooth spring-zoom 1.0 -> 1.40x during Phase B freeze (clamped [18%, 82%]), easing back to 1.0 on Phase C resume
  let zoomScale = 1.0;
  let tx = 0;
  let ty = 0;
  if (hasFreezePhase && data.zoomTarget) {
    const targetScale = Math.min(1.42, Math.max(1.05, data.zoomTarget.maxScale ?? 1.40));
    const clampedFx = Math.max(18, Math.min(82, data.zoomTarget.xPct));
    const clampedFy = Math.max(18, Math.min(82, data.zoomTarget.yPct));
    const zoomInSpring = spring({
      frame: Math.max(0, frame - freezeStartF),
      fps,
      config: { damping: 16, stiffness: 90, mass: 0.9 },
    });
    const zoomIn = frame >= freezeStartF ? Math.min(1, zoomInSpring) : 0;
    const zoomOut = interpolate(frame, [freezeEndF - 6, freezeEndF + 22], [1, 0], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.inOut(Easing.cubic),
    });
    zoomScale = 1.0 + (targetScale - 1.0) * zoomIn * zoomOut;
    const txMax = width * (zoomScale - 1.0) * 0.5;
    const tyMax = height * (zoomScale - 1.0) * 0.5;
    const dx = ((clampedFx - 50) / 100) * width;
    const dy = ((clampedFy - 50) / 100) * height;
    const panProgress = Math.min(1, (zoomScale - 1.0) / Math.max(0.05, targetScale - 1.0));
    tx = Math.max(-txMax, Math.min(txMax, -dx * panProgress));
    ty = Math.max(-tyMax, Math.min(tyMax, -dy * panProgress));
  }

  // Spotlight vignette when focal players exist (minimal rings in Phase A build-up, focused in Phase B)
  const spotlightActive = layers.has('spotlight') && (data.spotlightActors?.length || 0) > 0;
  const spotActor = data.spotlightActors?.[0];
  const badge = modeBadgeText(data.playbackMode, isWhatIf);

  // Top-center chapter pill: animates in, holds for 2.5s, fades out cleanly (ZERO scorebug overlap)
  const bannerHoldF = Math.round((data.chapterBannerDurationSec ?? 2.5) * fps);
  const bannerIn = interpolate(frame, [0, 10], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const bannerOut = interpolate(frame, [Math.max(12, bannerHoldF - 14), bannerHoldF], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const hudIn = Math.min(bannerIn, bannerOut);

  // Per-frame spotlight actor position for vignette tracking
  const spotPos = spotActor ? resolveActorPct(spotActor, frame) : null;
  const visibleSpotlightActors =
    inPreRoll && data.spotlightActors
      ? data.spotlightActors.slice(0, 1) // Phase A build-up: minimal single carrier ring, zero clutter
      : data.spotlightActors || [];
  const repelledPills =
    spotlightActive && visibleSpotlightActors.length > 0 && !layers.has('pass_network') && !layers.has('ghost_simulation')
      ? computeRepelledPills(visibleSpotlightActors, frame, width, height, inPreRoll ? 1 : 3, 34, 190)
      : new Map<number, { x: number; y: number; label: string }>();

  const isFullScreenProofCard = Boolean(data.statsProofCard);

  return (
    <AbsoluteFill style={{ backgroundColor: '#05070a', overflow: 'hidden' }}>
      {/* Exact Kokoro TTS audio track(s) for this beat (supports merged Proof -> Debate outro seamlessly) */}
      {Array.isArray(data.audioTracks) && data.audioTracks.length > 0 ? (
        data.audioTracks.map((tr, ti) => (
          <Sequence key={`aud-${ti}`} from={Math.max(0, tr.startFrame)}>
            <Audio src={tr.audioUrl} volume={1.0} />
          </Sequence>
        ))
      ) : (
        data.audioUrl && (
          <Audio
            src={data.audioUrl}
            volume={1.0}
          />
        )
      )}

      {/* Camera-transformed 3-phase continuous clean raw video + spatial overlays (hidden under full-screen StatsProofCard to guarantee 0 flash frames!) */}
      {!isFullScreenProofCard && (
      <AbsoluteFill
        style={{
          transform: `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${zoomScale.toFixed(5)})`,
          transformOrigin: '50% 50%',
        }}
      >
        {/* Phase A: Context Build-Up [t_start -> F] */}
        {preRollF > 0 && data.preRollVideoUrl && (
          <Sequence from={0} durationInFrames={preRollF}>
            <OffthreadVideo
              src={data.preRollVideoUrl}
              muted
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </Sequence>
        )}

        {/* Phase B (+ What-If Rewind): Sharpest Laplacian freeze frame F (strictly <= 7.5s) */}
        {hasFreezePhase && data.freezeFrameUrl && frame >= preRollF && frame < freezeEndF && (
          <AbsoluteFill>
            <Img
              src={data.freezeFrameUrl}
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
            {/* Clean broadcast pitch-dim scrim UNDERNEATH telestrator overlays so arrows/rings pop! */}
            {Boolean(data.backdropDimOpacity && data.backdropDimOpacity > 0) && (() => {
              const fx = data.zoomTarget?.xPct ?? spotPos?.[0] ?? 50;
              const fy = data.zoomTarget?.yPct ?? spotPos?.[1] ?? 50;
              const dim = Math.min(0.62, Math.max(0.18, Number(data.backdropDimOpacity)));
              return (
                <AbsoluteFill
                  style={{
                    pointerEvents: 'none',
                    opacity: freezeOverlayOpacity,
                    background: `radial-gradient(ellipse 46% 52% at ${fx}% ${fy}%, rgba(4,9,18,${(dim * 0.35).toFixed(3)}) 0%, rgba(4,9,18,${dim.toFixed(3)}) 68%, rgba(2,6,14,${Math.min(0.76, dim * 1.35).toFixed(3)}) 100%)`,
                  }}
                />
              );
            })()}
          </AbsoluteFill>
        )}

        {/* Phase C: Seamless Consequence Resume starting at EXACTLY F+1 (0.55x -> 1.0x) */}
        {resumeStartCompF < dur && (
          <Sequence from={resumeStartCompF} durationInFrames={resumeDurF}>
            <OffthreadVideo
              src={data.videoUrl}
              muted
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </Sequence>
        )}

        {/* Quick 0.3s WHAT-IF Rewind Flash scanline transition */}
        {inRewindFlash && (
          <AbsoluteFill
            style={{
              pointerEvents: 'none',
              background: 'linear-gradient(180deg, rgba(56,189,248,0.22) 0%, rgba(11,18,32,0.52) 50%, rgba(56,189,248,0.22) 100%)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              zIndex: 62,
            }}
          >
            <div
              style={{
                padding: '10px 24px',
                borderRadius: 999,
                background: 'rgba(11, 18, 32, 0.92)',
                border: '2px solid #38BDF8',
                color: '#7DD3FC',
                fontFamily: 'Inter, system-ui, sans-serif',
                fontWeight: 900,
                fontSize: 20,
                letterSpacing: '0.16em',
                boxShadow: '0 0 32px rgba(56,189,248,0.45)',
              }}
            >
              « WHAT-IF SIMULATION
            </div>
          </AbsoluteFill>
        )}

        {/* Spotlight vignette focused cleanly on active tracked carrier */}
        {spotlightActive && spotPos && (
          <AbsoluteFill
            style={{
              pointerEvents: 'none',
              background: `radial-gradient(ellipse 32% 38% at ${spotPos[0]}% ${Math.max(10, spotPos[1] - 6)}%, rgba(0,0,0,0) 0%, rgba(4,9,18,0.42) 100%)`,
              opacity: hasFreezePhase ? (inFreeze ? 0.85 : 0.25) : 0.62,
            }}
          />
        )}

        {/* Spotlight actor ground rings & compact <= 3 tracked pills (UNKNOWN = ring only, zero clutter!) */}
        {spotlightActive && visibleSpotlightActors.length > 0 && !layers.has('pass_network') && !layers.has('ghost_simulation') && (
          <AbsoluteFill style={{ pointerEvents: 'none', opacity: hasFreezePhase ? (inPreRoll ? 0.72 : inFreeze ? 0.96 : 0.0) : 0.94 }}>
            <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ position: 'absolute', inset: 0 }}>
              {visibleSpotlightActors.map((a, idx) => {
                const vis = resolveActorVisibility(a, frame);
                if (vis <= 0.01) return null;
                const [xp, yp] = resolveActorPct(a, frame);
                const ax = (xp / 100) * width;
                const ay = (yp / 100) * height;
                const col = a.color || (a.role === 'presser' ? '#EF4444' : '#38BDF8');
                const p = 0.5 + 0.5 * Math.sin((frame + idx * 9) * 0.14);
                return (
                  <g key={`spot-ring-${idx}`} opacity={vis}>
                    <ellipse cx={ax} cy={ay} rx={36 + p * 4} ry={12.5 + p * 1.4} fill={`${col}24`} stroke={col} strokeWidth={3} />
                    <ellipse cx={ax} cy={ay} rx={22} ry={7.5} fill="none" stroke="rgba(255,255,255,0.52)" strokeWidth={1.4} />
                  </g>
                );
              })}
            </svg>
            {visibleSpotlightActors.map((a, idx) => {
              const pill = repelledPills.get(idx);
              const vis = resolveActorVisibility(a, frame);
              if (!pill || vis <= 0.01) return null; // UNKNOWN, capped, or faded out on track loss
              const col = a.color || (a.role === 'presser' ? '#EF4444' : '#38BDF8');
              const sNo = safeShirt(a.shirtNo);
              return (
                <div
                  key={`spot-bdg-${idx}`}
                  style={{
                    position: 'absolute',
                    left: pill.x,
                    top: pill.y,
                    transform: 'translate(-50%, 0)',
                    opacity: vis,
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 7,
                    padding: '5px 13px',
                    borderRadius: 999,
                    background: 'rgba(8,13,24,0.94)',
                    border: `2px solid ${col}`,
                    color: '#F8FAFC',
                    fontFamily: 'Inter, system-ui, sans-serif',
                    fontWeight: 800,
                    fontSize: 15,
                    letterSpacing: '0.06em',
                    whiteSpace: 'nowrap',
                    boxShadow: '0 8px 22px rgba(0,0,0,0.58)',
                  }}
                >
                  {sNo ? (
                    <span
                      style={{
                        minWidth: 23,
                        height: 23,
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
                      {sNo}
                    </span>
                  ) : (
                    <span style={{ width: 9, height: 9, borderRadius: '50%', background: col }} />
                  )}
                  <span>{pill.label}</span>
                </div>
              );
            })}
          </AbsoluteFill>
        )}

        {/* Pressing Zone polygon + opposing defender closing arrows (Phase B freeze only) */}
        {layers.has('press_zone') && data.pressZone && freezeOverlayOpacity > 0.02 && (
          <AbsoluteFill style={{ pointerEvents: 'none', opacity: freezeOverlayOpacity }}>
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
                const arrowP = interpolate(freezeRelF, [4 + i * 5, 24 + i * 5], [0, 1], {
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

        {/* Overlay 1: TacticAI Pass Network (hands off cleanly to Ghost Fix on progressive causal_freeze) */}
        {(() => {
          const hasDualPassAndGhost = Boolean(
            layers.has('pass_network') && data.passNetwork && layers.has('ghost_simulation') && data.ghostSimulation
          );
          const ghostRevealOffset = hasDualPassAndGhost
            ? Math.max(45, Math.min(Math.max(46, maxFreezeF - 60), data.revealSchedule?.[1]?.appear_at_frame ?? 78))
            : 0;
          return (
            <>
              {layers.has('pass_network') && data.passNetwork && inFreeze && (
                <PassNetworkOverlay
                  {...data.passNetwork}
                  startFrame={freezeStartF}
                  durationFrames={hasDualPassAndGhost ? ghostRevealOffset + 6 : Math.max(40, maxFreezeF)}
                  canvasW={width}
                  canvasH={height}
                />
              )}

              {/* Overlay 2: Counterfactual Ghost Defender Slide */}
              {layers.has('ghost_simulation') && data.ghostSimulation && inFreeze && (
                <GhostCounterfactualOverlay
                  {...data.ghostSimulation}
                  startFrame={freezeStartF + ghostRevealOffset}
                  durationFrames={Math.max(40, maxFreezeF - ghostRevealOffset)}
                  slideDelayFrames={10}
                  slideDurationFrames={Math.max(32, Math.round((maxFreezeF - ghostRevealOffset) * 0.45))}
                  canvasW={width}
                  canvasH={height}
                />
              )}
            </>
          );
        })()}

        {/* LiveTag Pro Overlay A: Grayscale + Tracked Color Loupe (motion or freeze) */}
        {data.spotlightLoupe && (data.spotlightLoupe.targets?.length || 0) > 0 && (
          <SpotlightLoupeOverlay
            {...data.spotlightLoupe}
            videoUrl={inPreRoll && data.preRollVideoUrl ? data.preRollVideoUrl : data.videoUrl}
            freezeFrameUrl={data.freezeFrameUrl}
            isFrozen={inFreeze}
            startFrame={0}
            durationFrames={dur}
            canvasW={width}
            canvasH={height}
          />
        )}

        {/* LiveTag Pro Overlay B: Formation Bars, Sub-Units, Pressing Cages, Hatched Pockets & Arrow Grammar
            Strictly suppressed on live moving beats so static screen-space arrows never drift over moving grass/boards. */}
        {data.structureGeometry && !isLiveMovingBeat && (!hasFreezePhase || inFreeze) && (
          <StructureGeometryOverlay
            {...data.structureGeometry}
            startFrame={hasFreezePhase ? freezeStartF : 0}
            durationFrames={hasFreezePhase ? Math.max(40, maxFreezeF) : dur}
            canvasW={width}
            canvasH={height}
          />
        )}

        {/* LiveTag Pro Overlay C: Vertical Yellow Light-Beam Spotlight Cylinder (freeze frames only) */}
        {data.lightBeams && (data.lightBeams.beams?.length || 0) > 0 && !isLiveMovingBeat && (!hasFreezePhase || inFreeze) && (
          <LightBeamOverlay
            {...data.lightBeams}
            startFrame={hasFreezePhase ? freezeStartF : 0}
            durationFrames={hasFreezePhase ? Math.max(40, maxFreezeF) : dur}
            canvasW={width}
            canvasH={height}
          />
        )}

        {/* Milestone A3/F1: Automatic Spoken-Name -> Live Tracked Tag Binding (deduplicated across ALL active layers!) */}
        {Array.isArray(data.spokenTags) && data.spokenTags.length > 0 && (() => {
          const activeTags = data.spokenTags
            .map((tag, idx) => {
              if (frame < tag.startFrame || frame > tag.endFrame) return null;
              const fadeIn = interpolate(frame, [tag.startFrame, tag.startFrame + 6], [0, 1], {
                extrapolateLeft: 'clamp',
                extrapolateRight: 'clamp',
              });
              const fadeOut = interpolate(frame, [Math.max(tag.startFrame + 7, tag.endFrame - 9), tag.endFrame], [1, 0], {
                extrapolateLeft: 'clamp',
                extrapolateRight: 'clamp',
              });
              const traj = tag.trajectory;
              const fIdx = Math.max(0, Math.min((traj?.length || 1) - 1, Math.round(frame)));
              const xp = traj && traj.length > 0 ? traj[fIdx][0] : tag.xPct;
              const yp = traj && traj.length > 0 ? traj[fIdx][1] : tag.yPct;
              const rawVis = Array.isArray(tag.visibility) && tag.visibility.length > 0
                ? Math.max(0, Math.min(1, Number(tag.visibility[Math.min(tag.visibility.length - 1, fIdx)] ?? 1)))
                : 1;
              const alpha = Math.min(fadeIn, fadeOut) * rawVis;
              if (alpha <= 0.02) return null;

              const tagNorm = compactLastName(tag.label);
              // NEVER stack a second spoken-name pill if ANY active layer already displays this player on this frame!
              const hasLightBeam =
                inFreeze &&
                Boolean(data.lightBeams?.beams?.some((b) =>
                  (b.trackId !== undefined && b.trackId === tag.trackId) || (tagNorm && compactLastName(b.label) === tagNorm)
                ));
              const hasLoupe = Boolean(data.spotlightLoupe?.targets?.some((lt) =>
                frame >= (lt.appearAtFrame ?? 0) &&
                ((lt.trackId !== undefined && lt.trackId === tag.trackId) || (tagNorm && compactLastName(lt.label) === tagNorm))
              ));
              const hasSpotlightActor = Boolean(
                spotlightActive &&
                !layers.has('pass_network') &&
                !layers.has('ghost_simulation') &&
                Array.from(repelledPills.entries()).some(([aIdx, pl]) => {
                  const act = visibleSpotlightActors[aIdx];
                  return (act?.trackId !== undefined && act.trackId === tag.trackId) || (tagNorm && compactLastName(pl.label) === tagNorm);
                })
              );
              const hasPassNet = Boolean(
                inFreeze &&
                layers.has('pass_network') &&
                data.passNetwork &&
                ((tagNorm && compactLastName(data.passNetwork.carrier?.label) === tagNorm) ||
                  data.passNetwork.options?.some((o) => tagNorm && compactLastName(o.label) === tagNorm))
              );
              const hasGhost = Boolean(
                inFreeze &&
                layers.has('ghost_simulation') &&
                data.ghostSimulation &&
                ((tagNorm && compactLastName(data.ghostSimulation.defender?.label) === tagNorm) ||
                  (tagNorm && compactLastName(data.ghostSimulation.lane?.carrierLabel) === tagNorm) ||
                  (tagNorm && compactLastName(data.ghostSimulation.lane?.targetLabel) === tagNorm))
              );
              const duplicatePill = hasLightBeam || hasLoupe || hasSpotlightActor || hasPassNet || hasGhost;
              return { tag, idx, xp, yp, alpha, showPill: !duplicatePill, showRing: !hasLoupe && !hasLightBeam };
            })
            .filter((x): x is NonNullable<typeof x> => x !== null);
          if (activeTags.length === 0) return null;
          const pulse = 0.5 + 0.5 * Math.sin(frame * 0.16);
          return (
            <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 60 }}>
              <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ position: 'absolute', inset: 0 }}>
                {activeTags.map(({ tag, idx, xp, yp, alpha, showRing }) => {
                  if (!showRing) return null;
                  const ax = (xp / 100) * width;
                  const ay = (yp / 100) * height;
                  const col = tag.color || '#FACC15';
                  return (
                    <g key={`spk-ring-${tag.trackId}-${idx}`} opacity={alpha}>
                      <ellipse cx={ax} cy={ay} rx={36 + pulse * 4} ry={12.5 + pulse * 1.4} fill="none" stroke="#050912" strokeWidth={6.5} />
                      <ellipse cx={ax} cy={ay} rx={36 + pulse * 4} ry={12.5 + pulse * 1.4} fill={`${col}20`} stroke={col} strokeWidth={3.2} />
                      <ellipse cx={ax} cy={ay} rx={21} ry={7.2} fill="none" stroke="rgba(255,255,255,0.72)" strokeWidth={1.6} />
                    </g>
                  );
                })}
              </svg>
              {activeTags.map(({ tag, idx, xp, yp, alpha, showPill }) => {
                if (!showPill) return null;
                const col = tag.color || '#FACC15';
                const sNo = safeShirt(tag.shirtNo);
                const ax = Math.max(115, Math.min(width - 115, (xp / 100) * width));
                const rawPillY = (yp / 100) * height - 54;
                const pillY = Math.max(82, Math.min(height * 0.78, rawPillY));
                return (
                  <div
                    key={`spk-pill-${tag.trackId}-${idx}`}
                    style={{
                      position: 'absolute',
                      left: ax,
                      top: pillY,
                      transform: 'translate(-50%, 0)',
                      opacity: alpha,
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 7,
                      padding: '4px 12px',
                      borderRadius: 999,
                      background: 'rgba(8,13,24,0.94)',
                      border: `2px solid ${col}`,
                      color: '#F8FAFC',
                      fontFamily: 'Inter, system-ui, sans-serif',
                      fontWeight: 900,
                      fontSize: 14,
                      letterSpacing: '0.07em',
                      whiteSpace: 'nowrap',
                      boxShadow: '0 8px 22px rgba(0,0,0,0.62)',
                    }}
                  >
                    {sNo ? (
                      <span
                        style={{
                          minWidth: 21,
                          height: 21,
                          padding: '0 4px',
                          borderRadius: '50%',
                          background: col,
                          color: '#0B1220',
                          fontSize: 12,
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
                    <span>{tag.label}</span>
                  </div>
                );
              })}
            </AbsoluteFill>
          );
        })()}

        {/* Milestone F1: Pulsing red turnover marker on TURNOVER_LOST payoff beat */}
        {data.turnoverMarker && frame >= data.turnoverMarker.startFrame && frame <= data.turnoverMarker.endFrame && (() => {
          const tm = data.turnoverMarker;
          const fadeIn = interpolate(frame, [tm.startFrame, tm.startFrame + 8], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const fadeOut = interpolate(frame, [Math.max(tm.startFrame + 9, tm.endFrame - 10), tm.endFrame], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
          const alpha = Math.min(fadeIn, fadeOut);
          const p = 0.5 + 0.5 * Math.sin(frame * 0.25);
          const txP = (tm.xPct / 100) * width;
          const tyP = (tm.yPct / 100) * height;
          const pillY = Math.max(82, Math.min(height * 0.68, tyP - 52));
          return (
            <AbsoluteFill style={{ pointerEvents: 'none', zIndex: 61, opacity: alpha }}>
              <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ position: 'absolute', inset: 0 }}>
                <ellipse cx={txP} cy={tyP} rx={52 + p * 12} ry={20 + p * 5} fill="rgba(239,68,68,0.18)" stroke="#EF4444" strokeWidth={4} />
                <ellipse cx={txP} cy={tyP} rx={30 + p * 4} ry={11 + p * 2} fill="none" stroke="#FFFFFF" strokeWidth={2} strokeDasharray="6 4" />
              </svg>
              <div
                style={{
                  position: 'absolute',
                  left: Math.max(115, Math.min(width - 115, txP)),
                  top: pillY,
                  transform: 'translate(-50%, 0)',
                  padding: '4px 12px',
                  borderRadius: 6,
                  background: 'rgba(127,29,29,0.95)',
                  border: '2px solid #EF4444',
                  color: '#FEE2E2',
                  fontFamily: 'Inter, system-ui, sans-serif',
                  fontWeight: 900,
                  fontSize: 13,
                  letterSpacing: '0.1em',
                  whiteSpace: 'nowrap',
                  boxShadow: '0 8px 20px rgba(0,0,0,0.6)',
                }}
              >
                {tm.label || 'TURNOVER'}
              </div>
            </AbsoluteFill>
          );
        })()}
      </AbsoluteFill>
      )}

      {/* LiveTag Pro Overlay D: Moving-Footage Lower-Third Paradox Hook Intro (<= 10.0s, ZERO static dark wall!) */}
      {data.paradoxHookIntro && (
        <ParadoxHookIntro
          {...data.paradoxHookIntro}
          backgroundVideoUrl={data.paradoxHookIntro.backgroundVideoUrl || data.videoUrl}
          durationFrames={Math.min(dur, Math.round(fps * 10.0))}
        />
      )}

      {/* LiveTag Pro Overlay E: Full-Screen Frosted Stats Proof Card (seamless full duration, 0 raw flash frames!) */}
      {data.statsProofCard && (
        <StatsProofCard
          {...data.statsProofCard}
          startFrame={0}
          durationFrames={dur}
          seamlessEdge={true}
        />
      )}

      {/* Optional dimmed tactical backdrop for legacy non-freeze outro stat cards (skip on freeze & full-screen L2 cards) */}
      {Boolean(data.backdropDimOpacity && data.backdropDimOpacity > 0) && !hasFreezePhase && !data.statsProofCard && !data.paradoxHookIntro && (
        <AbsoluteFill
          style={{
            pointerEvents: 'none',
            background: `radial-gradient(ellipse 85% 80% at 50% 45%, rgba(11, 18, 32, ${(data.backdropDimOpacity! * 0.78).toFixed(3)}) 0%, rgba(5, 9, 18, ${Math.min(0.95, data.backdropDimOpacity! * 1.12).toFixed(3)}) 100%)`,
            backdropFilter: 'blur(4px)',
          }}
        />
      )}

      {/* Overlay 3: Lower-right WhoScored Stat + Mini 2D Pitch Heatmap/Pass-Map Card (stationary HUD) */}
      {(layers.has('stat_card') || layers.has('heatmap_card')) && data.statAndMapCard && (
        <StatAndMapCard
          {...data.statAndMapCard}
          startFrame={10}
          durationFrames={Math.max(60, dur - 18)}
        />
      )}

      {/* Sleek top-center chapter pill (hidden on full-screen Paradox Hook / Stats Proof cards) */}
      {hudIn > 0.01 && !data.paradoxHookIntro && !data.statsProofCard && (
        <div
          style={{
            position: 'absolute',
            left: '50%',
            top: 28,
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            padding: '9px 18px',
            borderRadius: 999,
            background: 'rgba(11, 18, 32, 0.88)',
            border: `1.5px solid ${badge.color}88`,
            backdropFilter: 'blur(14px)',
            boxShadow: '0 12px 32px rgba(0,0,0,0.48)',
            opacity: hudIn,
            transform: `translate(-50%, ${((1 - hudIn) * -14).toFixed(1)}px)`,
            zIndex: 70,
            pointerEvents: 'none',
            fontFamily: 'Inter, system-ui, sans-serif',
            whiteSpace: 'nowrap',
          }}
        >
          <span
            style={{
              padding: '3px 9px',
              borderRadius: 999,
              background: `${badge.color}22`,
              border: `1px solid ${badge.color}`,
              color: badge.color,
              fontSize: 11,
              fontWeight: 900,
              letterSpacing: '0.1em',
            }}
          >
            {badge.text}
          </span>
          <span style={{ color: '#F8FAFC', fontSize: 17, fontWeight: 900, letterSpacing: '0.02em' }}>
            {data.title}
          </span>
          <span style={{ color: '#94A3B8', fontSize: 12, fontWeight: 800, letterSpacing: '0.08em' }}>
            {data.beatIndex}/{data.totalBeats} · {data.clock}
          </span>
        </div>
      )}
    </AbsoluteFill>
  );
};
