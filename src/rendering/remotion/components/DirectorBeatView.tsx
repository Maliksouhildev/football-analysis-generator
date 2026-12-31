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
import { ParadoxHookIntro, ParadoxHookIntroProps } from './ParadoxHookIntro';
import { StatsProofCard, StatsProofCardProps } from './StatsProofCard';
import {
  DK_COLORS,
  DkFalconFloorLayer,
  DkFalconForegroundTagsLayer,
  DkFalconSceneSpec,
  DkFloatingTagSpec,
  DkGroundDiscSpec,
} from './DkFalconPitchOverlay';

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
  startFrame: number;
  endFrame: number;
  wordStartFrame: number;
  wordEndFrame: number;
  xPct: number;
  yPct: number;
  trajectory: [number, number][];
  visibility: number[];
}

export interface DirectorTurnoverMarker {
  xPct: number;
  yPct: number;
  label?: string;
  startFrame: number;
  endFrame: number;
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
  freezeFrameUrl?: string | null; // Sharpest Laplacian frame F
  freezeFgCutoutUrl?: string | null; // Transparent RGBA PNG of players composited ON TOP of floor graphics
  freezeBottomMask?: boolean; // Soft bottom-12% dark gradient mask when a broadcast lower-third bar is unavoidable
  climaxPunchIn?: { peakFrame: number; maxScale?: number; xPct?: number; yPct?: number } | null;
  preRollFrames?: number;
  rewindFlashFrames?: number;
  freezeFrames?: number;
  resumeFrames?: number;
  durationInFrames: number;
  audioUrl?: string;
  audioStartOffsetFrames?: number;
  audioTracks?: { audioUrl: string; startFrame: number }[];
  visualLayers: string[];
  revealSchedule?: { element: string; appear_at_frame: number; role?: string }[];
  chapterBannerPosition?: 'top-center';
  chapterBannerDurationSec?: number;
  captionBottomOffsetPx?: number;
  backdropDimOpacity?: number;
  chapterTimeline?: ChapterTimelineSpec;
  zoomTarget?: { xPct: number; yPct: number; maxScale?: number };
  dkFalcon?: DkFalconSceneSpec | null;
  spotlightActors?: DirectorSpotlightActor[];
  spokenTags?: DirectorSpokenPlayerTag[];
  turnoverMarker?: DirectorTurnoverMarker | null;
  passNetwork?: Omit<PassNetworkOverlayProps, 'startFrame' | 'durationFrames'>;
  ghostSimulation?: Omit<GhostCounterfactualOverlayProps, 'startFrame' | 'durationFrames'>;
  statAndMapCard?: Omit<StatAndMapCardProps, 'startFrame' | 'durationFrames'>;
  spotlightLoupe?: Omit<SpotlightLoupeOverlayProps, 'videoUrl' | 'freezeFrameUrl' | 'isFrozen' | 'startFrame' | 'durationFrames'>;
  paradoxHookIntro?: Omit<ParadoxHookIntroProps, 'durationFrames'>;
  statsProofCard?: Omit<StatsProofCardProps, 'startFrame' | 'durationFrames'>;
}

const modeBadgeText = (mode: string, isWhatIf: boolean = false): { text: string; color: string } => {
  if (isWhatIf) return { text: 'WHAT-IF SIMULATION', color: DK_COLORS.yellow };
  if (mode === 'freeze') return { text: 'TACTICAL FREEZE', color: DK_COLORS.yellow };
  if (mode === 'slowmo_0.4x') return { text: 'PASSING NETWORK', color: DK_COLORS.yellow };
  if (mode === 'speed_1.4x') return { text: '1.2× BUILD-UP', color: DK_COLORS.white };
  return { text: 'LIVE PLAY', color: DK_COLORS.white };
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

/**
 * DirectorBeatView — DK FALCON Pitch-Grounded Neon Editorial Renderer
 *
 * Strict 4-layer freeze compositing:
 *   1) Dimmed broadcast freeze image (~30–35% grass dim) + subtle dark radial vignette
 *   2) All 3D pitch-plane neon graphics (`DkFalconFloorLayer`: GroundDisc, NeonZone, PitchWeb, TacticalArrow, VisionRadar)
 *   3) `freezeFgCutoutUrl` transparent RGBA player cutout (boots, legs & torsos rendered cleanly ON TOP of floor graphics)
 *   4) Screen-upright borderless `FloatingTag` labels + lifted kinetic subtitles
 *
 * Zero vertical spotlight beams, zero hatched polygons, zero dark-bordered rectangular player pill boxes.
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

  const freezeDimOpacity = hasFreezePhase
    ? interpolate(
        frame,
        [freezeStartF, freezeStartF + 10, Math.max(freezeStartF + 11, freezeEndF - 9), freezeEndF],
        [0, 1, 1, 0],
        { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.out(Easing.cubic) }
      )
    : 0;

  // Smooth spring-zoom 1.0 -> 1.32–1.40x during Phase B freeze (clamped [18%, 82%]), easing back to 1.0 on Phase C resume
  let zoomScale = 1.0;
  let tx = 0;
  let ty = 0;
  if (hasFreezePhase && data.zoomTarget) {
    const targetScale = Math.min(1.42, Math.max(1.05, data.zoomTarget.maxScale ?? 1.32));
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
  } else if (!hasFreezePhase && data.climaxPunchIn) {
    // Subtle 1.0x -> 1.06x punch-in zoom on the live climax tap-in finish
    const pk = Math.max(8, data.climaxPunchIn.peakFrame ?? Math.round(dur * 0.55));
    const maxS = Math.min(1.10, Math.max(1.02, data.climaxPunchIn.maxScale ?? 1.06));
    const punchIn = interpolate(frame, [Math.max(0, pk - 18), pk + 8], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.out(Easing.cubic),
    });
    const punchOut = interpolate(frame, [pk + 24, dur], [1, 0.35], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.inOut(Easing.quad),
    });
    zoomScale = 1.0 + (maxS - 1.0) * punchIn * punchOut;
    const txMax = width * (zoomScale - 1.0) * 0.5;
    const tyMax = height * (zoomScale - 1.0) * 0.5;
    const fx = Math.max(25, Math.min(82, data.climaxPunchIn.xPct ?? 72));
    const fy = Math.max(25, Math.min(72, data.climaxPunchIn.yPct ?? 44));
    const dx = ((fx - 50) / 100) * width;
    const dy = ((fy - 50) / 100) * height;
    const pFrac = (zoomScale - 1.0) / Math.max(0.01, maxS - 1.0);
    tx = Math.max(-txMax, Math.min(txMax, -dx * pFrac));
    ty = Math.max(-tyMax, Math.min(tyMax, -dy * pFrac));
  }

  // Convert live spokenTags (and any fallback spotlightActors) into DK FALCON GroundDisc + Borderless FloatingTag
  const liveDiscs: DkGroundDiscSpec[] = [];
  const liveTags: DkFloatingTagSpec[] = [];
  const existingFreezeTagNames = new Set(
    (data.dkFalcon?.tags || []).map((t) => compactLastName(t.label)).filter(Boolean)
  );
  const existingFreezeTrackIds = new Set(
    (data.dkFalcon?.tags || []).map((t) => t.trackId).filter((id): id is number => id !== undefined)
  );

  if (Array.isArray(data.spokenTags) && data.spokenTags.length > 0) {
    data.spokenTags.forEach((tag, idx) => {
      const lbl = compactLastName(tag.label || tag.playerName);
      if (inFreeze && (existingFreezeTrackIds.has(tag.trackId) || (lbl && existingFreezeTagNames.has(lbl)))) {
        return; // Deduplicate against freeze DK FALCON tags
      }
      liveDiscs.push({
        id: `live-disc-${tag.trackId}-${idx}`,
        trackId: tag.trackId,
        xPct: tag.xPct,
        yPct: tag.yPct,
        variant: isLiveMovingBeat ? 'carrier' : 'focus',
        appearAtFrame: tag.startFrame,
        trajectory: tag.trajectory,
        visibility: tag.visibility,
      });
      if (lbl) {
        liveTags.push({
          id: `live-tag-${tag.trackId}-${idx}`,
          trackId: tag.trackId,
          xPct: tag.xPct,
          yPct: tag.yPct,
          label: lbl,
          variant: 'player',
          appearAtFrame: tag.startFrame,
          endFrame: tag.endFrame,
          trajectory: tag.trajectory,
          visibility: tag.visibility,
        });
      }
    });
  }

  // Fallback for legacy spotlightActors when dkFalcon scene is not explicitly provided
  const hasDkFalconScene = Boolean(
    data.dkFalcon &&
      ((data.dkFalcon.discs?.length || 0) > 0 ||
        (data.dkFalcon.zones?.length || 0) > 0 ||
        (data.dkFalcon.webs?.length || 0) > 0 ||
        (data.dkFalcon.arrows?.length || 0) > 0 ||
        (data.dkFalcon.radars?.length || 0) > 0 ||
        (data.dkFalcon.tags?.length || 0) > 0)
  );

  if (!hasDkFalconScene && Array.isArray(data.spotlightActors) && data.spotlightActors.length > 0 && !layers.has('pass_network') && !layers.has('ghost_simulation')) {
    const actors = inPreRoll ? data.spotlightActors.slice(0, 1) : data.spotlightActors.slice(0, 3);
    actors.forEach((a, idx) => {
      const lbl = compactLastName(a.label);
      const v: 'focus' | 'threat' | 'carrier' =
        a.role === 'presser' || a.role === 'defender' ? 'threat' : a.role === 'carrier' ? 'carrier' : 'focus';
      liveDiscs.push({
        id: `act-disc-${idx}`,
        trackId: a.trackId,
        xPct: a.xPct,
        yPct: a.yPct,
        variant: v,
        appearAtFrame: 0,
        trajectory: a.trajectory,
        visibility: a.visibility,
      });
      if (lbl && a.showPill !== false) {
        liveTags.push({
          id: `act-tag-${idx}`,
          trackId: a.trackId,
          xPct: a.xPct,
          yPct: a.yPct,
          label: lbl,
          variant: 'player',
          appearAtFrame: 0,
          trajectory: a.trajectory,
          visibility: a.visibility,
        });
      }
    });
  }

  // Turnover marker rendered as a clean DK FALCON crimson threat disc + borderless callout tag (ZERO red pill box)
  if (data.turnoverMarker && frame >= data.turnoverMarker.startFrame && frame <= data.turnoverMarker.endFrame) {
    liveDiscs.push({
      id: 'turnover-threat-disc',
      xPct: data.turnoverMarker.xPct,
      yPct: data.turnoverMarker.yPct,
      variant: 'threat',
      appearAtFrame: data.turnoverMarker.startFrame,
      radiusScale: 1.35,
    });
    liveTags.push({
      id: 'turnover-callout',
      xPct: data.turnoverMarker.xPct,
      yPct: data.turnoverMarker.yPct,
      label: data.turnoverMarker.label || 'TURNOVER',
      variant: 'callout',
      appearAtFrame: data.turnoverMarker.startFrame,
      endFrame: data.turnoverMarker.endFrame,
    });
  }

  const badge = modeBadgeText(data.playbackMode, isWhatIf);
  const bannerHoldF = Math.round((data.chapterBannerDurationSec ?? 2.4) * fps);
  const bannerIn = interpolate(frame, [0, 10], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
  const bannerOut = interpolate(frame, [Math.max(12, bannerHoldF - 14), bannerHoldF], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const hudIn = Math.min(bannerIn, bannerOut);

  const isFullScreenProofCard = Boolean(data.statsProofCard);
  const safeUid = (data.beatId || 'beat').replace(/[^a-zA-Z0-9_-]/g, '_');
  const audioOffsetF = Math.max(0, Math.round(data.audioStartOffsetFrames ?? 0));

  return (
    <AbsoluteFill style={{ backgroundColor: '#05070a', overflow: 'hidden' }}>
      {/* Exact Kokoro TTS audio track(s) for this beat (with sample-accurate lead-in / event-anchor offset) */}
      {Array.isArray(data.audioTracks) && data.audioTracks.length > 0 ? (
        data.audioTracks.map((tr, ti) => (
          <Sequence key={`aud-${ti}`} from={Math.max(0, tr.startFrame)}>
            <Audio src={tr.audioUrl} volume={1.0} />
          </Sequence>
        ))
      ) : (
        data.audioUrl && (
          audioOffsetF > 0 ? (
            <Sequence from={audioOffsetF}>
              <Audio src={data.audioUrl} volume={1.0} />
            </Sequence>
          ) : (
            <Audio src={data.audioUrl} volume={1.0} />
          )
        )
      )}

      {/* Camera-transformed 3-phase continuous video + strict 4-layer DK FALCON compositing */}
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

          {/* Phase B: STRICT 4-LAYER DK FALCON FREEZE COMPOSITING */}
          {hasFreezePhase && data.freezeFrameUrl && frame >= preRollF && frame < freezeEndF && (
            <AbsoluteFill>
              {/* LAYER 1: Broadcast freeze image + mild ~32% grass dimming + subtle dark radial vignette (mowed zebra stripes preserved!) */}
              <Img
                src={data.freezeFrameUrl}
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              />
              {(() => {
                const fx = data.zoomTarget?.xPct ?? 50;
                const fy = data.zoomTarget?.yPct ?? 50;
                const baseDim = Math.min(0.38, Math.max(0.28, Number(data.backdropDimOpacity || 0.33)));
                return (
                  <AbsoluteFill
                    style={{
                      pointerEvents: 'none',
                      opacity: freezeDimOpacity,
                      background: `radial-gradient(ellipse 56% 58% at ${fx}% ${fy}%, rgba(4, 8, 12, ${(baseDim * 0.65).toFixed(3)}) 0%, rgba(4, 8, 12, ${baseDim.toFixed(3)}) 66%, rgba(2, 4, 8, ${Math.min(0.58, baseDim * 1.55).toFixed(3)}) 100%)`,
                    }}
                  />
                );
              })()}

              {/* LAYER 2: All 3D Pitch-Plane Neon Floor Graphics (GroundDisc, NeonZone, PitchWeb, TacticalArrow, VisionRadar) */}
              {hasDkFalconScene && data.dkFalcon && (
                <DkFalconFloorLayer
                  scene={data.dkFalcon}
                  startFrame={freezeStartF}
                  durationFrames={Math.max(30, maxFreezeF)}
                  canvasW={width}
                  canvasH={height}
                  uid={`fz-${safeUid}`}
                />
              )}

              {/* LAYER 3: Transparent Rotoscoped Player Cutout PNG (boots, legs, torsos rendered cleanly ON TOP of glowing floor graphics!) */}
              {data.freezeFgCutoutUrl && (
                <AbsoluteFill style={{ pointerEvents: 'none' }}>
                  <Img
                    src={data.freezeFgCutoutUrl}
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                </AbsoluteFill>
              )}

              {/* LAYER 4: Screen-Upright Borderless Floating Typography (`FloatingTag` + callouts + zone captions) */}
              {hasDkFalconScene && data.dkFalcon && (
                <DkFalconForegroundTagsLayer
                  tags={data.dkFalcon.tags}
                  zones={data.dkFalcon.zones}
                  discs={data.dkFalcon.discs}
                  startFrame={freezeStartF}
                  durationFrames={Math.max(30, maxFreezeF)}
                  canvasW={width}
                  canvasH={height}
                />
              )}

              {/* Broadcast Graphic Guard: clean soft bottom-12% dark gradient mask if a mid-wipe bar was unavoidable */}
              {data.freezeBottomMask && (
                <div
                  style={{
                    position: 'absolute',
                    left: 0,
                    right: 0,
                    bottom: 0,
                    height: '13.5%',
                    pointerEvents: 'none',
                    zIndex: 63,
                    opacity: freezeDimOpacity,
                    background:
                      'linear-gradient(180deg, rgba(4,8,12,0) 0%, rgba(4,8,12,0.86) 38%, rgba(4,8,12,0.98) 100%)',
                  }}
                />
              )}
            </AbsoluteFill>
          )}

          {/* Phase C: Seamless Consequence Resume starting at EXACTLY F+1 */}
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
                background: 'linear-gradient(180deg, rgba(238,255,65,0.16) 0%, rgba(5,7,10,0.48) 50%, rgba(238,255,65,0.16) 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                zIndex: 62,
              }}
            >
              <div
                style={{
                  color: DK_COLORS.yellow,
                  fontFamily: 'Inter, Montserrat, system-ui, sans-serif',
                  fontWeight: 900,
                  fontSize: 22,
                  letterSpacing: '0.18em',
                  textShadow: '0 2px 14px rgba(0,0,0,0.9), 0 0 22px rgba(238,255,65,0.55)',
                }}
              >
                « WHAT-IF SIMULATION
              </div>
            </AbsoluteFill>
          )}

          {/* Optional Legacy PassNetwork / GhostSimulation / Loupe overlays (when invoked by older L3 flows) */}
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

          {/* Live Moving Beats: DK FALCON Perspective GroundDisc + Borderless FloatingTag (ZERO dark rectangular pills!) */}
          {(liveDiscs.length > 0 || liveTags.length > 0) && (
            <>
              <DkFalconFloorLayer
                scene={{ discs: liveDiscs }}
                startFrame={0}
                durationFrames={dur}
                canvasW={width}
                canvasH={height}
                uid={`live-${safeUid}`}
              />
              <DkFalconForegroundTagsLayer
                tags={liveTags}
                startFrame={0}
                durationFrames={dur}
                canvasW={width}
                canvasH={height}
              />
            </>
          )}
        </AbsoluteFill>
      )}

      {/* Moving-Footage Lower-Third Paradox Hook Intro */}
      {data.paradoxHookIntro && (
        <ParadoxHookIntro
          {...data.paradoxHookIntro}
          backgroundVideoUrl={data.paradoxHookIntro.backgroundVideoUrl || data.videoUrl}
          durationFrames={Math.min(dur, Math.round(fps * 10.0))}
        />
      )}

      {/* Full-Screen Frosted Stats Proof Card */}
      {data.statsProofCard && (
        <StatsProofCard
          {...data.statsProofCard}
          startFrame={0}
          durationFrames={dur}
          seamlessEdge={true}
        />
      )}

      {/* Lower-right Stat + Mini 2D Pitch Card (when used) */}
      {(layers.has('stat_card') || layers.has('heatmap_card')) && data.statAndMapCard && (
        <StatAndMapCard
          {...data.statAndMapCard}
          startFrame={10}
          durationFrames={Math.max(60, dur - 18)}
        />
      )}

      {/* Minimal borderless top-center editorial chapter title (3-color DK FALCON palette, ZERO heavy box chrome) */}
      {hudIn > 0.01 && !data.paradoxHookIntro && !data.statsProofCard && (
        <div
          style={{
            position: 'absolute',
            left: '50%',
            top: 26,
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            opacity: hudIn,
            transform: `translate(-50%, ${((1 - hudIn) * -10).toFixed(1)}px)`,
            zIndex: 70,
            pointerEvents: 'none',
            fontFamily: 'Inter, Montserrat, system-ui, sans-serif',
            whiteSpace: 'nowrap',
            textShadow: '0 2px 12px rgba(0, 0, 0, 0.92)',
          }}
        >
          <span
            style={{
              color: badge.color,
              fontSize: 12,
              fontWeight: 900,
              letterSpacing: '0.16em',
              textTransform: 'uppercase',
            }}
          >
            {badge.text}
          </span>
          <span style={{ color: 'rgba(255,255,255,0.45)', fontSize: 13, fontWeight: 700 }}>·</span>
          <span
            style={{
              color: DK_COLORS.white,
              fontSize: 17,
              fontWeight: 900,
              letterSpacing: '0.08em',
              textTransform: 'uppercase',
            }}
          >
            {data.title}
          </span>
          <span style={{ color: 'rgba(255,255,255,0.55)', fontSize: 12, fontWeight: 800, letterSpacing: '0.10em' }}>
            {data.clock}
          </span>
        </div>
      )}
    </AbsoluteFill>
  );
};
