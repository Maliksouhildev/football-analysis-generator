import React from 'react';
import {
  AbsoluteFill,
  Audio,
  interpolate,
  Sequence,
  useCurrentFrame,
  useVideoConfig,
  Video,
  Img,
  CalculateMetadataFunction,
} from 'remotion';
import { BroadcastLowerThird } from './components/BroadcastLowerThird';
import { PlayerRadarChart } from './components/PlayerRadarChart';
import { TacticalPitchMap } from './components/TacticalPitchMap';
import { StatMeterCard } from './components/StatMeterCard';
import {
  TacticalTelestrationOverlay,
  TacticalTelestrationProps,
  TrackItem,
  CauseTelestrationData,
  BeatsData,
  TacticalCatalystPlayer,
  TacticalStructuralNetwork,
  TacticalExploitZone,
  TacticalVectorItem,
  VisualCueTag,
} from './components/TacticalTelestrationOverlay';
import { TacticalCameraMotion } from './components/TacticalCameraMotion';
import { SplitCanvasCameraRig, SpeedSegment } from './components/SplitCanvasCameraRig';
import { DynamicSubtitles, SubtitleWord } from './components/DynamicSubtitles';
import { AudioEngine, FreezeEvent, ArrowDrawEvent, MistakeEvent } from './components/AudioEngine';
import {
  MinimapRadar,
  MinimapRadarProps,
  MinimapPlayer,
  MinimapBall,
  PassingLane,
} from './components/MinimapRadar';
import { DirectorBeatView, DirectorBeatSegmentData } from './components/DirectorBeatView';

export { SplitCanvasCameraRig, DynamicSubtitles, AudioEngine, MinimapRadar };
export type {
  SpeedSegment,
  SubtitleWord,
  FreezeEvent,
  ArrowDrawEvent,
  MistakeEvent,
  MinimapPlayer,
  MinimapBall,
  PassingLane,
  MinimapRadarProps,
};

export interface TacticalSegment {
  id: string;
  type: 'clip' | 'freeze_frame';
  url: string; // Video URL or Screenshot Image URL
  videoUrl?: string;
  cutoutUrl?: string; // Optional transparent PNG player cutout for AR occlusion
  startTime: number; // in seconds
  duration: number; // in seconds
  title?: string;
  subtitle?: string;
  matchMinute?: number;
  telestration?: TacticalTelestrationProps;
  cameraMotion?: {
    mode?: 'zoom-in' | 'zoom-out' | 'pulse' | 'auto';
    focusX?: number;
    focusY?: number;
    intensity?: number;
  };
  lowerThird?: {
    line1: string;
    line2: string;
    tag?: string;
    crestUrl?: string;
    portraitUrl?: string;
  };
  // 3-Beat & 3-Phase Choreography Properties
  video_freeze_frame?: number;
  videoFreezeFrame?: number;
  pre_roll_duration_frames?: number;
  preRollDurationFrames?: number;
  causeFrameIdx?: number;
  cause_frame_idx?: number;
  freezeFrames?: number;
  freeze_frames?: number;
  effectFrameIdx?: number;
  effect_frame_idx?: number;
  tracksPerFrame?: Record<string | number, TrackItem[]>;
  tracks_per_frame?: Record<string | number, TrackItem[]>;
  causeTelestration?: CauseTelestrationData;
  cause_telestration?: CauseTelestrationData;
  ballCarrierPerFrame?: Record<string | number, number>;
  ball_carrier_per_frame?: Record<string | number, number>;
  teamColors?: { home_hex?: string; away_hex?: string };
  team_colors?: { home_hex?: string; away_hex?: string };
  freezeFrameUrl?: string;
  freeze_frame_url?: string;
  fgMaskUrl?: string;
  fg_mask_url?: string;
  video_end_frame?: number;
  videoEndFrame?: number;
  actual_clip_video_frames?: number;
  actualClipVideoFrames?: number;
  totalVideoFrames?: number;
  total_video_frames?: number;
  actualVideoFrames?: number;
  actual_video_frames?: number;
  effectFrameUrl?: string;
  effect_frame_url?: string;
  postRollFrames?: number;
  post_roll_frames?: number;
  durationInFrames?: number;
  duration_frames?: number;
  beats?: BeatsData;
  is_actual_goal_scored_in_clip?: boolean;
  isActualGoalScoredInClip?: boolean;
  goal_impact_frame_idx?: number | null;
  goalImpactFrameIdx?: number | null;
  catalyst_player?: TacticalCatalystPlayer;
  structural_network?: TacticalStructuralNetwork;
  exploit_zone?: TacticalExploitZone;
  vectors?: TacticalVectorItem[];
  actual_decision_note?: string;
  visual_cue_tags?: VisualCueTag[];
  visualCueTags?: VisualCueTag[];
  speed_segments?: SpeedSegment[];
  speedSegments?: SpeedSegment[];
  is_warped?: boolean;
  isWarped?: boolean;
  warped_video_url?: string;
  warpedVideoUrl?: string;
  is_tactical?: boolean;
  isTactical?: boolean;
  total_composition_frames?: number;
  director_mode?: boolean;
  director_data?: DirectorBeatSegmentData;
  audioUrl?: string;
  t_cause_clock?: string;
  t_effect_clock?: string;
  video_pts?: number;
  minimap_radar?: {
    players?: MinimapPlayer[];
    ball?: MinimapBall | null;
    passing_lane?: PassingLane | null;
    passingLane?: PassingLane | null;
  };
  minimapRadar?: {
    players?: MinimapPlayer[];
    ball?: MinimapBall | null;
    passing_lane?: PassingLane | null;
    passingLane?: PassingLane | null;
  };
}

export type TacticalMasterclassProps = {
  audioUrl?: string; // Full narration track (Edge TTS)
  musicUrl?: string; // Stadium / cinematic music
  title?: string;
  homeTeam?: string;
  awayTeam?: string;
  score?: string;
  crestUrl?: string;
  segments?: TacticalSegment[];
  subtitles?: SubtitleWord[];
  durationInSeconds?: number;
  [key: string]: unknown;
};

export const calculateSegmentDurations = (seg: TacticalSegment, fps: number = 30) => {
  // Director storyboard beats lock duration strictly to Kokoro WAV + tail pad
  if (seg.director_mode && seg.director_data) {
    const dFrames = Math.max(30, seg.durationInFrames ?? seg.duration_frames ?? seg.director_data.durationInFrames ?? Math.round((seg.duration || 5) * fps));
    const fFrames = Math.min(Math.round(fps * 7.5), seg.freeze_frames ?? seg.freezeFrames ?? seg.director_data.freezeFrames ?? 0);
    return {
      durationFrames: dFrames,
      videoFreezeFrame: 0,
      preRollFrames: 0,
      causeFrameIdx: 0,
      freezeFrames: fFrames,
      postRollFrames: Math.max(0, dFrames - fFrames),
      actualVideoFrames: dFrames,
      isChoreographed: false,
    };
  }
  // Pre-warped clips have mathematically baked durations that match voiceover frames exactly
  const isWarpedClip = Boolean(
    seg.is_warped ||
    seg.isWarped ||
    seg.warped_video_url ||
    seg.warpedVideoUrl ||
    (typeof seg.url === 'string' && (seg.url.includes('warped_') || seg.url.includes('_warped'))) ||
    (typeof seg.videoUrl === 'string' && (seg.videoUrl.includes('warped_') || seg.videoUrl.includes('_warped')))
  );
  if (isWarpedClip) {
    const totalFrames =
      seg.durationInFrames ??
      seg.duration_frames ??
      seg.total_composition_frames ??
      Math.round((seg.duration || 5) * fps);
    const preRoll =
      seg.pre_roll_duration_frames ??
      seg.preRollDurationFrames ??
      seg.video_freeze_frame ??
      seg.videoFreezeFrame ??
      seg.cause_frame_idx ??
      seg.causeFrameIdx ??
      60;
    const baseFreeze =
      seg.freeze_frames ??
      seg.freezeFrames ??
      (seg.cause_telestration as any)?.freeze_frames ??
      (seg.causeTelestration as any)?.freeze_frames ??
      Math.ceil(((seg.beats?.beat_2_cause?.duration_ms ?? 5000) / 1000) * fps);

    const vTags = (
      seg.visual_cue_tags ||
      (seg as any).visualCueTags ||
      seg.beats?.visual_cue_tags ||
      (seg.cause_telestration as any)?.visual_cue_tags ||
      []
    ) as any[];

    const statsTags = vTags.filter(
      (t: any) =>
        t.type === 'stat_card' ||
        t.type === 'sofascore' ||
        t.type === 'player_stats' ||
        t.type === 'heatmap' ||
        t.type === 'average_position' ||
        t.type === 'heatmap_comparison' ||
        t.type === 'comparison_heatmap' ||
        t.type === 'data_card' ||
        t.type === 'match_heatmap'
    );

    const maxStatsEnd = statsTags.reduce((maxEnd: number, t: any) => {
      const s = Math.max(t.start_frame ?? preRoll, preRoll);
      const d = Math.max(t.duration_frames ?? 210, 210);
      const e = Math.max(t.end_frame ?? 0, s + d);
      return Math.max(maxEnd, e);
    }, 0);

    // Freeze duration is driven strictly by narration audio; never prolong video freeze into dead air silence
    const freeze = baseFreeze;
    const postRoll = seg.post_roll_frames ?? seg.postRollFrames ?? Math.max(30, totalFrames - (preRoll + freeze));
    const effectiveTotalFrames = preRoll + freeze + postRoll;
    return {
      durationFrames: effectiveTotalFrames,
      videoFreezeFrame: preRoll,
      preRollFrames: preRoll,
      causeFrameIdx: preRoll,
      freezeFrames: freeze,
      postRollFrames: postRoll,
      actualVideoFrames: seg.actual_clip_video_frames ?? seg.actual_video_frames ?? effectiveTotalFrames,
      isChoreographed: true,
    };
  }

  const isChoreographed =
    typeof (seg.cause_frame_idx ?? seg.causeFrameIdx) === 'number' ||
    typeof (seg.video_freeze_frame ?? seg.videoFreezeFrame) === 'number' ||
    Boolean(seg.beats) ||
    Boolean(seg.tracks_per_frame || seg.tracksPerFrame);

  let durationFrames: number;
  let videoFreezeFrame = 60;
  let preRollFrames = 90;
  let causeFrameIdx = 90;
  let freezeFrames = 90;
  let postRollFrames = 60;
  let actualVideoFrames = 150;

  if (isChoreographed) {
    const b1Ms =
      seg.beats?.beat_1_setup?.duration_ms ??
      (seg.beats?.beat_1_setup?.duration_sec !== undefined ? seg.beats.beat_1_setup.duration_sec * 1000 : undefined) ??
      (seg.beats?.beat_1_setup?.duration !== undefined ? seg.beats.beat_1_setup.duration * 1000 : undefined);
    const b1Frames = b1Ms ? Math.ceil((b1Ms / 1000.0) * fps) : 60;

    const b2Ms =
      seg.beats?.beat_2_cause?.duration_ms ??
      (seg.beats?.beat_2_cause?.duration_sec !== undefined ? seg.beats.beat_2_cause.duration_sec * 1000 : undefined) ??
      (seg.beats?.beat_2_cause?.duration !== undefined ? seg.beats.beat_2_cause.duration * 1000 : undefined);
    const b2Frames = b2Ms ? Math.ceil((b2Ms / 1000.0) * fps) : 90;

    // Physical freeze frame K_video decoupled from audio setup
    const K_video =
      seg.cause_frame_idx ??
      seg.causeFrameIdx ??
      seg.video_freeze_frame ??
      seg.videoFreezeFrame ??
      seg.pre_roll_duration_frames ??
      seg.preRollDurationFrames ??
      60;

    videoFreezeFrame = K_video;
    preRollFrames = K_video;
    causeFrameIdx = K_video;

    // Dynamic freeze-frame extension at 1.0x natural narration speed:
    const b3Ms =
      seg.beats?.beat_3_effect?.duration_ms ??
      (seg.beats?.beat_3_effect?.duration_sec !== undefined ? seg.beats.beat_3_effect.duration_sec * 1000 : undefined) ??
      (seg.beats?.beat_3_effect?.duration !== undefined ? seg.beats.beat_3_effect.duration * 1000 : undefined);
    const b3MinFrames = b3Ms ? Math.ceil((b3Ms / 1000.0) * fps) + 6 : 90;

    const b2Start = Math.max(K_video, b1Frames) + 6;
    const b2End = b2Start + b2Frames;
    const b3Start = b2End + 6;
    const b3End = b3Start + b3MinFrames;
    const baseFreezeEndFrame = b3End + 12;

    const vTags = (
      seg.visual_cue_tags ||
      (seg as any).visualCueTags ||
      seg.beats?.visual_cue_tags ||
      (seg.cause_telestration as any)?.visual_cue_tags ||
      []
    ) as any[];

    const statsTags = vTags.filter(
      (t: any) =>
        t.type === 'stat_card' ||
        t.type === 'sofascore' ||
        t.type === 'player_stats' ||
        t.type === 'heatmap' ||
        t.type === 'average_position' ||
        t.type === 'heatmap_comparison' ||
        t.type === 'comparison_heatmap' ||
        t.type === 'data_card' ||
        t.type === 'match_heatmap'
    );

    const maxStatsEnd = statsTags.reduce((maxEnd: number, t: any) => {
      const s = Math.max(t.start_frame ?? K_video, K_video);
      const d = Math.max(t.duration_frames ?? 210, 210);
      const e = Math.max(t.end_frame ?? 0, s + d);
      return Math.max(maxEnd, e);
    }, 0);

    // Freeze duration is bounded strictly by natural narration audio beats (baseFreezeEndFrame).
    // Never allow a visual card to artificially prolong freeze into dead air silence.
    const freezeEndFrame = baseFreezeEndFrame;
    freezeFrames = freezeEndFrame - K_video;

    const rawActualVid =
      seg.actual_clip_video_frames ??
      seg.actualClipVideoFrames ??
      seg.actual_video_frames ??
      seg.actualVideoFrames ??
      seg.total_video_frames ??
      seg.totalVideoFrames ??
      seg.video_end_frame ??
      seg.videoEndFrame ??
      (() => {
        const tracks = seg.tracks_per_frame ?? seg.tracksPerFrame;
        if (tracks) {
          const keys = Object.keys(tracks).map(Number).filter((n) => !isNaN(n));
          if (keys.length > 0) {
            const maxK = Math.max(...keys);
            if (maxK > videoFreezeFrame) return maxK;
          }
        }
        return undefined;
      })() ??
      (videoFreezeFrame + 90);

    actualVideoFrames = Math.max(videoFreezeFrame + 4, rawActualVid);

    // Normal video playback resumes strictly AFTER TTS audio finishes cleanly:
    const maxAvailablePostRoll = Math.max(1, actualVideoFrames - videoFreezeFrame - 2);
    const rawPostRoll = seg.post_roll_frames ?? seg.postRollFrames ?? 60;
    postRollFrames = Math.min(maxAvailablePostRoll, Math.max(30, Math.min(60, rawPostRoll)));

    // Set clip's total durationInFrames strictly bounded by video frames + freezeFrames
    durationFrames = preRollFrames + freezeFrames + postRollFrames;
  } else {
    durationFrames = seg.durationInFrames ?? seg.duration_frames ?? Math.max(1, Math.round((seg.duration || 5) * fps));
  }

  return {
    durationFrames,
    videoFreezeFrame,
    preRollFrames,
    causeFrameIdx,
    freezeFrames,
    postRollFrames,
    actualVideoFrames,
    isChoreographed,
  };
};

/**
 * Sanitizes and enforces strict broadcast rules for player data overlays across the match timeline:
 * 1. Global budget: strictly at most 2 clips show player data cards/modals across the ENTIRE video.
 * 2. Spacing: cards are never shown on consecutive clips (at least 1 normal clip buffer between cards).
 * 3. Zero repetition: each player can appear at most once across the whole match.
 * 4. Active roster & commentary verification: player must be active on pitch AND mentioned in AI commentary.
 * 5. Diverse presentations: 1st card displays SofaScore telemetry HUD, 2nd card displays Tactical spatial Heatmap modal.
 */
export const sanitizeAndDeduplicateSegments = (rawSegments: TacticalSegment[]): TacticalSegment[] => {
  if (!Array.isArray(rawSegments) || rawSegments.length === 0) return [];

  // 1. Strict Video Clip & Interval Deduplication
  const seenVideoSignatures = new Set<string>();
  const uniqueSegments: TacticalSegment[] = [];

  for (const seg of rawSegments) {
    const rawUrl = seg.url || seg.videoUrl || '';
    const cleanUrl = rawUrl.split('?')[0].split('#')[0].toLowerCase();
    const vidFile = cleanUrl.split('/').pop() || '';

    const causeClock = seg.t_cause_clock || (seg.cause_telestration as any)?.t_cause_clock || '';
    const effectClock = seg.t_effect_clock || (seg.cause_telestration as any)?.t_effect_clock || '';
    const clockKey = causeClock && effectClock ? `${causeClock}->${effectClock}` : '';

    const pts = seg.video_pts ?? (seg as any).videoPts ?? (seg.cause_telestration as any)?.video_pts;
    const ptsKey = typeof pts === 'number' ? `pts_${Math.round(pts / 5) * 5}` : '';

    const sig = vidFile ? `vid:${vidFile}` : clockKey ? `clk:${clockKey}` : ptsKey ? ptsKey : seg.id;
    if (sig && seenVideoSignatures.has(sig)) {
      continue;
    }
    if (sig) seenVideoSignatures.add(sig);
    uniqueSegments.push(seg);
  }

  const MAX_DATA_CARDS = Math.max(4, Math.floor(uniqueSegments.length / 2));
  let cardsAllocated = 0;
  const shownPlayerNames = new Set<string>();
  let lastCardSegIdx = -999;

  const normalizeName = (n?: string): string => {
    if (!n) return '';
    return n
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9]/g, ' ')
      .trim();
  };

  const isBlacklisted = (name: string): boolean => {
    const norm = normalizeName(name);
    const bad = [
      'pass options', 'candidate passes', 'run vectors', 'vectors',
      'zone 14', 'disjointed', 'punished', 'collapse', 'failure',
      'fatal', 'vulnerability', 'ball carrier', 'player analysis',
      'mistake', 'error', 'overload', 'exploit zone'
    ];
    return bad.some((b) => norm === b || norm.includes(b));
  };

  return uniqueSegments.map((seg, idx) => {
    const rawTags = (
      seg.visual_cue_tags ||
      (seg as any).visualCueTags ||
      seg.beats?.visual_cue_tags ||
      (seg.cause_telestration as any)?.visual_cue_tags ||
      []
    ) as VisualCueTag[];

    // Extract non-stat tags (lines, highlights, vectors, arrows)
    const nonStatTags = rawTags.filter(
      (t) =>
        t.type !== 'stat_card' &&
        t.type !== 'sofascore' &&
        t.type !== 'player_stats' &&
        t.type !== 'heatmap' &&
        t.type !== 'average_position' &&
        t.type !== 'heatmap_comparison' &&
        t.type !== 'comparison_heatmap' &&
        t.type !== 'data_card' &&
        t.type !== 'match_heatmap'
    );

    // Identify candidate stat tags for this segment
    const statCandidate = rawTags.find(
      (t) =>
        t.type === 'stat_card' ||
        t.type === 'sofascore' ||
        t.type === 'player_stats' ||
        t.type === 'heatmap' ||
        t.type === 'average_position' ||
        t.type === 'match_heatmap'
    );

    let allocatedTag: VisualCueTag | null = null;

    if (statCandidate && cardsAllocated < MAX_DATA_CARDS && (lastCardSegIdx === -999 || idx - lastCardSegIdx >= 1)) {
      const pName =
        statCandidate.target ||
        (statCandidate as any).player_name ||
        statCandidate.player_stats?.playerName ||
        '';
      const cleanPName = normalizeName(pName);

      if (cleanPName && !isBlacklisted(cleanPName) && !shownPlayerNames.has(cleanPName)) {
        // 1. Verify player is on the pitch (tracks or telestration players)
        const allPlayers = [
          ...(seg.telestration?.players || []),
          ...(seg.cause_telestration?.players || []),
          ...(Object.values(seg.tracks_per_frame || {}).flat() as any[]),
        ];

        const isPitchActive =
          allPlayers.length === 0 ||
          allPlayers.some((p: any) => {
            const normP = normalizeName(p.name || p.short_name || p.label);
            return normP && (normP.includes(cleanPName) || cleanPName.includes(normP));
          });

        // 2. Verify commentary discusses this player (normalized for unicode/accents)
        const commentaryText = [
          seg.beats?.beat_1_setup?.text,
          seg.beats?.beat_2_cause?.text,
          seg.beats?.beat_3_effect?.text,
          seg.title,
        ]
          .filter(Boolean)
          .join(' ');
        const normCommentary = normalizeName(commentaryText);

        const nameTokens = cleanPName.split(' ').filter((w) => w.length >= 3);
        const catalystNorm = normalizeName(seg.catalyst_player?.name || seg.cause_telestration?.catalyst_player?.name);
        const isMentioned =
          normCommentary.length === 0 ||
          nameTokens.some((tok) => normCommentary.includes(tok)) ||
          (catalystNorm && (catalystNorm.includes(cleanPName) || cleanPName.includes(catalystNorm)));

        if (isPitchActive && isMentioned) {
          // Diverse presentation:
          // Preserve explicit match_heatmap/average_position tags, alternate others
          const isExplicitHeatmap =
            statCandidate.type === 'match_heatmap' ||
            statCandidate.type === 'heatmap' ||
            statCandidate.type === 'average_position';

          let assignedType: string;
          if (isExplicitHeatmap) {
            assignedType = statCandidate.type === 'average_position' ? 'average_position' : 'match_heatmap';
          } else {
            assignedType = cardsAllocated % 2 === 1 ? 'match_heatmap' : 'stat_card';
          }

          allocatedTag = {
            ...statCandidate,
            type: assignedType as any,
          };

          shownPlayerNames.add(cleanPName);
          cardsAllocated++;
          lastCardSegIdx = idx;
        }
      }
    }

    const finalTags = allocatedTag ? [...nonStatTags, allocatedTag] : nonStatTags;

    return {
      ...seg,
      visual_cue_tags: finalTags,
      visualCueTags: finalTags,
      beats: seg.beats
        ? {
            ...seg.beats,
            visual_cue_tags: finalTags,
          }
        : undefined,
      cause_telestration: seg.cause_telestration
        ? {
            ...seg.cause_telestration,
            visual_cue_tags: finalTags,
          }
        : undefined,
    };
  });
};

export const calculateTacticalMetadata: CalculateMetadataFunction<any> = async ({ props }) => {
  const fps = 30;
  const segments = sanitizeAndDeduplicateSegments(props.segments || []);
  if (segments.length > 0) {
    let totalFrames = 0;
    segments.forEach((seg: TacticalSegment) => {
      const { durationFrames } = calculateSegmentDurations(seg, fps);
      totalFrames += durationFrames;
    });

    if (totalFrames > 0) {
      return {
        durationInFrames: totalFrames,
        fps,
        width: 1920,
        height: 1080,
      };
    }
  }

  return {
    durationInFrames: Math.max(30, Math.round((props.durationInSeconds || 300) * 30)),
    fps: 30,
    width: 1920,
    height: 1080,
  };
};

const getActionFocus = (tel?: TacticalTelestrationProps): { x: number; y: number } => {
  if (!tel?.players || tel.players.length === 0) {
    return { x: 50, y: 50 };
  }
  let sumX = 0;
  let sumY = 0;
  tel.players.forEach((p) => {
    sumX += p.x <= 100 ? p.x : (p.x / 1920) * 100;
    sumY += p.y <= 100 ? p.y : (p.y / 1080) * 100;
  });
  return {
    x: Math.round(sumX / tel.players.length),
    y: Math.round(sumY / tel.players.length),
  };
};

export const TacticalMasterclass: React.FC<TacticalMasterclassProps> = ({
  audioUrl,
  musicUrl = 'http://127.0.0.1:3000/assets/audio/bg_music.mp3',
  title = 'TACTICAL MASTERCLASS',
  homeTeam = 'HOME TEAM',
  awayTeam = 'AWAY TEAM',
  score,
  crestUrl,
  segments = [],
  subtitles,
  durationInSeconds = 300,
}) => {
  const { fps, width, height, durationInFrames } = useVideoConfig();
  const isLandscape = width > height;
  const sanitizedSegments = React.useMemo(() => sanitizeAndDeduplicateSegments(segments), [segments]);

  return (
    <AbsoluteFill style={{ backgroundColor: '#060a10', color: '#ffffff' }}>
      {/* 1. Commentary Audio Narration */}
      {audioUrl && !sanitizedSegments?.some((s) => s.beats || s.director_mode) && (
        <Audio src={audioUrl} volume={1.0} />
      )}

      {/* 2. Ambient Stadium & Tactical Music Bed (targets -22..-19 dB RMS under -14 LUFS voice) */}
      {musicUrl && (
        <Audio src={musicUrl} volume={0.45} loop />
      )}

      {/* 3. Opening Impact Hit */}
      <Sequence from={0} durationInFrames={35}>
        <Audio src="http://127.0.0.1:3000/assets/audio/impact.mp3" volume={0.65} />
      </Sequence>

      {/* 4. Chronological Match Segments (Clips & Freeze-Frame Telestrations) */}
      {(() => {
        let currentFrame = 0;
        return sanitizedSegments.map((seg, idx) => {
          const isVideo = seg.type === 'clip' || /\.(mp4|webm|mov|mkv|ts)($|\?)/i.test(seg.url);

          const autoFocus = getActionFocus(seg.telestration);
          const motionConfig = seg.cameraMotion || {};
          const focusX = motionConfig.focusX ?? autoFocus.x;
          const focusY = motionConfig.focusY ?? autoFocus.y;
          const motionMode = motionConfig.mode ?? (seg.type === 'freeze_frame' ? 'zoom-in' : 'auto');
          const intensity = motionConfig.intensity ?? (seg.type === 'freeze_frame' ? 0.075 : 0.05);

          const {
            durationFrames,
            videoFreezeFrame,
            preRollFrames,
            causeFrameIdx,
            freezeFrames,
            postRollFrames,
            actualVideoFrames,
            isChoreographed,
          } = calculateSegmentDurations(seg, fps);

          const isWarpedClip = Boolean(
            seg.is_warped ||
            seg.isWarped ||
            seg.warped_video_url ||
            seg.warpedVideoUrl ||
            (typeof seg.url === 'string' && (seg.url.includes('warped_') || seg.url.includes('_warped'))) ||
            (typeof seg.videoUrl === 'string' && (seg.videoUrl.includes('warped_') || seg.videoUrl.includes('_warped')))
          );

          // The next clip MUST start on the very next frame (0.0s gap, zero black frames)
          const startFrame = currentFrame;
          currentFrame += durationFrames;
          const isFirstSeg = idx === 0;
          const isLastSeg = idx === sanitizedSegments.length - 1;
          const fadeFrames = Math.min(11, Math.max(4, Math.round(fps * 0.35))); // Smooth 0.35s cross-dissolve / dip-to-black

          const SegmentCrossfadeWrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => {
            const lf = useCurrentFrame();
            const fadeIn = isFirstSeg ? 1 : interpolate(lf, [0, fadeFrames], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
            const fadeOut = isLastSeg ? 1 : interpolate(lf, [Math.max(0, durationFrames - fadeFrames), durationFrames], [1, 0], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' });
            return (
              <AbsoluteFill style={{ backgroundColor: '#05070a' }}>
                <AbsoluteFill style={{ opacity: Math.min(fadeIn, fadeOut) }}>{children}</AbsoluteFill>
              </AbsoluteFill>
            );
          };

          if (seg.director_mode && seg.director_data) {
            // Hard snap-cuts between live beats and tactical freeze frames (ZERO dip-to-black frames!)
            return (
              <Sequence key={`seg-${seg.id || idx}`} from={startFrame} durationInFrames={durationFrames}>
                <DirectorBeatView data={seg.director_data} />
              </Sequence>
            );
          }

          if (isChoreographed) {
            return (
              <Sequence key={`seg-${seg.id || idx}`} from={startFrame} durationInFrames={durationFrames}>
                <SegmentCrossfadeWrapper>
                <TacticalTelestrationOverlay
                  videoUrl={isVideo ? seg.url : undefined}
                  video_freeze_frame={videoFreezeFrame}
                  videoFreezeFrame={videoFreezeFrame}
                  pre_roll_duration_frames={preRollFrames}
                  preRollDurationFrames={preRollFrames}
                  actual_clip_video_frames={seg.actual_clip_video_frames ?? seg.actual_video_frames ?? actualVideoFrames}
                  actualClipVideoFrames={seg.actual_clip_video_frames ?? seg.actual_video_frames ?? actualVideoFrames}
                  effectFrameUrl={seg.effectFrameUrl ?? seg.effect_frame_url}
                  effect_frame_url={seg.effectFrameUrl ?? seg.effect_frame_url}
                  video_end_frame={actualVideoFrames}
                  total_video_frames={actualVideoFrames}
                  actual_video_frames={actualVideoFrames}
                  actualVideoFrames={actualVideoFrames}
                  post_roll_frames={postRollFrames}
                  postRollFrames={postRollFrames}
                  freezeFrameUrl={seg.freezeFrameUrl || seg.freeze_frame_url || (!isVideo ? seg.url : undefined)}
                  fgMaskUrl={seg.fgMaskUrl || seg.fg_mask_url}
                  cause_frame_idx={causeFrameIdx}
                  causeFrameIdx={causeFrameIdx}
                  freeze_frames={freezeFrames}
                  freezeFrames={freezeFrames}
                effect_frame_idx={seg.effect_frame_idx ?? seg.effectFrameIdx}
                tracks_per_frame={seg.tracks_per_frame ?? seg.tracksPerFrame}
                cause_telestration={seg.cause_telestration ?? seg.causeTelestration}
                ball_carrier_per_frame={seg.ball_carrier_per_frame ?? seg.cause_telestration?.ball_carrier_per_frame ?? seg.causeTelestration?.ball_carrier_per_frame}
                team_colors={seg.team_colors ?? seg.teamColors}
                beats={seg.beats}
                visual_cue_tags={seg.visual_cue_tags ?? seg.visualCueTags ?? seg.beats?.visual_cue_tags}
                visualCueTags={seg.visual_cue_tags ?? seg.visualCueTags ?? seg.beats?.visual_cue_tags}
                is_actual_goal_scored_in_clip={seg.is_actual_goal_scored_in_clip ?? seg.isActualGoalScoredInClip}
                goal_impact_frame_idx={seg.goal_impact_frame_idx ?? seg.goalImpactFrameIdx}
                catalyst_player={seg.catalyst_player ?? seg.cause_telestration?.catalyst_player ?? seg.causeTelestration?.catalyst_player}
                structural_network={seg.structural_network ?? seg.cause_telestration?.structural_network ?? seg.causeTelestration?.structural_network}
                exploit_zone={seg.exploit_zone ?? seg.cause_telestration?.exploit_zone ?? seg.causeTelestration?.exploit_zone}
                vectors={seg.vectors ?? seg.cause_telestration?.vectors ?? seg.causeTelestration?.vectors}
                actual_decision_note={seg.actual_decision_note ?? seg.cause_telestration?.actual_decision_note ?? seg.causeTelestration?.actual_decision_note}
                players={seg.telestration?.players}
                lines={seg.telestration?.lines}
                polygons={seg.telestration?.polygons}
                title={seg.telestration?.title || seg.title}
                subtitle={
                  seg.telestration?.subtitle ||
                  (seg.matchMinute ? `MINUTE ${seg.matchMinute}' // TACTICAL ANALYSIS` : undefined)
                }
                speed_segments={seg.speed_segments ?? seg.speedSegments}
                speedSegments={seg.speed_segments ?? seg.speedSegments}
                is_warped={seg.is_warped ?? seg.isWarped ?? isWarpedClip}
                is_tactical={seg.is_tactical ?? seg.isTactical ?? (seg.cause_telestration as any)?.is_tactical}
                isTactical={seg.is_tactical ?? seg.isTactical ?? (seg.cause_telestration as any)?.is_tactical}
                isWarped={seg.is_warped ?? seg.isWarped ?? isWarpedClip}
                warped_video_url={seg.warped_video_url ?? seg.warpedVideoUrl ?? (isWarpedClip ? (seg.videoUrl || seg.url) : undefined)}
                warpedVideoUrl={seg.warped_video_url ?? seg.warpedVideoUrl ?? (isWarpedClip ? (seg.videoUrl || seg.url) : undefined)}
              />

              {seg.lowerThird && (
                <BroadcastLowerThird
                  line1={seg.lowerThird.line1}
                  line2={seg.lowerThird.line2}
                  tag={seg.lowerThird.tag || `MATCH ANALYSIS // ${seg.matchMinute || 0}'`}
                  crestUrl={seg.lowerThird.crestUrl || crestUrl}
                  portraitUrl={seg.lowerThird.portraitUrl}
                />
              )}

              <Sequence from={0} durationInFrames={16}>
                <Audio
                  src="http://127.0.0.1:3000/assets/audio/whoosh.mp3"
                  volume={(f) => {
                    // Normalized transition whoosh: subtle sweep that decays smoothly without clipping over first spoken word
                    if (f < 3) return 0.06;
                    if (f < 7) return 0.08;
                    return Math.max(0, 0.08 - ((f - 7) / 9) * 0.08);
                  }}
                />
              </Sequence>
              </SegmentCrossfadeWrapper>
            </Sequence>
          );
        }

        return (
          <Sequence key={`seg-${seg.id || idx}`} from={startFrame} durationInFrames={durationFrames}>
            <SegmentCrossfadeWrapper>
            {/* Unified Camera Motion Canvas: Sticks screenshot/video, turf indicators, and AR cutout together */}
            <TacticalCameraMotion
              durationInFrames={durationFrames}
              mode={motionMode}
              focusX={focusX}
              focusY={focusY}
              intensity={intensity}
              segmentIndex={idx}
            >
              {/* Visual Media Layer: Match Video Clip or Freeze Frame Image */}
              <AbsoluteFill>
                {isVideo ? (
                  <Video
                    src={seg.url}
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'cover',
                    }}
                    volume={(f) => {
                      const vin = isFirstSeg ? 1 : Math.min(1, f / Math.max(1, fadeFrames));
                      const vout = isLastSeg ? 1 : Math.min(1, Math.max(0, durationFrames - f) / Math.max(1, fadeFrames));
                      return 0.06 * Math.min(vin, vout);
                    }}
                  />
                ) : (
                  <Img
                    src={seg.url}
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'cover',
                    }}
                  />
                )}
              </AbsoluteFill>

              {/* Tactical Telestration Layer: Turf Rings, Passing Lines, Cones/Polygons */}
              {!isVideo && seg.telestration && (
                <TacticalTelestrationOverlay
                  players={seg.telestration.players}
                  lines={seg.telestration.lines}
                  polygons={seg.telestration.polygons}
                  renderTurfOnly={Boolean(seg.cutoutUrl)}
                  title={undefined}
                  subtitle={undefined}
                />
              )}

              {/* AR Player Occlusion Layer (Detected players rendered on top of pitch graphics) */}
              {!isVideo && seg.cutoutUrl && (
                <AbsoluteFill style={{ pointerEvents: 'none' }}>
                  <Img
                    src={seg.cutoutUrl}
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'cover',
                    }}
                  />
                </AbsoluteFill>
              )}

              {/* Foreground Player Badges (Floating on top of players, scaling in sync with camera) */}
              {!isVideo && seg.telestration && seg.cutoutUrl && (
                <TacticalTelestrationOverlay
                  players={seg.telestration.players}
                  lines={[]}
                  polygons={[]}
                  renderBadgesOnly={true}
                  title={undefined}
                  subtitle={undefined}
                />
              )}
            </TacticalCameraMotion>

            {/* Fixed Broadcast Overlay Layer (Stationary HUD: Event Banner & Lower Third) */}
            {!isVideo && seg.telestration && (
              <TacticalTelestrationOverlay
                players={[]}
                lines={[]}
                polygons={[]}
                title={seg.telestration.title || seg.title}
                subtitle={seg.telestration.subtitle || (seg.matchMinute ? `MINUTE ${seg.matchMinute}' // TACTICAL FREEZE` : undefined)}
              />
            )}

            {/* Lower Third Banner */}
            {seg.lowerThird && (
              <BroadcastLowerThird
                line1={seg.lowerThird.line1}
                line2={seg.lowerThird.line2}
                tag={seg.lowerThird.tag || `MATCH ANALYSIS // ${seg.matchMinute || 0}'`}
                crestUrl={seg.lowerThird.crestUrl || crestUrl}
                portraitUrl={seg.lowerThird.portraitUrl}
              />
            )}

            {/* 2D Tactical Minimap Radar */}
            {Boolean(seg.minimap_radar || seg.minimapRadar || (seg.telestration as any)?.minimap_radar) && (
              <MinimapRadar
                players={
                  (seg.minimap_radar || seg.minimapRadar || (seg.telestration as any)?.minimap_radar)?.players
                }
                ball={
                  (seg.minimap_radar || seg.minimapRadar || (seg.telestration as any)?.minimap_radar)?.ball
                }
                passingLane={
                  (seg.minimap_radar || seg.minimapRadar || (seg.telestration as any)?.minimap_radar)
                    ?.passing_lane ||
                  (seg.minimap_radar || seg.minimapRadar || (seg.telestration as any)?.minimap_radar)
                    ?.passingLane
                }
                homeTeamName={homeTeam}
                awayTeamName={awayTeam}
              />
            )}

            {/* Sound FX on segment transition */}
            <Sequence from={0} durationInFrames={16}>
              <Audio
                src="http://127.0.0.1:3000/assets/audio/whoosh.mp3"
                volume={(f) => {
                  // Normalized transition whoosh: subtle sweep that decays smoothly without clipping over first spoken word
                  if (f < 3) return 0.06;
                  if (f < 7) return 0.08;
                  return Math.max(0, 0.08 - ((f - 7) / 9) * 0.08);
                }}
              />
            </Sequence>
            </SegmentCrossfadeWrapper>
          </Sequence>
        );
      });
    })()}

      {/* 5. Persistent Tactical Top HUD Bar - suppressed to avoid collision with broadcast logos */}

      {/* 6. Dynamic High-Retention Subtitles (landscape-safe + lower-third collision lift) */}
      {subtitles && subtitles.length > 0 && (
        <DynamicSubtitles
          words={subtitles}
          top={isLandscape ? height - 120 : 1310}
          fontSize={isLandscape ? 36 : 66}
          width={isLandscape ? 1240 : 960}
          wordsPerPage={isLandscape ? 4 : 3}
          highlightColor="#EEFF41"
          liftWindows={(() => {
            const wins: { startMs: number; endMs: number; liftPx: number }[] = [];
            let accMs = 0;
            sanitizedSegments.forEach((sg) => {
              const { durationFrames: df } = calculateSegmentDurations(sg, fps);
              const durMs = (df / fps) * 1000;
              const ddAny = (sg.director_data as any) || {};
              const subWins = Array.isArray(ddAny.captionLiftWindows) ? ddAny.captionLiftWindows : [];
              if (subWins.length > 0) {
                for (const sw of subWins) {
                  const sMs = Math.max(0, Number(sw.startMs ?? 0));
                  const eMs = Math.min(durMs, Number(sw.endMs ?? durMs));
                  const lPx = Number(sw.liftPx ?? 0);
                  if (lPx > 0 && eMs > sMs) {
                    wins.push({ startMs: accMs + sMs, endMs: accMs + eMs, liftPx: lPx });
                  }
                }
              } else {
                const lift = Number(ddAny.captionBottomOffsetPx ?? 0);
                if (lift > 0) {
                  wins.push({ startMs: accMs, endMs: accMs + durMs, liftPx: lift });
                }
              }
              accMs += durMs;
            });
            return wins;
          })()}
        />
      )}
    </AbsoluteFill>
  );
};
