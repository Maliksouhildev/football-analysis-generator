import React, { useMemo } from 'react';
import { interpolate, spring, useCurrentFrame, useVideoConfig } from 'remotion';

export interface SubtitleWord {
  word: string;
  startMs: number;
  endMs: number;
  highlight?: boolean;
  beatId?: string;
  beatEndMs?: number;
}

export interface SubtitleLiftWindow {
  startMs: number;
  endMs: number;
  liftPx: number;
}

export interface DynamicSubtitlesProps {
  words?: SubtitleWord[];
  highlightColor?: string; // Default: '#FFD700' (Bright Gold)
  defaultColor?: string; // Default: '#FFFFFF'
  fontSize?: number; // Default: 66px
  top?: number; // Default: 1310px (directly below 16:9 match clip in 9:16 layout)
  width?: number; // Default: 960px
  zIndex?: number; // Default: 80
  wordsPerPage?: number; // Default: 3 or 4
  liftWindows?: SubtitleLiftWindow[];
  style?: React.CSSProperties;
}

interface SubtitlePage {
  words: SubtitleWord[];
  startMs: number;
  endMs: number;
}

/**
 * DynamicSubtitles
 * 
 * High-retention broadcast subtitle component:
 * - Word-level precision parsed into pages of 3 to 4 words max.
 * - Bold Montserrat / The Bold Font styling with thick black stroke and bottom drop-shadow.
 * - Active spoken word switches to Bright Gold (#FFD700) or Tactical Green (#00FF88).
 * - Micro-bounce pop animation (scale 1.0 -> 1.14 -> 1.05 over 6 frames).
 */
export const DynamicSubtitles: React.FC<DynamicSubtitlesProps> = ({
  words = [],
  highlightColor = '#FFD700',
  defaultColor = '#FFFFFF',
  fontSize = 66,
  top = 1310,
  width = 960,
  zIndex = 80,
  wordsPerPage = 3,
  liftWindows = [],
  style,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const currentTimeMs = (frame / fps) * 1000;

  const effectiveWordsPerPage = Math.min(4, Math.max(2, wordsPerPage || 3));

  // Group continuous word stream into small, punchy pages (strict 3 to 4 words max)
  // NEVER merge words across beat boundaries (`beatId`) or large silence gaps (> 850ms),
  // and clamp every page's endMs <= beatEndMs so captions clear IMMEDIATELY at cuts.
  const pages = useMemo<SubtitlePage[]>(() => {
    if (!words || words.length === 0) return [];

    const sortedWords = [...words].sort((a, b) => a.startMs - b.startMs);
    const result: SubtitlePage[] = [];

    let idx = 0;
    while (idx < sortedWords.length) {
      const chunk: SubtitleWord[] = [sortedWords[idx]];
      const curBeatId = sortedWords[idx].beatId;
      idx += 1;

      while (chunk.length < effectiveWordsPerPage && idx < sortedWords.length) {
        const prev = chunk[chunk.length - 1];
        const cand = sortedWords[idx];
        const sameBeat = curBeatId === undefined && cand.beatId === undefined
          ? true
          : cand.beatId === curBeatId;
        const gapMs = cand.startMs - prev.endMs;
        if (!sameBeat || gapMs > 850) {
          break;
        }
        chunk.push(cand);
        idx += 1;
      }

      const chunkStart = chunk[0].startMs;
      const lastWord = chunk[chunk.length - 1];
      const lastWordEnd = lastWord.endMs;
      const nextWord = idx < sortedWords.length ? sortedWords[idx] : undefined;

      let pageEnd: number;
      if (nextWord) {
        const nextSameBeat = curBeatId === undefined && nextWord.beatId === undefined
          ? true
          : nextWord.beatId === curBeatId;
        const gapToNext = nextWord.startMs - lastWordEnd;
        if (!nextSameBeat || gapToNext > 850) {
          // Clear cleanly before a beat cut or silence gap instead of hanging on screen
          pageEnd = Math.min(nextWord.startMs - 50, lastWordEnd + 350);
        } else {
          pageEnd = Math.max(lastWordEnd, nextWord.startMs - 50);
        }
      } else {
        pageEnd = lastWordEnd + 350;
      }

      // Hard clamp at beatEndMs so captions NEVER bleed across a beat cut
      const beatCap = lastWord.beatEndMs ?? chunk[0].beatEndMs;
      if (typeof beatCap === 'number' && Number.isFinite(beatCap)) {
        pageEnd = Math.min(pageEnd, Math.max(lastWordEnd, beatCap - 20));
      }

      result.push({
        words: chunk,
        startMs: chunkStart,
        endMs: Math.max(lastWordEnd, pageEnd),
      });
    }

    return result;
  }, [words, effectiveWordsPerPage]);

  // Find currently active page
  const activePage = pages.find(
    (p) => currentTimeMs >= p.startMs && currentTimeMs <= p.endMs
  );

  if (!activePage) {
    return null;
  }

  // Smoothly lift captions above high-contrast TV lower-third banners when colliding
  let activeLiftPx = 0;
  for (const lw of liftWindows) {
    if (lw.liftPx > 0 && currentTimeMs >= lw.startMs && currentTimeMs <= lw.endMs) {
      const rampMs = 250;
      const inP = Math.min(1, (currentTimeMs - lw.startMs) / rampMs);
      const outP = Math.min(1, (lw.endMs - currentTimeMs) / rampMs);
      activeLiftPx = Math.max(activeLiftPx, lw.liftPx * Math.min(inP, outP));
    }
  }
  const effectiveTop = Math.max(40, top - activeLiftPx);

  return (
    <div
      style={{
        position: 'absolute',
        top: `${Math.round(effectiveTop)}px`,
        left: '50%',
        transform: 'translateX(-50%)',
        width: `${width}px`,
        zIndex,
        pointerEvents: 'none',
        display: 'flex',
        flexWrap: 'wrap',
        justifyContent: 'center',
        alignItems: 'center',
        textAlign: 'center',
        columnGap: '16px',
        rowGap: '8px',
        ...style,
      }}
    >
      {activePage.words.map((item, idx) => {
        const isCurrentWord = currentTimeMs >= item.startMs && currentTimeMs <= item.endMs;
        const isHighlighted = isCurrentWord || Boolean(item.highlight);

        // Snappy Remotion spring pop mapped to CSS scale for viral Hormozi look
        const wordStartFrame = Math.round((item.startMs / 1000) * fps);
        const relFrame = Math.max(0, frame - wordStartFrame);
        const wordEndFrame = Math.round((item.endMs / 1000) * fps);

        const popSpring = spring({
          fps,
          frame: relFrame,
          config: { damping: 10, mass: 0.4, stiffness: 220 },
        });

        const decaySpring = spring({
          fps,
          frame: Math.max(0, frame - wordEndFrame),
          config: { damping: 14, mass: 0.45, stiffness: 190 },
        });

        // Subtle pop capped at 1.12 so adjacent words NEVER collide/concatenate
        const popScale = interpolate(
          popSpring,
          [0, 0.4, 0.75, 1.0],
          [1.0, 1.12, 1.05, 1.07],
          { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }
        );

        const decayScale = interpolate(decaySpring, [0, 1], [1.07, 1.0], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
        });

        let scale = 1.0;
        if (isCurrentWord) {
          scale = popScale;
        } else if (currentTimeMs > item.endMs && frame - wordEndFrame < 8) {
          scale = decayScale;
        } else if (item.highlight) {
          scale = 1.04;
        }

        const fillColor = isHighlighted ? highlightColor : defaultColor;

        return (
          <span
            key={`sub-${activePage.startMs}-${idx}`}
            style={{
              display: 'inline-block',
              margin: '0 4px',
              fontFamily: 'Montserrat, "The Bold Font", sans-serif',
              fontWeight: 900,
              fontSize: `${fontSize}px`,
              textTransform: 'uppercase',
              lineHeight: 1.15,
              color: fillColor,
              WebkitTextStroke: '5px #000000',
              paintOrder: 'stroke fill',
              filter: 'drop-shadow(0px 3px 6px rgba(0,0,0,0.7))',
              transform: `scale(${scale})`,
              transformOrigin: 'center bottom',
              willChange: 'transform, color',
              letterSpacing: '0.5px',
            }}
          >
            {item.word}
          </span>
        );
      })}
    </div>
  );
};
