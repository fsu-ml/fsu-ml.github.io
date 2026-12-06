// The hero card between semesters: a drawn scene for the break, a postmark
// carrying the finished semester's talk count, and when the seminar is back.
// Shown by renderHero when neither the current nor the next semester has an
// upcoming talk. Everything on it is counted from speakers.csv.

import { seasonAnchorId } from "../data/archive-schedule.js";
import { formatSeasonHeading, getNextSemester, parseSeason } from "../data/semester-schedule.js";
import { getTalkSpeakers, speakerKey } from "../data/speakers.js";
import { isBreakEntry, isCalledOff } from "../data/talk-status.js";
import { escapeHtml } from "../utils/html.js";

const BREAK_LABELS = { winter: "Winter Break", summer: "Summer Break" };

// Stroke glyphs on the same 24px grid as ui/icons.js.
const glyph = (paths) =>
  `<svg class="break-glyph" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${paths}</svg>`;

const GLYPH_PATHS = {
  winter:
    '<path d="M12 2.5v19M3.8 7.25l16.4 9.5M20.2 7.25 3.8 16.75M9.6 4.4 12 6.8l2.4-2.4M9.6 19.6l2.4-2.4 2.4 2.4"></path>',
  summer:
    '<circle cx="12" cy="12" r="4"></circle><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M19.1 4.9l-1.8 1.8M6.7 17.3l-1.8 1.8"></path>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"></path>'
};

const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

/**
 * What the card says about the semester that just ended. A talk counts if it
 * was held: holiday rows and called-off talks do not. A speaker counts if they
 * have a profile, which leaves out placeholders such as "misc".
 */
export const summariseEndedSemester = (talks = [], endedSeasonKey = "", { mailHref = "" } = {}) => {
  const ended = parseSeason(endedSeasonKey);
  if (!ended) {
    return null;
  }
  const held = talks.filter(
    (talk) =>
      talk.season === endedSeasonKey &&
      talk.talkDate &&
      talk.talkTitle &&
      !isBreakEntry(talk) &&
      !isCalledOff(talk)
  );
  const speakers = new Set();
  held.forEach((talk) =>
    getTalkSpeakers(talk)
      .filter((speaker) => speaker.hasProfile)
      .forEach((speaker) => speakers.add(speakerKey(speaker.name)))
  );
  return {
    kind: ended.term === "Fall" ? "winter" : "summer",
    ended: formatSeasonHeading(endedSeasonKey),
    next: formatSeasonHeading(getNextSemester(ended).seasonKey),
    talkCount: held.length,
    speakerCount: speakers.size,
    archiveHref: `/archive/#${seasonAnchorId(endedSeasonKey)}`,
    mailHref
  };
};

const action = (label, href) =>
  href
    ? `<a class="break-action" href="${escapeHtml(href)}"><span>${escapeHtml(label)}</span>${glyph(
        GLYPH_PATHS.arrow
      )}</a>`
    : "";

const pine = (x, y, h) => {
  const w = h * 0.42;
  return `<path d="M${x} ${y - h}L${x - w * 0.72} ${y - h * 0.46}H${x - w * 0.3}L${x - w} ${y}H${x + w}L${
    x + w * 0.3
  } ${y - h * 0.46}H${x + w * 0.72}Z"></path>`;
};

const WINTER_STARS = [
  [34, 22, 1.1], [78, 46, 0.8], [121, 16, 1.3], [163, 58, 0.7], [205, 28, 1], [248, 12, 0.8],
  [287, 44, 1.2], [326, 20, 0.7], [371, 52, 0.9], [410, 14, 1.2], [446, 38, 0.8], [492, 24, 1.1],
  [516, 60, 0.7], [58, 74, 0.7], [232, 70, 0.8], [468, 72, 0.7]
];

const WINTER_FLAKES = [
  [22, 3.1, 0], [64, 2.2, 2.4], [98, 2.8, 5.1], [141, 1.8, 1.2], [187, 2.6, 3.6], [223, 2, 6.3],
  [262, 3, 0.8], [301, 1.9, 4.4], [344, 2.7, 2.9], [382, 2.1, 7.2], [425, 2.9, 1.7], [463, 1.8, 5.6],
  [498, 2.5, 3.2], [528, 2, 0.4]
];

const winterScene = (uid = "") => `
  <svg class="break-scene-art" viewBox="0 0 540 170" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
    <defs>
      <linearGradient id="bk-sky-winter${uid}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#071226"></stop>
        <stop offset="0.55" stop-color="#231335"></stop>
        <stop offset="1" stop-color="#5a1a38"></stop>
      </linearGradient>
    </defs>
    <rect width="540" height="170" fill="url(#bk-sky-winter${uid})"></rect>
    <g class="break-stars" fill="#fff">
      ${WINTER_STARS.map(
        ([x, y, r], index) => `<circle cx="${x}" cy="${y}" r="${r}" style="--i:${index}"></circle>`
      ).join("")}
    </g>
    <path d="M0 112Q68 86 142 102T292 94T438 100T540 88V170H0Z" fill="#4b4a7c"></path>
    <path d="M0 132Q92 104 196 122T384 114T540 120V170H0Z" fill="#8f9cc9"></path>
    <g fill="#1c1431">
      ${pine(58, 124, 34)}${pine(84, 127, 22)}${pine(336, 119, 30)}${pine(362, 118, 42)}${pine(392, 119, 24)}${pine(498, 121, 28)}
    </g>
    <path d="M0 150Q118 128 248 144T540 138V170H0Z" fill="#e6ecf7"></path>
    <g class="break-snow" fill="#fff">
      ${WINTER_FLAKES.map(
        ([x, r, delay], index) =>
          `<circle cx="${x}" cy="-6" r="${r}" style="--delay:${delay}s; --drift:${index % 2 ? 14 : -10}px; --fall:${
            9 + (index % 4) * 1.6
          }s"></circle>`
      ).join("")}
    </g>
  </svg>`;

const SUMMER_GLINTS = [
  [118, 78], [126, 50], [134, 92], [143, 40], [152, 66], [161, 30]
];

const summerScene = (uid = "") => `
  <svg class="break-scene-art" viewBox="0 0 540 170" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
    <defs>
      <linearGradient id="bk-sky-summer${uid}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#2a0712"></stop>
        <stop offset="0.42" stop-color="#74233a"></stop>
        <stop offset="0.8" stop-color="#cf6a3e"></stop>
        <stop offset="1" stop-color="#f4b85c"></stop>
      </linearGradient>
      <linearGradient id="bk-sea-summer${uid}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#8a3040"></stop>
        <stop offset="1" stop-color="#1c0b1b"></stop>
      </linearGradient>
      <radialGradient id="bk-glow-summer${uid}" cx="0.5" cy="0.5" r="0.5">
        <stop offset="0" stop-color="#fde6ae" stop-opacity="0.75"></stop>
        <stop offset="1" stop-color="#fde6ae" stop-opacity="0"></stop>
      </radialGradient>
    </defs>
    <rect width="540" height="112" fill="url(#bk-sky-summer${uid})"></rect>
    <circle cx="350" cy="110" r="92" fill="url(#bk-glow-summer${uid})"></circle>
    <circle class="break-sun" cx="350" cy="110" r="34" fill="#fde6ae"></circle>
    <path d="M214 52q7-6 13 0q6-6 13 0M258 38q5-4 10 0q5-4 10 0" fill="none" stroke="#2a0712" stroke-width="1.6" stroke-linecap="round" opacity="0.7"></path>
    <rect y="112" width="540" height="58" fill="url(#bk-sea-summer${uid})"></rect>
    <g class="break-glints" fill="#fbd98a">
      ${SUMMER_GLINTS.map(
        ([y, width], index) =>
          `<rect x="${350 - width / 2}" y="${y}" width="${width}" height="3.2" rx="1.6" style="--i:${index}"></rect>`
      ).join("")}
    </g>
    <path d="M0 112h540v2.5H0z" fill="#fde6ae" opacity="0.35"></path>
    <g fill="none" stroke="#17060e" stroke-linecap="round">
      <path d="M78 170Q74 112 96 60" stroke-width="7"></path>
      <path d="M96 60Q68 40 38 58M96 60Q72 26 44 24M96 60Q98 28 126 16M96 60Q124 36 154 46M96 60Q128 56 148 80M96 60Q74 64 58 88" stroke-width="5"></path>
    </g>
    <path d="M0 170V158Q40 150 96 156T190 170Z" fill="#17060e"></path>
  </svg>`;

const postmark = (c, uid = "") => {
  const ring = `FSU SC AI SEMINAR · ${c.ended.toUpperCase()} · `;
  return `
  <svg class="break-postmark" viewBox="0 0 100 100" aria-hidden="true" focusable="false">
    <defs><path id="bk-postmark-arc${uid}" d="M13.5 50a36.5 36.5 0 1 1 73 0a36.5 36.5 0 1 1-73 0"></path></defs>
    <circle class="break-postmark-disc" cx="50" cy="50" r="48"></circle>
    <circle class="break-postmark-ring" cx="50" cy="50" r="46"></circle>
    <circle class="break-postmark-ring" cx="50" cy="50" r="28"></circle>
    <text class="break-postmark-arc"><textPath href="#bk-postmark-arc${uid}" textLength="226" lengthAdjust="spacing">${escapeHtml(
      ring
    )}</textPath></text>
    <text class="break-postmark-num" x="50" y="55" text-anchor="middle">${c.talkCount}</text>
    <text class="break-postmark-unit" x="50" y="66" text-anchor="middle">TALKS</text>
  </svg>`;
};

export const renderBreakCard = (c) => {
  const kind = c.kind === "summer" ? "summer" : "winter";
  const recap = c.talkCount
    ? `${escapeHtml(c.ended)} is in the books: ${plural(c.talkCount, "talk")} from ${plural(
        c.speakerCount,
        "speaker"
      )}. `
    : "";
  return `
  <div class="seminar-card-body break-card break-card--postcard" data-break="${kind}">
    <div class="break-scene">${kind === "winter" ? winterScene() : summerScene()}</div>
    <div class="break-postcard-copy">
      ${c.talkCount ? postmark(c) : ""}
      <p class="break-kicker">${glyph(GLYPH_PATHS[kind])}<span>${BREAK_LABELS[kind]}</span></p>
      <h2 class="seminar-title">See you in ${escapeHtml(c.next)}</h2>
      <p class="break-postcard-line">${recap}The next schedule will be posted here.</p>
      <div class="break-actions">
        ${action(`${c.ended} archive`, c.archiveHref)}
        ${action("Join the mailing list", c.mailHref)}
      </div>
    </div>
  </div>`;
};

/**
 * The same postcard laid out wide, for the schedule sections on a light page:
 * scene on one side, the note on the other. `uid` keeps its SVG gradient ids
 * apart from the hero card's when both are on the homepage.
 */
export const renderBreakBanner = (c, { headingLevel = 3, uid = "-banner" } = {}) => {
  const kind = c.kind === "summer" ? "summer" : "winter";
  const heading = `h${headingLevel}`;
  const recap = c.talkCount
    ? ` In the meantime, all ${plural(c.talkCount, "talk")} from ${escapeHtml(c.ended)} are in the archive.`
    : "";
  return `
  <div class="break-banner" data-reveal="up">
    <div class="break-card break-card--banner" data-break="${kind}">
      <div class="break-scene">${kind === "winter" ? winterScene(uid) : summerScene(uid)}</div>
      <div class="break-postcard-copy">
        ${c.talkCount ? postmark(c, uid) : ""}
        <p class="break-kicker">${glyph(GLYPH_PATHS[kind])}<span>${BREAK_LABELS[kind]}</span></p>
        <${heading} class="break-banner-title">The ${escapeHtml(c.next)} schedule is on its way</${heading}>
        <p class="break-postcard-line">Talks will be listed here as soon as they are confirmed.${recap}</p>
        <div class="break-actions">
          ${action(`${c.ended} archive`, c.archiveHref)}
          ${action("Join the mailing list", c.mailHref)}
        </div>
      </div>
    </div>
  </div>`;
};
