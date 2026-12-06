// Break card lab. Renders candidate looks for the hero card between semesters,
// each one fed by the real schedule: the semester that just ended and the one
// after it. Lab-only; nothing in static/ imports this file.

import { loadSpeakersFromCsv, getTalkSpeakers, speakerKey } from "/static/js/data/speakers.js";
import { isBreakEntry, isCalledOff } from "/static/js/data/talk-status.js";
import {
  formatSeasonHeading,
  getBreakMessage,
  getNextSemester,
  parseSeason
} from "/static/js/data/semester-schedule.js";
import { seasonAnchorId } from "/static/js/data/archive-schedule.js";
import { pageData } from "/static/js/data/page-data.js";
import { parseIsoDate } from "/static/js/utils/dates.js";
import { escapeHtml } from "/static/js/utils/html.js";
import { icon } from "/static/js/ui/icons.js";
import { renderBreakCard } from "/static/js/render/break-card.js";

const SHORT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const shortDate = (iso = "") => {
  const parsed = parseIsoDate(iso);
  return parsed ? `${SHORT_MONTHS[parsed.month - 1]} ${parsed.day}` : "";
};

const dayNumber = (iso = "") => {
  const parsed = parseIsoDate(iso);
  return parsed ? Date.UTC(parsed.year, parsed.month - 1, parsed.day) / 86400000 : 0;
};

const initials = (name = "") =>
  name
    .replace(/^Dr\.\s+/i, "")
    .split(/\s+/)
    .filter((part) => /^\p{L}/u.test(part))
    .map((part) => part[0].toUpperCase())
    .slice(0, 2)
    .join("");

// Stroke glyphs on the same 24px grid as static/js/ui/icons.js.
const glyph = (paths, className = "break-glyph") =>
  `<svg class="${className}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${paths}</svg>`;

const GLYPH_PATHS = {
  snowflake:
    '<path d="M12 2.5v19M3.8 7.25l16.4 9.5M20.2 7.25 3.8 16.75M9.6 4.4 12 6.8l2.4-2.4M9.6 19.6l2.4-2.4 2.4 2.4"></path>',
  // The watermark is drawn large, where the plain flake looks bare.
  snowflakeLarge:
    '<path d="M12 2v20M3.3 7l17.4 10M20.7 7 3.3 17M9.5 4.2 12 6.7l2.5-2.5M9.5 19.8l2.5-2.5 2.5 2.5M3.9 11.3l3.4-.9-.9-3.4M20.1 12.7l-3.4.9.9 3.4M6.4 17l.9-3.4-3.4-.9M17.6 7l-.9 3.4 3.4.9"></path>',
  sun:
    '<circle cx="12" cy="12" r="4"></circle><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M19.1 4.9l-1.8 1.8M6.7 17.3l-1.8 1.8"></path>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"></path>',
  pause: '<path d="M9 6v12M15 6v12"></path>'
};

const BREAKS = {
  winter: { label: "Winter Break", term: "Fall", glyph: "snowflake" },
  summer: { label: "Summer Break", term: "Spring", glyph: "sun" }
};

// The semester a break follows is the latest one of its term with talks on the
// books, so the lab always shows a real semester rather than an invented one.
const buildContext = (allTalks, kind) => {
  const breakInfo = BREAKS[kind];
  const endedKey = [...new Set(allTalks.map((talk) => talk.season))]
    .filter((key) => parseSeason(key)?.term === breakInfo.term)
    .sort()
    .pop();
  const ended = parseSeason(endedKey);
  const next = getNextSemester(ended);

  const rows = allTalks
    .filter((talk) => talk.season === endedKey && talk.talkDate)
    .sort((left, right) => left.talkDate.localeCompare(right.talkDate));
  const isHeld = (talk) => talk.talkTitle && !isBreakEntry(talk) && !isCalledOff(talk);
  const held = rows.filter(isHeld);

  const speakers = new Set();
  held.forEach((talk) =>
    getTalkSpeakers(talk)
      .filter((speaker) => speaker.hasProfile)
      .forEach((speaker) => speakers.add(speakerKey(speaker.name)))
  );

  const first = rows[0]?.talkDate || "";
  const last = rows[rows.length - 1]?.talkDate || "";
  const mailButton = pageData.hero.content.buttons.find((button) => button.icon === "mail");

  return {
    kind,
    breakLabel: breakInfo.label,
    glyphName: breakInfo.glyph,
    glyph: glyph(GLYPH_PATHS[breakInfo.glyph]),
    ended: formatSeasonHeading(endedKey),
    next: formatSeasonHeading(next.seasonKey),
    nextTerm: next.term,
    nextYear: next.year,
    rows,
    held,
    isHeld,
    talkCount: held.length,
    speakerCount: speakers.size,
    weeks: first && last ? Math.round((dayNumber(last) - dayNumber(first)) / 7) + 1 : rows.length,
    range: `${shortDate(first)} – ${shortDate(last)}`,
    recent: held.slice(-3).reverse(),
    archiveHref: `/archive/#${seasonAnchorId(endedKey)}`,
    mailHref: mailButton?.href || "/#community"
  };
};

// ---- shared fragments -----------------------------------------------------

const pill = (glyphMarkup, text) =>
  `<p class="seminar-label">${glyphMarkup}<span>${escapeHtml(text)}</span></p>`;

const action = (label, href) =>
  `<a class="break-action" href="${escapeHtml(href)}"><span>${escapeHtml(label)}</span>${glyph(
    GLYPH_PATHS.arrow
  )}</a>`;

const metaRow = (iconMarkup, inner) =>
  `<div class="meta-row"><span class="meta-icon">${iconMarkup}</span><span>${inner}</span></div>`;

const mailLink = (c, label = "Join the mailing list") =>
  `<a class="break-link" href="${escapeHtml(c.mailHref)}">${escapeHtml(label)}</a>`;

const stat = (value, label) =>
  `<div class="break-stat"><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(String(value))}</dd></div>`;

const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

// ---- look 0: what the site shows today -------------------------------------

const renderCurrent = (c) => `
  <div class="seminar-card-body">
    <p class="seminar-label">${icon("calendar")}<span>Next Seminar: TBA</span></p>
    <p class="seminar-description schedule-break-message">${escapeHtml(getBreakMessage(c.kind))}</p>
  </div>`;

// ---- look 1: semester wrap -------------------------------------------------

const renderWrap = (c) => `
  <div class="seminar-card-body break-card break-card--wrap" data-break="${c.kind}">
    ${pill(c.glyph, c.breakLabel)}
    <h2 class="seminar-title">That’s a wrap on ${escapeHtml(c.ended)}</h2>
    <p class="seminar-description">Thank you to every speaker, and to everyone who joined in the room and on Zoom. The seminar returns in ${escapeHtml(
      c.next
    )}.</p>
    <dl class="break-stats">
      ${stat(c.talkCount, "Talks")}
      ${stat(c.speakerCount, "Speakers")}
      ${stat(c.weeks, "Weeks")}
    </dl>
    <div class="seminar-meta">
      ${metaRow(icon("calendar"), `${escapeHtml(c.next)} schedule: to be announced`)}
      ${metaRow(icon("mail"), `${mailLink(c)} to hear when it is posted`)}
    </div>
    <div class="break-actions">${action(`Browse ${c.ended} talks`, c.archiveHref)}</div>
  </div>`;

// ---- look 2: intermission rail ---------------------------------------------

const railReadout = (talk) =>
  [shortDate(talk.talkDate), talk.talkTitle, talk.name].filter(Boolean).join(" · ");

const renderRail = (c) => {
  const lastHeld = c.held[c.held.length - 1];
  const slots = c.rows
    .map((talk, index) => {
      const held = c.isHeld(talk);
      const classes = ["break-rail-dot", held ? "is-held" : "is-off", talk === lastHeld ? "is-last" : ""]
        .filter(Boolean)
        .join(" ");
      const readout = held
        ? railReadout(talk)
        : `${shortDate(talk.talkDate)} · ${isCalledOff(talk) ? "Called off" : talk.talkTitle}`;
      return `<span class="break-rail-slot" style="--i:${index}" data-readout="${escapeHtml(
        readout
      )}"><span class="${classes}"></span></span>`;
    })
    .join("");
  const defaultReadout = lastHeld ? `Last talk: ${railReadout(lastHeld)}` : "";

  return `
  <div class="seminar-card-body break-card break-card--rail" data-break="${c.kind}">
    ${pill(glyph(GLYPH_PATHS.pause), "Intermission")}
    <h2 class="seminar-title">Back in ${escapeHtml(c.next)}</h2>
    <p class="seminar-description">${escapeHtml(c.ended)} is complete: ${plural(
      c.talkCount,
      "talk"
    )} over ${plural(c.weeks, "week")}. The ${escapeHtml(c.next)} schedule will appear here once it is set.</p>
    <div class="break-rail-wrap" aria-hidden="true" data-rail>
      <div class="break-rail">
        <div class="break-rail-done">${slots}</div>
        <div class="break-rail-pause"><span class="break-rail-badge">${c.glyph}</span></div>
        <div class="break-rail-next">
          <span class="break-rail-dot is-next"></span>
          <span class="break-rail-dot is-next"></span>
          <span class="break-rail-dot is-next"></span>
        </div>
      </div>
      <div class="break-rail-legend">
        <span><strong>${escapeHtml(c.ended)}</strong>${escapeHtml(c.range)}</span>
        <span><strong>${escapeHtml(c.next)}</strong>Dates TBA</span>
      </div>
      <p class="break-readout" data-rail-readout data-default="${escapeHtml(defaultReadout)}">${escapeHtml(
        defaultReadout
      )}</p>
    </div>
    <div class="break-actions">
      ${action(`${c.ended} archive`, c.archiveHref)}
      ${action("Join the mailing list", c.mailHref)}
    </div>
  </div>`;
};

// ---- look 3: postcard (now live; drawn by the site's own module) ------------

const renderPostcard = (c) => renderBreakCard(c);

// ---- look 4: catch up ------------------------------------------------------

const reelItem = (c, talk) => {
  const primary = getTalkSpeakers(talk)[0] || talk;
  const photo = primary.image
    ? `<img src="${escapeHtml(primary.image)}" alt="" loading="lazy" data-reel-photo>`
    : "";
  return `
    <li>
      <a class="break-reel-item" href="${escapeHtml(c.archiveHref)}">
        <span class="break-reel-photo">${photo}<span${photo ? " hidden" : ""}>${escapeHtml(
          initials(primary.name || talk.name)
        )}</span></span>
        <span class="break-reel-copy">
          <span class="break-reel-title">${escapeHtml(talk.talkTitle)}</span>
          <span class="break-reel-meta">${escapeHtml(shortDate(talk.talkDate))} · ${escapeHtml(talk.name)}</span>
        </span>
        ${glyph(GLYPH_PATHS.arrow, "break-glyph break-reel-arrow")}
      </a>
    </li>`;
};

const renderReel = (c) => `
  <div class="seminar-card-body break-card break-card--reel" data-break="${c.kind}">
    ${pill(c.glyph, "Between Semesters")}
    <h2 class="seminar-title">Catch up on ${escapeHtml(c.ended)}</h2>
    <ul class="break-reel">
      ${c.recent.map((talk) => reelItem(c, talk)).join("")}
    </ul>
    <div class="seminar-meta">
      ${metaRow(
        icon("presentation"),
        `<a class="break-link" href="${escapeHtml(c.archiveHref)}">All ${plural(c.talkCount, "talk")} from ${escapeHtml(
          c.ended
        )}</a>`
      )}
      ${metaRow(icon("calendar"), `${escapeHtml(c.next)} schedule: coming soon`)}
    </div>
  </div>`;

// ---- look 5: marquee -------------------------------------------------------

const renderMarquee = (c) => `
  <div class="seminar-card-body break-card break-card--marquee" data-break="${c.kind}">
    ${glyph(GLYPH_PATHS[`${c.glyphName}Large`] || GLYPH_PATHS[c.glyphName], "break-watermark")}
    <p class="break-kicker">${c.glyph}<span>${escapeHtml(c.breakLabel)}</span></p>
    <h2 class="break-marquee">
      <span class="break-marquee-pre">The seminar is back in</span>
      <span class="break-marquee-term">${escapeHtml(c.nextTerm)}</span>
      <span class="break-marquee-year">${escapeHtml(String(c.nextYear))}</span>
    </h2>
    <p class="break-marquee-sub">The schedule will be posted here. ${mailLink(c)} to hear first.</p>
    <div class="break-marquee-foot">
      <span>${escapeHtml(c.ended)} · ${plural(c.talkCount, "talk")} · ${plural(c.speakerCount, "speaker")}</span>
      <a class="break-link break-link-arrow" href="${escapeHtml(c.archiveHref)}"><span>Archive</span>${glyph(
        GLYPH_PATHS.arrow
      )}</a>
    </div>
  </div>`;

// ---- look 6: ticket --------------------------------------------------------

// Decorative only: bar widths come from the talk dates so each semester's stub
// is its own, but the pattern carries no information.
const ticketBars = (c) =>
  c.held
    .flatMap((talk) => {
      const day = parseIsoDate(talk.talkDate)?.day || 1;
      return [1 + (day % 3), 1 + ((day >> 2) % 2)];
    })
    .map((width, index) => `<span style="--w:${width}"${index % 2 ? ' class="is-gap"' : ""}></span>`)
    .join("");

const renderTicket = (c) => `
  <div class="seminar-card-body break-card break-card--ticket" data-break="${c.kind}">
    <div class="break-ticket">
      <div class="break-ticket-main">
        <p class="break-ticket-over">${c.glyph}<span>${escapeHtml(c.breakLabel)} · AI Seminar</span></p>
        <h2 class="break-ticket-title"><span>Back in</span>${escapeHtml(c.next)}</h2>
        <dl class="break-ticket-fields">
          <div><dt>Dates</dt><dd>To be announced</dd></div>
          <div><dt>Admission</dt><dd>Free · room + Zoom</dd></div>
        </dl>
      </div>
      <div class="break-ticket-stub">
        <p class="break-ticket-stub-over">${escapeHtml(c.ended)}</p>
        <p class="break-ticket-stub-num">${c.talkCount}<span>talks</span></p>
        <div class="break-ticket-bars" aria-hidden="true">${ticketBars(c)}</div>
      </div>
    </div>
    <div class="break-actions">
      ${action(`${c.ended} archive`, c.archiveHref)}
      ${action("Join the mailing list", c.mailHref)}
    </div>
  </div>`;

// ---- stages ----------------------------------------------------------------

const LOOKS = [
  {
    id: "current",
    name: "Current",
    note: "What the site shows today, for comparison. A “Next Seminar: TBA” pill over one line of centre-weight text, in a card sized for a full talk.",
    render: renderCurrent
  },
  {
    id: "wrap",
    name: "Semester wrap",
    note: "Closest to the talk card it replaces: same pill, title, ruled description and meta rows, so the hero keeps its shape. The figures are counted from the CSV.",
    render: renderWrap
  },
  {
    id: "rail",
    name: "Intermission",
    note: "The semester as a rail of weeks, a pause, then the next term. Gold dots are talks held; small ticks are holidays and called-off weeks. Hover a dot to read the talk.",
    render: renderRail
  },
  {
    id: "postcard",
    name: "Postcard (live)",
    note: "The look the site now uses. Illustration-led. A drawn scene per break with a postmark carrying the semester’s talk count. The scene sits inside the card, so the seasonal theme still stacks on top of the hero.",
    render: renderPostcard
  },
  {
    id: "reel",
    name: "Catch up",
    note: "Puts the break to use: the last three talks of the semester with their speakers, each leading to the archive.",
    render: renderReel
  },
  {
    id: "marquee",
    name: "Marquee",
    note: "Type only. One fact, set large: when the seminar is back. The quietest of the six under a busy seasonal theme.",
    render: renderMarquee
  },
  {
    id: "ticket",
    name: "Ticket",
    note: "A gold ticket for next term with a torn stub for the one just finished. The loudest look; the stub drops below the ticket on a phone.",
    render: renderTicket
  }
];

const state = {
  kind: new URLSearchParams(location.search).get("break") === "summer" ? "summer" : "winter",
  width: new URLSearchParams(location.search).get("width") === "phone" ? "phone" : "desktop"
};

let talks = [];

const stageMarkup = (look, index, context) => `
  <section class="lab-stage" id="look-${look.id}" aria-labelledby="look-${look.id}-title">
    <header class="lab-stage-head">
      <span class="lab-stage-num" aria-hidden="true">${index}</span>
      <div>
        <h2 id="look-${look.id}-title">${escapeHtml(look.name)}</h2>
        <p>${escapeHtml(look.note)}</p>
      </div>
    </header>
    <div class="lab-backdrop">
      <div class="lab-backdrop-media" aria-hidden="true"></div>
      <div class="lab-backdrop-overlay" aria-hidden="true"></div>
      <aside class="next-seminar" aria-label="${escapeHtml(look.name)} look">${look.render(context)}</aside>
    </div>
  </section>`;

const bindRail = (root) => {
  root.querySelectorAll("[data-rail]").forEach((rail) => {
    const readout = rail.querySelector("[data-rail-readout]");
    rail.addEventListener("pointerover", (event) => {
      const slot = event.target.closest("[data-readout]");
      if (slot) {
        readout.textContent = slot.dataset.readout;
      }
    });
    rail.addEventListener("pointerleave", () => {
      readout.textContent = readout.dataset.default;
    });
  });
};

const render = () => {
  const mount = document.querySelector("[data-lab-stages]");
  const context = buildContext(talks, state.kind);
  document.body.dataset.labWidth = state.width;
  mount.innerHTML = LOOKS.map((look, index) => stageMarkup(look, index, context)).join("");
  bindRail(mount);
};

const syncControls = () => {
  document.querySelectorAll("[data-lab-controls] input").forEach((input) => {
    input.checked = state[input.name === "break" ? "kind" : "width"] === input.value;
  });
  const params = new URLSearchParams({ break: state.kind, width: state.width });
  history.replaceState(null, "", `?${params}`);
};

const init = async () => {
  // The site's boot script sets this in <head>; the lab adds it here so the
  // card rows take the same entrance the real hero card has.
  document.documentElement.classList.add("js-motion", "motion-ready");

  // A portrait that fails to load falls back to the speaker's initials.
  document.addEventListener(
    "error",
    (event) => {
      if (event.target.matches?.("[data-reel-photo]")) {
        event.target.nextElementSibling.hidden = false;
        event.target.remove();
      }
    },
    true
  );

  document.querySelector("[data-lab-controls]").addEventListener("change", (event) => {
    if (event.target.name === "break") {
      state.kind = event.target.value;
    } else if (event.target.name === "width") {
      state.width = event.target.value;
    }
    syncControls();
    render();
  });
  document.querySelector("[data-lab-replay]").addEventListener("click", render);

  talks = await loadSpeakersFromCsv({ featuredOnly: false });
  syncControls();
  render();
};

init();
