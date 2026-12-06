import { groupPastTalksBySeason } from "../data/archive-schedule.js";
import { loadSpeakersFromCsv } from "../data/speakers.js";
import { isBreakEntry, isCalledOff } from "../data/talk-status.js";
import { getTalkSpeakers, speakerProfileHref } from "../data/speakers.js";
import { speakerInitials } from "./sections.js";
import {
  statusClasses,
  statusDataAttrs,
  statusReasonMarkup,
  statusTagMarkup,
  statusTitleMarkup
} from "./talk-status-markup.js";
import { qs } from "../utils/dom.js";
import { escapeHtml } from "../utils/html.js";
import { dateBadge, readableDate } from "../utils/dates.js";
import { parseMaterialLinks } from "../utils/materials.js";
import { flyerTriggerAttrs, parseFlyerList } from "../utils/flyers.js";

const formatTalkCount = (count = 0) => {
  if (count === 1) {
    return "1 talk";
  }
  return `${count} talks`;
};

// Called-off talks stay in the archive so the semester's history is complete,
// but they were never given, so they are counted separately.
const formatSemesterCount = (talks = []) => {
  const calledOff = talks.filter(isCalledOff).length;
  const held = formatTalkCount(talks.length - calledOff);
  return calledOff ? `${held} · ${calledOff} called off` : held;
};

// Flyers ride in the same chip row as slides and video: from a reader's point
// of view a poster is one more thing the talk left behind.
const renderMaterials = (talk = {}) => {
  const links = parseMaterialLinks(talk.materials);
  const flyers = parseFlyerList(talk.flyers, talk.talkTitle);
  if (!links.length && !flyers.length) {
    return "";
  }
  const flyerItem = flyers.length
    ? `<li><button class="flyer-chip" type="button" data-flyer-set="${escapeHtml(
        flyerTriggerAttrs(flyers, talk.talkTitle)
      )}">${escapeHtml(flyers.length > 1 ? `Flyers (${flyers.length})` : "Flyer")}</button></li>`
    : "";
  return `
    <ul class="archive-materials">
      ${flyerItem}${links
        .map(
          (link) =>
            `<li><a class="archive-material-link" href="${escapeHtml(link.href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(link.label)}</a></li>`
        )
        .join("")}
    </ul>
  `;
};

// Who gave the talk: portrait (or initials), linked name, then role and home
// institution. Only listed profiles carry a role; anyone else is name-only.
const renderArchiveSpeaker = (speaker = {}) => {
  const name = speaker.name || "Speaker TBA";
  const listed = Boolean(speaker.hasProfile);
  const role = listed ? speaker.title : "";
  const home = listed
    ? [speaker.department, speaker.affiliation].filter(Boolean).join(", ")
    : "";
  const image = listed && speaker.image
    ? `<img data-fade src="${escapeHtml(speaker.image)}" alt="" width="48" height="48" loading="lazy" decoding="async" onerror="this.remove(); this.nextElementSibling.hidden = false;">`
    : "";

  return `
    <li class="archive-speaker">
      <span class="archive-speaker-photo" aria-hidden="true">
        ${image}<span ${image ? "hidden" : ""}>${escapeHtml(speakerInitials(name))}</span>
      </span>
      <span class="archive-speaker-copy">
        <span class="archive-speaker-line">
          <a class="archive-speaker-name" href="${escapeHtml(speakerProfileHref(speaker))}">${escapeHtml(name)}</a>${
            role ? `<span class="archive-speaker-role"><span aria-hidden="true"> · </span>${escapeHtml(role)}</span>` : ""
          }
        </span>
        ${home ? `<span class="archive-speaker-home">${escapeHtml(home)}</span>` : ""}
      </span>
    </li>
  `;
};

// A holiday row has nobody presenting, so it gets no speaker block.
const renderArchiveSpeakers = (talk = {}) => {
  if (isBreakEntry(talk)) {
    return "";
  }
  // An event row with a placeholder name ("-") has nobody to show either.
  const speakers = getTalkSpeakers(talk);
  const list = (speakers.length ? speakers : [talk]).filter((speaker) =>
    /\p{L}/u.test(speaker.name || "")
  );
  if (!list.length) {
    return "";
  }
  return `
    <div class="archive-talk-speakers">
      <p class="archive-speakers-label">Presented by</p>
      <ul class="archive-speaker-list">${list.map(renderArchiveSpeaker).join("")}</ul>
    </div>
  `;
};

// `chips` says where the flyer, slides and video chips sit: under the talk
// description ("main"), or under the date ("date"). The site uses "main"; the
// other placement is tried out in planning/archive-lab.html.
export const renderArchiveTalk = (talk, { chips = "main" } = {}) => {
  const materials = renderMaterials(talk);
  const badge = dateBadge(talk.talkDate);
  const description = talk.description
    ? `<p class="archive-talk-description">${escapeHtml(talk.description)}</p>`
    : "";

  return `
    <article class="${["archive-talk", ...statusClasses(talk)].join(" ")}"${statusDataAttrs(talk)} data-reveal="up">
      <div class="archive-talk-when">
        <div class="archive-talk-date">
          <span class="sr-only">${escapeHtml(readableDate(talk.talkDate))}</span>
          <span class="archive-date-month" aria-hidden="true">${escapeHtml(badge.month)}</span>
          <span class="archive-date-day" aria-hidden="true">${escapeHtml(badge.day)}</span>
        </div>
        ${chips === "date" ? materials : ""}
      </div>
      <div class="archive-talk-main">
        <h3 class="archive-talk-title">${statusTitleMarkup(talk, talk.talkTitle || "Talk TBA")}</h3>
        ${isCalledOff(talk) ? `<p class="archive-talk-status">${statusTagMarkup(talk)}${statusReasonMarkup(talk)}</p>` : ""}
        ${description}
        ${chips === "date" ? "" : materials}
      </div>
      ${renderArchiveSpeakers(talk)}
    </article>
  `;
};

const renderSemesterSection = (semester) => `
  <section id="${escapeHtml(semester.anchorId)}" class="archive-semester" aria-labelledby="${escapeHtml(semester.anchorId)}-title">
    <header class="archive-semester-header" data-reveal="up">
      <h2 id="${escapeHtml(semester.anchorId)}-title">${escapeHtml(semester.heading)}</h2>
      <p class="archive-semester-count">${escapeHtml(formatSemesterCount(semester.talks))}</p>
    </header>
    <div class="archive-talk-list archive-talk-list--timeline">
      ${semester.talks.map((talk) => renderArchiveTalk(talk)).join("")}
    </div>
  </section>
`;

export const renderArchive = async () => {
  const intro = qs("[data-archive-intro]");
  const nav = qs("[data-archive-nav]");
  const content = qs("[data-archive-content]");
  if (!content) {
    return;
  }

  if (intro) {
    intro.innerHTML = `
      <p class="section-kicker">Past Semesters</p>
      <h1 id="archive-title">Seminar Archive</h1>
      <p class="archive-intro-copy">Browse past Artificial Intelligence Seminar talks by semester, with speakers and materials.</p>
    `;
  }

  const talks = await loadSpeakersFromCsv({ featuredOnly: false });
  const semesters = groupPastTalksBySeason(talks);

  if (!semesters.length) {
    if (nav) {
      nav.innerHTML = "";
    }
    content.innerHTML = `<p class="archive-empty">No past talks yet.</p>`;
    return;
  }

  if (nav) {
    nav.innerHTML = `
      <nav class="archive-semester-nav" aria-label="Jump to semester">
        ${semesters
          .map(
            (semester) =>
              `<a class="archive-semester-pill" href="#${escapeHtml(semester.anchorId)}">${escapeHtml(semester.heading)}</a>`
          )
          .join("")}
      </nav>
    `;
  }

  content.innerHTML = semesters.map(renderSemesterSection).join("");
};
