// Archive row lab. Each structure is the site's own row (renderArchiveTalk),
// rearranged by the rules in archive-lab.css, so promoting one means moving its
// CSS into static/css/components/archive.css and nothing else. The timeline
// went live that way: it is structure 0, drawn with the site's own class.

import { loadSpeakersFromCsv, getTalkSpeakers } from "/static/js/data/speakers.js";
import { isBreakEntry, isCalledOff } from "/static/js/data/talk-status.js";
import { groupPastTalksBySeason } from "/static/js/data/archive-schedule.js";
import { renderArchiveTalk } from "/static/js/render/archive.js";
import { escapeHtml } from "/static/js/utils/html.js";
import { parseMaterialLinks } from "/static/js/utils/materials.js";
import { bindFlyerLightbox } from "/static/js/ui/lightbox.js";
import { activateMotion } from "/static/js/ui/reveal.js";

const LOOKS = [
  {
    id: "timeline",
    listClass: "archive-talk-list--timeline",
    name: "Live: timeline",
    note: "What the site shows now. Each talk hangs from a dot on a line running down the semester, with the speaker in a small card. Holidays read as gold pauses on the line.",
    chips: "main"
  },
  {
    id: "split",
    name: "Table rows",
    note: "The previous look: one framed list per semester, talk on the left and speaker on the right, with a boxed date.",
    chips: "main"
  },
  {
    id: "rail",
    name: "Chips under the date",
    note: "Flyers, slides and video stack under the date, so the left edge becomes a 'when, and what it left behind' rail and the talk text stays clean.",
    chips: "date"
  },
  {
    id: "lead",
    name: "Speaker first",
    note: "The person leads the row with a larger photo, and the talk sits to the right. Reads as 'who came', which suits an archive people scan for names.",
    chips: "main"
  },
  {
    id: "byline",
    name: "Byline",
    note: "No right-hand column. The speaker is a byline between the title and the description, like an article, so the text can use the full width.",
    chips: "main"
  },
  {
    id: "cards",
    name: "Cards",
    note: "Each talk is a card: date and chips on top, speaker in the footer. More visual, and much shorter per semester, but descriptions are clipped to three lines.",
    chips: "date"
  },
  {
    id: "index",
    name: "Compact index",
    note: "One line per talk with no description: date, title, small photo and name, chips. A whole semester fits on one screen. Could pair with a click to expand.",
    chips: "main"
  }
];

const params = new URLSearchParams(location.search);
const state = {
  rows: params.get("rows") === "semester" ? "semester" : "sample",
  width: params.get("width") === "phone" ? "phone" : "desktop"
};

let semesters = [];

// One row of each kind the archive has to cope with, so no structure is judged
// on the easy case alone.
const pickSample = (talks) => {
  const wanted = [
    (talk) => talk.flyers && talk.description,
    (talk) => isBreakEntry(talk),
    (talk) => getTalkSpeakers(talk).length > 1,
    (talk) => parseMaterialLinks(talk.materials).length > 0 && !isBreakEntry(talk),
    (talk) => isCalledOff(talk),
    (talk) => !isBreakEntry(talk) && !talk.hasProfile,
    (talk) => !isBreakEntry(talk) && (talk.talkTitle || "").length > 70
  ];
  const picked = [];
  wanted.forEach((test) => {
    const match = talks.find((talk) => test(talk) && !picked.includes(talk));
    if (match) {
      picked.push(match);
    }
  });
  return picked;
};

const rowsFor = () => {
  if (state.rows === "semester") {
    return semesters[0]?.talks || [];
  }
  return pickSample(semesters.flatMap((semester) => semester.talks));
};

const stageMarkup = (look, index, talks) => `
  <section class="lab-stage" id="look-${look.id}" aria-labelledby="look-${look.id}-title">
    <header class="lab-stage-head">
      <span class="lab-stage-num" aria-hidden="true">${index}</span>
      <div>
        <h2 id="look-${look.id}-title">${escapeHtml(look.name)}</h2>
        <p>${escapeHtml(look.note)}</p>
      </div>
    </header>
    <div class="lab-archive-frame">
      <div class="archive-talk-list lab-look lab-look--${look.id} ${look.listClass || ""}">
        ${talks.map((talk) => renderArchiveTalk(talk, { chips: look.chips })).join("")}
      </div>
    </div>
  </section>`;

const render = () => {
  const mount = document.querySelector("[data-lab-stages]");
  document.body.dataset.labWidth = state.width;
  const talks = rowsFor();
  mount.innerHTML = LOOKS.map((look, index) => stageMarkup(look, index, talks)).join("");
  activateMotion(mount);
};

const syncControls = () => {
  document.querySelectorAll("[data-lab-controls] input").forEach((input) => {
    input.checked = state[input.name] === input.value;
  });
  history.replaceState(null, "", `?${new URLSearchParams(state)}`);
};

const init = async () => {
  document.documentElement.classList.add("js-motion", "motion-ready");

  document.querySelector("[data-lab-controls]").addEventListener("change", (event) => {
    if (event.target.name in state) {
      state[event.target.name] = event.target.value;
    }
    syncControls();
    render();
  });

  const talks = await loadSpeakersFromCsv({ featuredOnly: false });
  semesters = groupPastTalksBySeason(talks);
  const label = document.querySelector('input[name="rows"][value="semester"] + span');
  if (label && semesters[0]) {
    label.textContent = semesters[0].heading;
  }
  syncControls();
  render();
  bindFlyerLightbox();
};

init();
