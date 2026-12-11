// CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

// Every click changes `state`, then render() redraws the page from it. The
// match numbers stay in the form. The button first asks Model 1 for items
// (/api/recommend), then has Model 2 re-rank them (/api/rerank).

const DATA = JSON.parse(document.getElementById("game-data").textContent);
const TEAM_SIZE = DATA.team_size;
const IMAGES = "/static/images";
const SLOT_COLORS = { weapon: "var(--weapon)", vitality: "var(--vitality)", spirit: "var(--spirit)" };

const heroesById = new Map(DATA.heroes.map((hero) => [hero.hero_id, hero]));
const itemsById = new Map(DATA.items.map((item) => [item.item_id, item]));

const form = document.getElementById("match-state");
const search = document.getElementById("search");
const scenarioSelect = document.getElementById("scenario");
const slotButtons = [...document.querySelectorAll(".slot")];
const heroTiles = [...document.querySelectorAll(".hero-tile")];
const itemTiles = [...document.querySelectorAll(".item-tile")];

// Slot 0 is you, 1-5 your allies, 6-11 the enemies
function newState() {
    return {
        slots: Array.from({ length: TEAM_SIZE * 2 }, () => ({ heroId: null, items: [] })),
        active: 0,
        tab: "heroes",
        filter: "all",
        query: "",
        scenario: null,  // the real scenario loaded, until something is changed
    };
}

let state = newState();

// ---------- Helpers ----------

function slotLabel(index) {
    if (index === 0) return "You";
    return index < TEAM_SIZE ? `Ally ${index}` : `Enemy ${index - TEAM_SIZE + 1}`;
}

function formatNumber(n) {
    return Number(n || 0).toLocaleString("en-US");
}

// A new element, e.g. makeElement("p", "hint", "No items yet.")
function makeElement(tag, className, text = "") {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    return element;
}

function itemIcon(itemId) {
    const image = document.createElement("img");
    image.src = `${IMAGES}/items/${itemId}.webp`;
    image.alt = "";
    return image;
}

// Every item an owned item is built from (components of components too)
function blockedItems(owned) {
    const blocked = new Set();
    const visit = (itemId) => (itemsById.get(itemId)?.components || []).forEach((component) => {
        if (!blocked.has(component)) { blocked.add(component); visit(component); }
    });
    owned.forEach(visit);
    return blocked;
}

// The form's value for one field (the alive checkbox counts as 1/0)
function fieldValue(name) {
    const field = form.elements[name];
    if (field.type === "checkbox") return field.checked ? "1" : "0";
    return field.value;
}

function setField(name, value) {
    const field = form.elements[name];
    if (field.type === "checkbox") field.checked = Boolean(value);
    else field.value = String(value);
}

// ---------- Actions ----------

function pickHero(heroId) {
    const slot = state.slots[state.active];
    if (state.slots.some((other, i) => i !== state.active && other.heroId === heroId)) return;
    if (slot.heroId !== heroId) slot.items = [];
    slot.heroId = heroId;

    // Draft-style: move on to the next empty slot, then to your items
    const next = state.slots.findIndex((other) => !other.heroId);
    if (next === -1) {
        state.active = 0;
        state.tab = "items";
    } else {
        state.active = next;
    }
    leaveScenario();
    clearRecommendations();
    render();
}

function toggleItem(itemId) {
    const slot = state.slots[state.active];
    if (slot.items.includes(itemId)) {
        slot.items = slot.items.filter((id) => id !== itemId);
    } else {
        if (blockedItems(slot.items).has(itemId) || slot.items.length >= DATA.max_items) return;
        // Buying an upgrade uses up its components
        const parts = blockedItems([itemId]);
        slot.items = slot.items.filter((id) => !parts.has(id)).concat(itemId);
    }
    leaveScenario();
    clearRecommendations();
    render();
}

function clearAll() {
    state = newState();
    form.reset();
    search.value = "";
    scenarioSelect.value = "";
    clearRecommendations();
    render();
}

// Load one of the real purchase moments from assets/scenarios.json
function loadScenario(id) {
    const scenario = DATA.scenarios.find((s) => s.id === id);
    if (!scenario) return;

    state = newState();
    state.slots = scenario.slots.map((slot) => ({ heroId: slot.hero_id, items: slot.items.slice() }));
    state.tab = "items";
    state.scenario = scenario;
    search.value = "";
    form.reset();
    Object.entries(scenario.numbers).forEach(([name, value]) => setField(name, value));

    clearRecommendations();
    render();
}

// A loaded scenario stops being the real moment once anything is changed
function leaveScenario() {
    state.scenario = null;
    scenarioSelect.value = "";
}

// ---------- Rendering ----------

function render() {
    renderSlots();
    renderPicker();
    renderBuild();
    renderMatchState();
    renderChecks();
    renderScenarioNote();
    applyFilters();
}

// "In the real match, Haze bought Toxic Bullets next."
function renderScenarioNote() {
    const note = document.getElementById("scenario-note");
    const scenario = state.scenario;
    note.hidden = !scenario;
    if (!scenario) return;
    const hero = heroesById.get(scenario.slots[0].hero_id);
    const bought = itemsById.get(scenario.bought);
    note.textContent = `In the real match, ${hero.name} bought ${bought ? bought.name : "an item"} next.`;
}

function renderSlots() {
    slotButtons.forEach((button) => {
        const index = Number(button.dataset.slot);
        const slot = state.slots[index];
        const hero = heroesById.get(slot.heroId);
        button.classList.toggle("is-active", index === state.active);
        button.classList.toggle("has-hero", Boolean(hero));
        button.querySelector(".slot-portrait").style.backgroundImage =
            hero ? `url("${IMAGES}/heroes/${hero.hero_id}.webp")` : "";
        button.querySelector(".slot-name").textContent = hero ? hero.name : "Pick hero";
        button.querySelector(".slot-count").textContent =
            `${slot.items.length} item${slot.items.length === 1 ? "" : "s"}`;
        button.setAttribute("aria-label", `${slotLabel(index)}: ${hero ? hero.name : "empty"}`);
    });
}

function renderPicker() {
    document.querySelectorAll(".tab").forEach((button) => {
        const on = button.dataset.tab === state.tab;
        button.classList.toggle("is-active", on);
        button.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.hidden = panel.dataset.panel !== state.tab;
    });
    document.getElementById("slot-filter").hidden = state.tab !== "items";
    document.querySelectorAll(".chip").forEach((chip) =>
        chip.classList.toggle("is-active", chip.dataset.filter === state.filter));
    search.placeholder = state.tab === "heroes" ? "Search heroes" : "Search items";

    const active = state.slots[state.active];
    const hero = heroesById.get(active.heroId);
    const editingSlot = document.getElementById("editing-slot");
    editingSlot.textContent = slotLabel(state.active);
    editingSlot.style.color = state.active < TEAM_SIZE ? "var(--ally)" : "var(--enemy-text)";
    document.getElementById("editing-name").textContent = hero ? hero.name : "no hero yet";

    heroTiles.forEach((tile) => {
        const heroId = Number(tile.dataset.heroId);
        const mine = active.heroId === heroId;
        const taken = !mine && state.slots.some((slot) => slot.heroId === heroId);
        tile.classList.toggle("is-mine", mine);
        tile.classList.toggle("is-taken", taken);
        tile.setAttribute("aria-disabled", String(taken));
    });

    const blocked = blockedItems(active.items);
    itemTiles.forEach((tile) => {
        const itemId = Number(tile.dataset.itemId);
        const owned = active.items.includes(itemId);
        tile.classList.toggle("is-owned", owned);
        tile.classList.toggle("is-blocked", !owned && blocked.has(itemId));
        tile.setAttribute("aria-pressed", String(owned));
    });
}

function renderBuild() {
    const items = state.slots[state.active].items;
    const strip = document.getElementById("build-items");
    document.getElementById("build-count").textContent = items.length;
    strip.replaceChildren();
    if (!items.length) {
        strip.append(makeElement("p", "hint", "No items yet."));
        return;
    }
    items.forEach((itemId) => {
        const item = itemsById.get(itemId);
        const button = makeElement("button", "build-item");
        button.type = "button";
        button.dataset.itemId = itemId;
        button.title = `${item.name}, ${formatNumber(item.cost)} souls (click to remove)`;
        button.setAttribute("aria-label", `Remove ${item.name}`);
        button.style.borderColor = SLOT_COLORS[item.slot];
        button.append(itemIcon(itemId));
        strip.append(button);
    });
}

function renderMatchState() {
    const you = heroesById.get(state.slots[0].heroId);
    document.getElementById("you-name").textContent = you ? you.name : "no hero yet";
    document.querySelectorAll(".ability-name").forEach((label) => {
        const n = Number(label.dataset.ability);
        label.textContent = `${n}. ${you?.abilities[n - 1] || `Ability ${n}`}`;
    });

    const minutes = Number(fieldValue("game_minutes")) || 0;
    const seconds = Math.round(minutes * 60);
    document.getElementById("clock").textContent =
        `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    document.getElementById("health-out").textContent = fieldValue("health");

    // Fill each ability's pips up to its level
    document.querySelectorAll(".pips").forEach((group) => {
        const level = Number(group.querySelector("input:checked")?.value || 0);
        group.querySelectorAll(".pip").forEach((pip) => {
            const pipLevel = Number(pip.querySelector("input").value);
            pip.classList.toggle("is-filled", pipLevel > 0 && pipLevel <= level);
        });
    });

    // "+1,200 ahead" under each Team vs enemy row
    document.querySelectorAll(".duel:not(.duel-head)").forEach((row) => {
        const [ours, theirs] = row.querySelectorAll("input");
        const lead = row.querySelector(".lead");
        const difference = (Number(ours.value) || 0) - (Number(theirs.value) || 0);
        lead.textContent = difference === 0 ? "Even"
            : `${difference > 0 ? "+" : "−"}${formatNumber(Math.abs(difference))} ${difference > 0 ? "ahead" : "behind"}`;
        lead.classList.toggle("is-ahead", difference > 0);
        lead.classList.toggle("is-behind", difference < 0);
    });
}

// The 19 numbers Model 1 reads; each needs these fields filled in
const NUMBER_FIELDS = [
    ["game_minutes"], ["souls"], ["net_worth"], ["level"], ["kills"], ["deaths"],
    ["assists"], ["last_hits"], ["denies"], ["health"], ["alive"],
    ["ability_1"], ["ability_2"], ["ability_3"], ["ability_4"],
    ["team_net_worth", "enemy_net_worth"], ["team_kills", "enemy_kills"],
    ["team_objectives_alive"], ["enemy_objectives_alive"],
];

// Damage in the last 2 minutes, which Model 2 reads
const RECENT_FIELDS = ["recent_gun_taken", "recent_spirit_taken", "recent_melee_taken",
    "recent_damage_dealt"];

// Each checklist row: [done?, detail text]
function checklist() {
    const you = heroesById.get(state.slots[0].heroId);
    const allies = state.slots.slice(1, TEAM_SIZE);
    const enemies = state.slots.slice(TEAM_SIZE);
    const itemCount = (slots) => slots.reduce((total, slot) => total + slot.items.length, 0);
    const numbersSet = NUMBER_FIELDS.filter((names) => names.every((name) => fieldValue(name) !== "")).length;
    const recentSet = RECENT_FIELDS.filter((name) => fieldValue(name) !== "").length;

    return {
        hero: [Boolean(you), you ? you.name : "—"],
        items: [true, `${state.slots[0].items.length} owned`],
        allies: [allies.every((slot) => slot.heroId), `${allies.filter((slot) => slot.heroId).length} / ${allies.length}`],
        enemies: [enemies.every((slot) => slot.heroId), `${enemies.filter((slot) => slot.heroId).length} / ${enemies.length}`],
        ally_items: [true, `${itemCount(allies)} total`],
        enemy_items: [true, `${itemCount(enemies)} total`],
        numbers: [numbersSet === NUMBER_FIELDS.length, `${numbersSet} / ${NUMBER_FIELDS.length}`],
        recent: [recentSet === RECENT_FIELDS.length, `${recentSet} / ${RECENT_FIELDS.length}`],
    };
}

// Recommendations are only asked for once every checklist row is done
function checklistComplete() {
    return Object.values(checklist()).every(([ok]) => ok);
}

function renderChecks() {
    const checks = checklist();
    document.querySelectorAll("#checks li").forEach((row) => {
        const [ok, detail] = checks[row.dataset.check];
        row.classList.toggle("is-ok", ok);
        row.querySelector("span").textContent = detail;
    });

    const ready = checklistComplete();
    recommendButton.disabled = !ready || buttonMode === "reranked";
    recommendButton.title = ready ? "" : "Fill in the whole inputs checklist first";
    if (!recsList.children.length) recsHint.textContent = recommendationHint();
}

// Search box + category chips: hide tiles, tiers and columns that don't match
function applyFilters() {
    const query = state.query.trim().toLowerCase();
    const matches = (tile) => !query || tile.dataset.name.includes(query);

    heroTiles.forEach((tile) => { tile.hidden = !matches(tile); });
    itemTiles.forEach((tile) => { tile.hidden = !matches(tile); });
    document.querySelectorAll(".tier").forEach((tier) => {
        tier.hidden = !tier.querySelector(".item-tile:not([hidden])");
    });
    document.querySelectorAll(".shop-column").forEach((column) => {
        column.hidden = (state.filter !== "all" && column.dataset.slotType !== state.filter)
            || !column.querySelector(".tier:not([hidden])");
    });

    noHeroes.hidden = heroTiles.some((tile) => !tile.hidden);
    noItems.hidden = Boolean(document.querySelector(".shop-column:not([hidden])"));
}

// ---------- Recommendations ----------

const recsList = document.getElementById("recs");
const recsHint = document.getElementById("recs-empty");
const recommendButton = form.querySelector('button[type="submit"]');
const recsToggle = document.getElementById("recs-toggle");
const recsThreats = document.getElementById("recs-threats");
const SHORT_LIST = 5;
let showAllRecs = false;
let model1Recs = [];  // Model 1's last answer

// The one button: "recommend" (Model 1), then "rerank" (Model 2), then
// "reranked" (done). Any change to the game goes back to "recommend".
const BUTTON_TEXT = {
    recommend: "Recommend next item",
    rerank: "Rerank by expected impact",
    reranked: "Reranked by expected impact",
};
let buttonMode = "recommend";

function setButtonMode(mode) {
    buttonMode = mode;
    recommendButton.textContent = BUTTON_TEXT[mode];
    recommendButton.classList.toggle("btn-gold", mode === "recommend");
    recommendButton.classList.toggle("btn-green", mode !== "recommend");
    renderChecks();
}

function updateRecsToggle() {
    const rows = [...recsList.children];
    rows.forEach((row, index) => {
        row.hidden = !showAllRecs && index >= SHORT_LIST;
    });
    recsToggle.hidden = rows.length <= SHORT_LIST;
    recsToggle.textContent = showAllRecs ? "Show Less −" : "Show More +";
    recsToggle.setAttribute("aria-expanded", showAllRecs);
}

recsToggle.addEventListener("click", () => {
    showAllRecs = !showAllRecs;
    updateRecsToggle();
});

function recommendationHint() {
    return checklistComplete()
        ? "Press Recommend for your next buy."
        : "Fill in every row of the inputs checklist to get a recommendation.";
}

// Empty the list and show a message instead
function clearRecommendations(message = recommendationHint()) {
    model1Recs = [];
    showThreats([]);
    setButtonMode("recommend");
    recsList.replaceChildren();
    updateRecsToggle();
    recsHint.hidden = false;
    recsHint.textContent = message;
}

// What is unusual about this game, once above the list
function showThreats(threats) {
    recsThreats.textContent = threats.join(" ");
    recsThreats.hidden = !threats.length;
}

// Model 1's list, or Model 2's re-ranked one
function showRecommendations(recommendations) {
    const before = rowPositions();
    const topScore = Math.max(...recommendations.map((rec) => rec.score));
    recsList.replaceChildren(...recommendations.map((rec, i) => recommendationRow(rec, i + 1, topScore)));
    updateRecsToggle();
    slideFrom(before);
    recsHint.hidden = true;
}

function recommendationRow(rec, rank, topScore) {
    const row = makeElement("li", "rec");
    row.dataset.itemId = rec.item_id;
    row.style.setProperty("--rec-color", SLOT_COLORS[rec.slot]);

    const name = makeElement("strong", "rec-name", rec.name);
    if (rec.model1_rank) name.prepend(rankChange(rec.model1_rank - rank));
    // Mark the item the player really bought
    if (rec.item_id === state.scenario?.bought) {
        row.classList.add("is-real-pick");
        name.append(makeElement("span", "real-pick", "Real pick"));
    }

    const head = makeElement("div", "rec-head");
    head.append(name, makeElement("span", "rec-cost",
        `${formatNumber(rec.cost)} souls, ${Math.round(rec.score * 100)}%`));
    const bar = makeElement("div", "rec-bar");
    const fill = document.createElement("span");
    fill.style.width = `${Math.round((rec.score / topScore) * 100)}%`;
    bar.append(fill);

    const body = makeElement("div", "rec-body");
    body.append(head, bar);
    if (rec.explanation) {
        const why = makeElement("p", "rec-why", rec.explanation);
        why.title = `Model 2 scores it ${rec.lead} higher than the items it passed`;
        body.append(why);
    }
    if (rec.tip) {
        const tip = makeElement("p", "rec-why rec-tip");
        const label = document.createElement("strong");
        label.textContent = "Good here: ";
        tip.append(label, rec.tip);
        body.append(tip);
    }
    row.append(itemIcon(rec.item_id), body);
    return row;
}

// "▲ 3" in green (rose 3 ranks), "▼ 2" in red, "–" if it stayed
function rankChange(change) {
    const ranks = Math.abs(change);
    if (change === 0) {
        const badge = makeElement("span", "rank-change", "–");
        badge.title = "Same rank as Model 1";
        return badge;
    }
    const up = change > 0;
    const badge = makeElement("span", `rank-change ${up ? "is-up" : "is-down"}`, `${up ? "▲" : "▼"} ${ranks}`);
    badge.title = `${ranks} rank${ranks === 1 ? "" : "s"} ${up ? "higher" : "lower"} than Model 1`;
    return badge;
}

// Where each shown row is on screen, by item id
function rowPositions() {
    const positions = new Map();
    [...recsList.children].forEach((row) => {
        if (!row.hidden) positions.set(row.dataset.itemId, row.getBoundingClientRect().top);
    });
    return positions;
}

// Slide rows from their old spot to their new one
function slideFrom(before) {
    [...recsList.children].forEach((row) => {
        if (row.hidden || !before.has(row.dataset.itemId)) return;
        const shift = before.get(row.dataset.itemId) - row.getBoundingClientRect().top;
        if (!shift) return;
        row.style.transition = "none";
        row.style.transform = `translateY(${shift}px)`;
        requestAnimationFrame(() => requestAnimationFrame(() => {
            row.style.transition = "transform 600ms ease";
            row.style.transform = "";
        }));
    });
}

// ---------- Asking the server ----------

// The whole game situation. Form fields are named like the models' columns.
function buildRequest() {
    const [you, ...allies] = state.slots.slice(0, TEAM_SIZE);
    const enemies = state.slots.slice(TEAM_SIZE);
    const request = {
        hero_id: you.heroId,
        items: you.items,
        ally_hero_ids: allies.map((slot) => slot.heroId),
        enemy_hero_ids: enemies.map((slot) => slot.heroId),
        ally_items: allies.flatMap((slot) => slot.items),
        enemy_items: enemies.flatMap((slot) => slot.items),
    };
    [...NUMBER_FIELDS.flat(), ...RECENT_FIELDS].forEach((name) => {
        request[name] = Number(fieldValue(name));
    });
    request.game_time = request.game_minutes * 60;
    request.max_health = 100;  // the form's health is a percentage
    return request;
}

// The server's answer, or null after showing what went wrong
async function askServer(url, request) {
    try {
        const response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request),
        });
        const result = await response.json();
        if (response.ok) return result;
        clearRecommendations(result.error);
    } catch {
        clearRecommendations("Couldn't reach the server.");
    }
    return null;
}

async function recommend() {
    const result = await askServer("/api/recommend", buildRequest());
    if (!result) return;
    model1Recs = result.recommendations;
    showAllRecs = false;
    showRecommendations(model1Recs);
    setButtonMode("rerank");
}

async function rerank() {
    const candidates = model1Recs.map((rec) => rec.item_id);
    const result = await askServer("/api/rerank", { ...buildRequest(), candidates });
    if (!result) return;

    // Model 2 only re-ranks the first 10, the rest keep their place
    const reranked = result.recommendations.map((rec) => ({ ...model1Recs[rec.model1_rank - 1], ...rec }));
    const rest = model1Recs.slice(reranked.length)
        .map((rec, i) => ({ ...rec, model1_rank: reranked.length + i + 1 }));
    showRecommendations([...reranked, ...rest]);
    showThreats(result.threats);
    setButtonMode("reranked");
    if (reranked.every((rec) => rec.rank === rec.model1_rank)) {
        recommendButton.textContent = "No strong reason to rerank";
    }
}

// ---------- Setup ----------

// `step` on the number fields is only for the arrows: without this the
// browser refuses to submit exact values like 1,234 souls
form.noValidate = true;

// "No matches" messages for the search box
function makeEmptyMessage(text, panel) {
    const message = makeElement("p", "hint", text);
    message.hidden = true;
    panel.append(message);
    return message;
}
const noHeroes = makeEmptyMessage("No heroes match that search.", document.querySelector('[data-panel="heroes"]'));
const noItems = makeEmptyMessage("No items match that search.", document.querySelector(".shop"));

// A lead line under each Team vs enemy label
document.querySelectorAll(".duel:not(.duel-head) > span").forEach((label) => {
    label.append(makeElement("small", "lead"));
});

document.querySelectorAll(".tab").forEach((button) => button.addEventListener("click", () => {
    state.tab = button.dataset.tab;
    render();
}));

slotButtons.forEach((button) => button.addEventListener("click", () => {
    state.active = Number(button.dataset.slot);
    if (!state.slots[state.active].heroId) state.tab = "heroes";
    render();
}));

document.querySelector(".hero-grid").addEventListener("click", (event) => {
    const tile = event.target.closest(".hero-tile");
    if (tile) pickHero(Number(tile.dataset.heroId));
});

document.querySelector(".shop").addEventListener("click", (event) => {
    const tile = event.target.closest(".item-tile");
    if (tile) toggleItem(Number(tile.dataset.itemId));
});

document.getElementById("build-items").addEventListener("click", (event) => {
    const button = event.target.closest(".build-item");
    if (button) toggleItem(Number(button.dataset.itemId));
});

search.addEventListener("input", () => {
    state.query = search.value;
    applyFilters();
});

document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => {
    state.filter = chip.dataset.filter;
    render();
}));

document.getElementById("clear").addEventListener("click", clearAll);
scenarioSelect.addEventListener("change", () => {
    if (scenarioSelect.value) loadScenario(scenarioSelect.value);
});

// Any match-state change redraws the clock, pips, leads and checklist
form.addEventListener("input", () => {
    leaveScenario();
    renderScenarioNote();
    clearRecommendations();
    renderMatchState();
    renderChecks();
});
form.addEventListener("change", () => {
    renderMatchState();
    renderChecks();
});

form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (buttonMode === "rerank") rerank();
    else recommend();
});

clearRecommendations();
render();
