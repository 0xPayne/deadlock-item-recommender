// Helpers for reading the current state of the game from the replay.
//
// The replay parser keeps every game object ("entity") up to date as it reads
// the file. The ones we care about:
//   CCitadelPlayerController  one per player: hero, souls, kills, items, ...
//   CCitadelPlayerPawn        the hero in the world: health, position
//   CCitadelTeam              one per team: objectives still alive
//   CCitadelGameRulesProxy    the game clock and the winner

export const TICK_RATE = 64; // the game runs 64 ticks per second

// The replay calls the teams 2 and 3. find_matches.py's CSV calls them
// Team0 and Team1, so we store them as 0 and 1.
const REPLAY_TEAMS = { 2: 0, 3: 1 };

export function toTeam(replayTeam) {
    return REPLAY_TEAMS[replayTeam] ?? null;
}

// Number of 1 bits in a number, e.g. 0x70000 -> 3
function countBits(number) {
    return number.toString(2).split('1').length - 1;
}

export class GameState {
    constructor(parser) {
        this.parser = parser;
        this.tick = 0;
        this.pawnToSlot = new Map(); // hero entity index -> player slot
    }

    get demo() {
        return this.parser.getDemo();
    }

    gameRules() {
        return this.demo.getEntitiesByClassName('CCitadelGameRulesProxy')[0];
    }

    // In-game clock in seconds. Starts at 0 when the game starts (negative
    // before that) and doesn't count paused time. null until the replay has
    // told us when the game starts.
    gameTime() {
        const rules = this.gameRules();
        const startTime = rules?.getField('m_pGameRules.m_flGameStartTime');
        if (!startTime) return null;
        const pausedTicks = rules.getField('m_pGameRules.m_nTotalPausedTicks');
        return (this.tick - pausedTicks) / TICK_RATE - startTime;
    }

    winningTeam() {
        return toTeam(this.gameRules()?.getField('m_pGameRules.m_iWinningTeam'));
    }

    // The 12 player controllers, in player slot order (slot = index - 1).
    controllers() {
        return this.demo
            .getEntitiesByClassName('CCitadelPlayerController')
            .filter((c) => toTeam(c.getField('m_iTeamNum')) !== null)
            .filter((c) => c.getField('m_PlayerDataGlobal.m_nHeroID') > 0)
            .sort((a, b) => a.index - b.index);
    }

    // Player slot (0-11) of a hero entity, or null if it isn't a hero.
    slotOfEntity(entityIndex) {
        if (!this.pawnToSlot.has(entityIndex)) {
            this.rebuildPawnMap();
        }
        return this.pawnToSlot.get(entityIndex) ?? null;
    }

    rebuildPawnMap() {
        this.pawnToSlot.clear();
        for (const controller of this.controllers()) {
            const pawn = this.demo.getEntityByHandle(controller.getField('m_hHeroPawn'));
            if (pawn) this.pawnToSlot.set(pawn.index, controller.index - 1);
        }
    }

    // Short name for a non-hero entity, e.g. CNPC_Trooper -> Trooper.
    entityType(entityIndex) {
        if (this.slotOfEntity(entityIndex) !== null) return 'hero';
        const entity = this.demo.getEntity(entityIndex);
        if (!entity) return 'unknown';
        return entity.class.name.replace(/^C(NPC_|Citadel_)?/, '');
    }

    // Everything we store about one player at this moment.
    playerState(controller) {
        const stat = (name) => controller.getField(`m_PlayerDataGlobal.${name}`);
        return {
            player_slot: controller.index - 1,
            team: toTeam(controller.getField('m_iTeamNum')),
            hero_id: stat('m_nHeroID'),
            alive: stat('m_bAlive'),
            souls: stat('m_iGold'), // unspent souls
            net_worth: stat('m_iGoldNetWorth'),
            level: stat('m_iLevel'),
            kills: stat('m_iPlayerKills'),
            deaths: stat('m_iDeaths'),
            assists: stat('m_iPlayerAssists'),
            last_hits: stat('m_iLastHits'),
            denies: stat('m_iDenies'),
            hero_damage: stat('m_iHeroDamage'),
            objective_damage: stat('m_iObjectiveDamage'),
            healing: stat('m_iHeroHealing'),
            health: stat('m_iHealth'),
            max_health: stat('m_iHealthMax'),
            items: this.ownedItems(controller),
            ...this.abilityLevels(controller),
        };
    }

    allPlayerStates() {
        return this.controllers().map((c) => this.playerState(c));
    }

    // Item ids the player owns. Stored as a list of fields named
    // m_vecUpgrades.0000, m_vecUpgrades.0001, ...
    ownedItems(controller) {
        const items = [];
        for (let i = 0; ; i++) {
            const field = `m_PlayerDataGlobal.m_vecUpgrades.${String(i).padStart(4, '0')}`;
            const itemId = controller.getField(field);
            if (itemId === undefined) return items;
            items.push(itemId);
        }
    }

    // How many points the player has put into each of their 4 abilities, in
    // the hero's ability order (ability_1 = first ability, ...):
    //     0 = locked, 1 = unlocked, 2-4 = upgrade 1-3
    // Each ability's m_nUpgradeInfo has one more bit set per point:
    // 0x0, 0x10000, 0x30000, 0x70000, 0xF0000.
    abilityLevels(controller) {
        const levels = {};
        for (let i = 0; i < 4; i++) {
            const field = `m_PlayerDataGlobal.m_vecAbilityUpgradeState.${String(i).padStart(4, '0')}.m_nUpgradeInfo`;
            const upgradeInfo = controller.getField(field);
            levels[`ability_${i + 1}`] = upgradeInfo === undefined ? null : countBits(upgradeInfo);
        }
        return levels;
    }

    // Objectives (guardians, walkers, ...) each team still has standing.
    objectivesAlive() {
        const alive = {};
        for (const team of this.demo.getEntitiesByClassName('CCitadelTeam')) {
            const teamNumber = toTeam(team.getField('m_iTeamNum'));
            if (teamNumber !== null) alive[teamNumber] = team.getField('m_nBossesAlive');
        }
        return alive;
    }
}
