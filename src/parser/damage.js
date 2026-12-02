// Damage table: damage dealt or taken by heroes, summed per second.
//
// Every hit in the game is a "Damage" message. A match has ~70k of them, so
// we only keep hits where the attacker or the victim is a hero, and add up
// all hits with the same second, attacker, victim, damage type and
// ability/item into one row (~17k rows per match).

import { MessagePacketType } from '@deademx/deadlock';

// The replay's damage type codes, checked against the ability ids behind them.
const DAMAGE_TYPES = { 1: 'gun', 2: 'spirit', 3: 'melee', 7: 'pure' };
const HEAD = 1; // hit group of a headshot

export class DamageCollector {
    constructor(state) {
        this.state = state;
        this.groups = new Map(); // group key -> row
    }

    onMessage(message) {
        if (!message.is(MessagePacketType.CITADEL_USER_MESSAGE_DAMAGE)) return;
        const hit = message.data;

        const gameTime = this.state.gameTime();
        if (gameTime === null) return; // before the game clock exists

        const attackerSlot = this.state.slotOfEntity(hit.entindexAttacker);
        const victimSlot = this.state.slotOfEntity(hit.entindexVictim);
        if (attackerSlot === null && victimSlot === null) return; // no hero involved

        const row = {
            game_time: Math.floor(gameTime), // the second it happened in
            attacker_slot: attackerSlot,
            attacker_type: this.state.entityType(hit.entindexAttacker),
            victim_slot: victimSlot,
            victim_type: this.state.entityType(hit.entindexVictim),
            damage_type: DAMAGE_TYPES[hit.citadelType] ?? 'other',
            ability_id: hit.abilityId, // weapon, ability or item that did it
        };

        const key = Object.values(row).join('|');
        if (!this.groups.has(key)) {
            this.groups.set(key, { ...row, damage: 0, damage_before_resist: 0, hits: 0, headshot_hits: 0 });
        }
        const group = this.groups.get(key);
        group.damage += hit.damage;
        group.damage_before_resist += hit.preDamage;
        group.hits += 1;
        if (hit.hitgroupId === HEAD) group.headshot_hits += 1;
    }

    finish() {
        const rows = [...this.groups.values()];
        for (const row of rows) {
            row.damage_before_resist = Math.round(row.damage_before_resist);
        }
        return rows;
    }
}
