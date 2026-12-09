// CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

// Events table. player_slot is empty when a non-hero (e.g. a trooper) did it.
//
//   event_type           player_slot   target_slot   team (credited to)
//   hero_kill            killer        victim        the killer's team
//   objective_destroyed  killer        -             the team that destroyed it
//   mid_boss_killed      killer        -             the killer's team
//   rejuv_pickup         who got it    -             their team
//   item_sold            seller        -             their team

import { MessagePacketType } from '@deademx/deadlock';
import { toTeam } from './game_state.js';

const SOLD = 2; // AbilitiesChanged change type
const REJUV_PICKED_UP = 4; // RejuvStatus event type

// Replay class name -> objective name
const OBJECTIVES = {
    CNPC_TrooperBoss: 'guardian',
    CNPC_Boss_Tier2: 'walker',
    CNPC_BarrackBoss: 'base_guardian',
    CCitadel_Destroyable_Building: 'shrine',
    CNPC_Boss_Tier3: 'patron',
};

export class EventCollector {
    constructor(state) {
        this.state = state;
        this.rows = [];
        this.handlers = [
            [MessagePacketType.CITADEL_USER_MESSAGE_HERO_KILLED, this.onHeroKilled],
            [MessagePacketType.CITADEL_USER_MESSAGE_BOSS_KILLED, this.onBossKilled],
            [MessagePacketType.CITADEL_USER_MESSAGE_REJUV_STATUS, this.onRejuvStatus],
            [MessagePacketType.CITADEL_USER_MESSAGE_ABILITY_CHANGED, this.onAbilityChanged],
        ];
    }

    onMessage(message) {
        for (const [type, handler] of this.handlers) {
            if (message.is(type)) handler.call(this, message.data);
        }
    }

    addEvent(event) {
        this.rows.push({
            game_time: this.state.gameTime(),
            event_type: event.event_type,
            team: event.team ?? null,
            player_slot: event.player_slot ?? null,
            target_slot: event.target_slot ?? null,
            assister_slots: event.assister_slots ?? [],
            ability_id: event.ability_id ?? null,
            souls: event.souls ?? null,
            objective: event.objective ?? null,
        });
    }

    onHeroKilled(kill) {
        const victimTeam = toTeam(kill.victimTeamNumber);
        this.addEvent({
            event_type: 'hero_kill',
            team: victimTeam === null ? null : 1 - victimTeam,
            player_slot: this.state.slotOfEntity(kill.entindexAttacker),
            target_slot: this.state.slotOfEntity(kill.entindexVictim),
            assister_slots: kill.entindexAssisters
                .map((index) => this.state.slotOfEntity(index))
                .filter((slot) => slot !== null),
            ability_id: kill.killerAbilityId,
            souls: kill.killfeedGold,
        });
    }

    onBossKilled(boss) {
        const killed = this.state.demo.getEntityByHandle(boss.entityKilled);
        const killer = this.state.demo.getEntityByHandle(boss.entityKiller);
        const killerTeam = toTeam(killer?.getField('m_iTeamNum'));
        const killerSlot = killer ? this.state.slotOfEntity(killer.index) : null;
        const className = killed?.class.name ?? 'unknown';

        if (className === 'CNPC_MidBoss') {
            this.addEvent({
                event_type: 'mid_boss_killed',
                team: killerTeam,
                player_slot: killerSlot,
                souls: boss.killfeedGold,
            });
            return;
        }

        const ownerTeam = toTeam(boss.objectiveTeam); // who the objective belonged to
        this.addEvent({
            event_type: 'objective_destroyed',
            team: ownerTeam === null ? killerTeam : 1 - ownerTeam,
            player_slot: killerSlot,
            souls: boss.killfeedGold,
            objective: OBJECTIVES[className] ?? className,
        });
    }

    onRejuvStatus(rejuv) {
        if (rejuv.eventType !== REJUV_PICKED_UP) return;
        const pawn = this.state.demo.getEntityByHandle(rejuv.playerPawn);
        this.addEvent({
            event_type: 'rejuv_pickup',
            team: toTeam(rejuv.userTeam),
            player_slot: pawn ? this.state.slotOfEntity(pawn.index) : null,
        });
    }

    onAbilityChanged(change) {
        const slot = change.purchaserPlayerSlot;
        if (change.change !== SOLD || slot < 0) return;
        const seller = this.state.controllers().find((c) => c.index - 1 === slot);
        this.addEvent({
            event_type: 'item_sold',
            team: toTeam(seller?.getField('m_iTeamNum')),
            player_slot: slot,
            ability_id: change.abilityId,
        });
    }

    finish() {
        return this.rows;
    }
}
