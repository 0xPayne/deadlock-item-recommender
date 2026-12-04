// Purchases table: one row per item bought, with the game state right before
// the purchase. This is what Model 1 learns from.
//
// A purchase arrives as an "AbilitiesChanged" message with change = 0.
// Inside a tick, this message comes BEFORE the game state is updated, so
// reading the state when the message arrives gives the state just before the
// purchase: the item isn't owned yet and the souls haven't been spent.

import { MessagePacketType } from '@deademx/deadlock';

const PURCHASED = 0;

export class PurchaseCollector {
    constructor(state) {
        this.state = state;
        this.rows = [];
        this.purchaseCount = new Map(); // player slot -> purchases so far
    }

    onMessage(message) {
        if (!message.is(MessagePacketType.CITADEL_USER_MESSAGE_ABILITY_CHANGED)) return;
        const { purchaserPlayerSlot: slot, abilityId: itemId, change } = message.data;
        if (change !== PURCHASED || slot < 0) return;

        const players = this.state.allPlayerStates();
        const buyer = players.find((p) => p.player_slot === slot);
        if (!buyer) return;

        const allies = players.filter((p) => p.team === buyer.team && p !== buyer);
        const enemies = players.filter((p) => p.team !== buyer.team);
        const teamPlayers = [buyer, ...allies];
        const objectives = this.state.objectivesAlive();

        const purchaseIndex = this.purchaseCount.get(slot) ?? 0;
        this.purchaseCount.set(slot, purchaseIndex + 1);

        this.rows.push({
            game_time: this.state.gameTime(),
            player_slot: slot,
            purchase_index: purchaseIndex, // 0 = this player's first purchase
            item_id: itemId, // the label for Model 1

            // The buyer
            hero_id: buyer.hero_id,
            team: buyer.team,
            alive: buyer.alive,
            souls: buyer.souls,
            net_worth: buyer.net_worth,
            level: buyer.level,
            kills: buyer.kills,
            deaths: buyer.deaths,
            assists: buyer.assists,
            last_hits: buyer.last_hits,
            denies: buyer.denies,
            health: buyer.health,
            max_health: buyer.max_health,
            items: buyer.items,
            ability_1: buyer.ability_1, // points in each ability, 0-4
            ability_2: buyer.ability_2,
            ability_3: buyer.ability_3,
            ability_4: buyer.ability_4,

            // Everyone else
            ally_hero_ids: allies.map((p) => p.hero_id),
            enemy_hero_ids: enemies.map((p) => p.hero_id),
            ally_items: allies.flatMap((p) => p.items),
            enemy_items: enemies.flatMap((p) => p.items),

            // Both teams
            team_net_worth: sum(teamPlayers, 'net_worth'),
            enemy_net_worth: sum(enemies, 'net_worth'),
            team_kills: sum(teamPlayers, 'kills'),
            enemy_kills: sum(enemies, 'kills'),
            team_objectives_alive: objectives[buyer.team],
            enemy_objectives_alive: objectives[1 - buyer.team],
        });
    }

    // Called once the whole replay is read, when the winner is known.
    finish(winningTeam, gameVersion) {
        for (const row of this.rows) {
            row.won = row.team === winningTeam;
            row.game_version = gameVersion;
        }
        return this.rows;
    }
}

function sum(players, field) {
    return players.reduce((total, p) => total + p[field], 0);
}
