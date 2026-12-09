// CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

// Parse one replay into four tables (purchases, damage, events, snapshots)
// and save them as JSON. process_matches.py turns that into Parquet.
//
// Usage:
//     node src/parser/parse_replay.js <replay.dem> <output.json>

import { createReadStream, writeFileSync } from 'node:fs';
import { DemoPacketType, InterceptorStage, Parser } from '@deademx/deadlock';

import { GameState } from './game_state.js';
import { PurchaseCollector } from './purchases.js';
import { DamageCollector } from './damage.js';
import { EventCollector } from './events.js';
import { SnapshotCollector } from './snapshots.js';

const [replayPath, outputPath] = process.argv.slice(2);
if (!replayPath || !outputPath) {
    console.error('Usage: node src/parser/parse_replay.js <replay.dem> <output.json>');
    process.exit(2);
}

const parser = new Parser();
const state = new GameState(parser);
const purchases = new PurchaseCollector(state);
const damage = new DamageCollector(state);
const events = new EventCollector(state);
const snapshots = new SnapshotCollector(state);
let gameVersion = null;

// Called before every tick
parser.registerPreInterceptor(InterceptorStage.DEMO_PACKET, (packet) => {
    if (packet.type === DemoPacketType.DEM_FILE_HEADER) {
        gameVersion = readGameVersion(packet.data);
    }
    if (packet.tick < 0) return; // setup data before the first tick
    state.tick = packet.tick;
    snapshots.onTick();
});

// Called before every message is applied to the game state
parser.registerPreInterceptor(InterceptorStage.MESSAGE_PACKET, (_packet, message) => {
    purchases.onMessage(message);
    damage.onMessage(message);
    events.onMessage(message);
});

await parser.parse(createReadStream(replayPath));
checkReplay(state);

const result = {
    purchases: purchases.finish(state.winningTeam(), gameVersion),
    damage: damage.finish(),
    events: events.finish(),
    snapshots: snapshots.finish(),
};
writeFileSync(outputPath, JSON.stringify(result));
await parser.dispose();

const counts = Object.entries(result).map(([table, rows]) => `${table} ${rows.length}`);
console.log(counts.join(', '));

// The game folder looks like ".../citadel_v6883/citadel", where 6883 is the
// game version (it changes with every patch).
function readGameVersion(header) {
    const match = /citadel_v(\d+)/.exec(header.gameDirectory ?? '');
    return match ? Number(match[1]) : null;
}

function checkReplay(state) {
    const playerCount = state.controllers().length;
    if (playerCount !== 12) throw new Error(`expected 12 players, found ${playerCount}`);
    if (state.winningTeam() === null) throw new Error('replay has no winner');
}
