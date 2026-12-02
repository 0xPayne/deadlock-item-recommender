// Parse one Deadlock replay into four tables and save them as JSON.
//
// Usage:
//     node src/parser/parse_replay.js <replay.dem> <output.json>
//
// The output JSON has one list of rows per table:
//     purchases   every item bought + the game state just before it
//     damage      damage dealt/taken by heroes, summed per second
//     events      kills, objectives, mid boss, rejuv pickups, items sold
//     snapshots   every player's stats every 10 seconds
// The Python worker turns these into Parquet files.
//
// How it works: the parser reads the replay from start to end. Before each
// tick and each message it calls our functions ("interceptors"), and each
// collector picks out the messages it cares about.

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

// Before every tick: update the clock and maybe take a snapshot.
parser.registerPreInterceptor(InterceptorStage.DEMO_PACKET, (packet) => {
    if (packet.type === DemoPacketType.DEM_FILE_HEADER) {
        gameVersion = readGameVersion(packet.data);
    }
    if (packet.tick < 0) return; // setup data before the first tick
    state.tick = packet.tick;
    snapshots.onTick();
});

// Before every message is applied: let each collector look at it.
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

console.log(
    `purchases ${result.purchases.length}, damage ${result.damage.length}, ` +
        `events ${result.events.length}, snapshots ${result.snapshots.length}`,
);

// The game folder in the header looks like ".../citadel_v6883/citadel":
// 6883 is the game version (it changes with every patch).
function readGameVersion(header) {
    const match = /citadel_v(\d+)/.exec(header.gameDirectory ?? '');
    return match ? Number(match[1]) : null;
}

// Stop with an error if the replay doesn't look like a normal finished match.
function checkReplay(state) {
    const playerCount = state.controllers().length;
    if (playerCount !== 12) throw new Error(`expected 12 players, found ${playerCount}`);
    if (state.winningTeam() === null) throw new Error('replay has no winner');
}
