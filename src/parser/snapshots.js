// CPSC 371 Deadlock Item Recommendation Project - Team Clanker Spankers

// Snapshots table: every player's stats every 10 seconds of game time, plus
// one final snapshot at the end.

const INTERVAL_SECONDS = 10;

export class SnapshotCollector {
    constructor(state) {
        this.state = state;
        this.rows = [];
        this.nextSnapshotTime = 0;
    }

    // Called at the start of every tick
    onTick() {
        const gameTime = this.state.gameTime();
        if (gameTime === null || gameTime < this.nextSnapshotTime) return;
        this.takeSnapshot(gameTime);
        this.nextSnapshotTime += INTERVAL_SECONDS;
    }

    takeSnapshot(gameTime) {
        for (const player of this.state.allPlayerStates()) {
            // items and ability levels are only kept in purchases
            const { items, ability_1, ability_2, ability_3, ability_4, ...stats } = player;
            this.rows.push({ game_time: gameTime, ...stats });
        }
    }

    finish() {
        this.takeSnapshot(this.state.gameTime());
        return this.rows;
    }
}
