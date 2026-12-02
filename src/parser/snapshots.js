// Snapshots table: every player's stats every 10 seconds of game time, from
// the start of the game to the end (plus one final snapshot at the end).

const INTERVAL_SECONDS = 10;

export class SnapshotCollector {
    constructor(state) {
        this.state = state;
        this.rows = [];
        this.nextSnapshotTime = 0;
    }

    // Called at the start of every tick.
    onTick() {
        const gameTime = this.state.gameTime();
        if (gameTime === null || gameTime < this.nextSnapshotTime) return;
        this.takeSnapshot(gameTime);
        this.nextSnapshotTime += INTERVAL_SECONDS;
    }

    takeSnapshot(gameTime) {
        for (const player of this.state.allPlayerStates()) {
            const { items, ...stats } = player; // items are already in purchases
            this.rows.push({ game_time: gameTime, ...stats });
        }
    }

    finish() {
        this.takeSnapshot(this.state.gameTime());
        return this.rows;
    }
}
