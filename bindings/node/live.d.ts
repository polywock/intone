/** What isn't said stays as it was. */
export type LiveSettings = {
	/** How long it takes to reach the note, in ms: 0 to 1000, and 25 where it isn't said. 0 is the hard-tuned sound. */
	retune?: number;
	/** How much of the way it goes, 0 to 100: 100 where it isn't said, and 0 for no tuning. */
	amount?: number;
	/** The pitch classes to tune to, `[0, 2, 4, 5, 7, 9, 11]` for C major. Every semitone where it isn't said, or null. */
	scale?: number[] | null;
	/** How far the song is tuned from A = 440 Hz, in cents, as `notes()` gives it. */
	tuning?: number;
	/** The voice up or down on top of that, 100 to a semitone, within two octaves. */
	pitch_cents?: number;
	/** The size of the voice's throat, in cents, -600 to 600: up is smaller. It needs `formants: true`. */
	formant_cents?: number;
	/** Two copies beside it, a little out of tune, 0 to 100. */
	ensemble?: number;
	/** How much of the singer's own vibrato to keep, 0 to 100. */
	preserve_vibrato?: number;
	/** How much to ease off on a held note, 0 to 100. */
	humanize?: number;
	/** How far from the note a bend may be and be left alone, 0 to 100. */
	flex_tune?: number;
	/** How much to ease off where the pitch isn't sure, 0 to 100. */
	retune_confidence?: number;
};

/** Tunes one voice as it comes, in one channel or two. One for each voice, as it goes by what it's heard. */
export class Tuner {
	/**
	 * `module` is `notebend/live.wasm`, compiled. `rate` is 8000 to 192000 samples a second. `formants` lets it change
	 * `formant_cents`, for 1024 frames more of latency whether it's changed or not.
	 */
	constructor(module: WebAssembly.Module, rate: number, options?: {formants?: boolean});
	/** How many frames later the voice comes out than it went in: 12 ms, and 1024 frames more with `formants`. */
	readonly latency: number;
	/** Changes settings, between one block and the next. It throws a RangeError for one it can't take, and changes none. */
	set(settings: LiveSettings): void;
	/**
	 * The next block, of any length, each channel a Float32Array. It's written over `input` where there's no `output`. No channels
	 * is silence, which has to go through it too, as what was sung before a gap is still on its way.
	 */
	process(input: Float32Array[], output?: Float32Array[]): void;
	/** The pitch heard now, in Hz, or null where nothing's sung. */
	readonly hz: number | null;
	/** How far that's being moved now, in cents. */
	readonly cents: number;
}
