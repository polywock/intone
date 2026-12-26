/** A note, or what's between two: a silence, or a breath or a consonant, whose pitch is null. */
export type Note = {
	/** When it starts and ends, in seconds. */
	from: number;
	to: number;
	/** Its pitch in cents above MIDI note 0, so 6900 is A4, or null where nothing's sung. */
	cents: number | null;
	/** Whether it's a silence, which makes room for a note that moves, as a breath doesn't. */
	silent?: true;
};

/** What changes of one note. What isn't said stays as it was sung. */
export type NoteEdit = {
	/** Up or down, 100 to a semitone. */
	pitch_cents?: number;
	/** How much of its vibrato it keeps, and of its slower drift: 1 as sung, 0 none. */
	modulation?: number;
	drift?: number;
	/** The size of the voice's throat, in cents. */
	formant_cents?: number;
	/** Its level, as a multiplier. */
	amplitude?: number;
	/** How far its start and the end of its sound move, in seconds. */
	start_s?: number;
	end_s?: number;
};

export type Changes = {
	/** Tools on the whole take, by the names an edits file's `macros` has: `{pitch_center: 100, retune: 0}`. */
	tools?: Record<string, unknown>;
	/** The pitch classes to tune to, `[0, 2, 4, 5, 7, 9, 11]` for C major. Every semitone where it isn't said. */
	scale?: number[] | null;
	/** Single notes, each by its place in `notes`. */
	edits?: [note: number, edit: NoteEdit][];
};

export type Take = {
	notes: Note[];
	/** As `A# Minor`, or null where it can't be told. */
	key: string | null;
	/** How far the whole take is tuned from A = 440 Hz, in cents. */
	tuning: number;
	/** The take with its notes changed, in the channels it came in and as long. Each time from the take as it was sung. */
	render: (changes?: Changes) => Float32Array[];
};

/** Finds the notes of one voice, or one instrument by itself, in one channel or two. It takes a second or two for each minute. */
export function notes(channels: Float32Array[], rate: number): Take;

export type Beats = {
	/** Null where there's no steady beat. */
	bpm: number | null;
	/** When each falls, in seconds. */
	beats: number[];
	/** From 0 to 1. */
	confidence: number;
};

/** Finds the beats of any music, mixed down to one channel. */
export function beats(channel: Float32Array, rate: number): Beats;
