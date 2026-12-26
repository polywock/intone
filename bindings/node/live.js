// Tuning as it's sung: live.wasm, of 100 KB, given a block of samples at a time. It asks for nothing of a page or of Node, so
// it runs in an AudioWorklet, where a page has its audio.

/** What the WebAssembly takes at a time. */
const FRAMES = 128;
/** Each setting that's a number: where it rests, and its range. */
const NUMBERS = {
	retune: [25, 0, 1000],
	amount: [100, 0, 100],
	tuning: [0, -100, 100],
	pitch_cents: [0, -2400, 2400],
	formant_cents: [0, -600, 600],
	ensemble: [0, 0, 100],
	preserve_vibrato: [0, 0, 100],
	humanize: [0, 0, 100],
	flex_tune: [0, 0, 100],
	retune_confidence: [0, 0, 100],
};
const EVERY_CLASS = 0xfff;

export class Tuner {
	#engine;
	#buffer;
	#formants;
	#scale = EVERY_CLASS;
	#numbers = Object.fromEntries(Object.entries(NUMBERS).map(([name, [rest]]) => [name, rest]));

	/** How many frames later the voice comes out than it went in, whatever the settings. */
	latency;

	constructor(module, rate, {formants = false} = {}) {
		this.#engine = new WebAssembly.Instance(module).exports;
		const at = this.#engine.start(rate, formants);
		if (!at) throw new RangeError(`It takes 8000 to 192000 samples a second, and not ${rate}.`);
		this.#buffer = new Float32Array(this.#engine.memory.buffer, at, FRAMES * 2);
		this.#formants = formants;
		this.latency = this.#engine.latency();
	}

	set(settings) {
		const numbers = {...this.#numbers};
		let scale = this.#scale;
		for (const name in settings) {
			const value = settings[name];
			if (value === undefined) continue;
			if (name === 'scale') {
				scale = value === null ? EVERY_CLASS : value.reduce((all, one) => all | (Number.isInteger(one) && one >= 0 && one < 12 ? 1 << one : 0x1000), 0);
				if (!scale || scale > EVERY_CLASS) throw new RangeError('scale is one or more pitch classes, each 0 for C to 11 for B, or null for every one.');
				continue;
			}
			const known = Object.hasOwn(NUMBERS, name) && NUMBERS[name];
			if (!known) throw new RangeError(`There's no ${name}. There's scale, ${Object.keys(NUMBERS).join(', ')}.`);
			const [, least, most] = known;
			if (!(value >= least && value <= most)) throw new RangeError(`${name} is ${least} to ${most}, and not ${value}.`);
			numbers[name] = value;
		}
		if (numbers.formant_cents && !this.#formants) throw new RangeError('formant_cents needs new Tuner(module, rate, {formants: true}), as it adds 1024 frames to the latency.');
		const n = numbers;
		this.#engine.set(n.retune, n.amount, scale, n.tuning, n.pitch_cents, n.formant_cents, n.ensemble, n.preserve_vibrato, n.humanize, n.flex_tune, n.retune_confidence);
		this.#numbers = numbers;
		this.#scale = scale;
	}

	process(input, output = input) {
		const buffer = this.#buffer;
		const [left, right = left] = input;
		const frames = output[0]?.length ?? 0;
		for (let from = 0; from < frames; from += FRAMES) {
			const count = Math.min(FRAMES, frames - from);
			for (let at = 0; at < count; at++) {
				buffer[2 * at] = left?.[from + at] ?? 0;
				buffer[2 * at + 1] = right?.[from + at] ?? 0;
			}
			this.#engine.process(count);
			for (let side = 0; side < output.length && side < 2; side++) for (let at = 0; at < count; at++) output[side][from + at] = buffer[2 * at + side];
		}
	}

	get hz() {
		return this.#engine.hz() || null;
	}

	get cents() {
		return this.#engine.cents();
	}
}
