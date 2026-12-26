// Intone as a library: the notes of one voice, that voice with them changed, and the beats of any music, from samples a program has
// decoded. The command line is intone.js, from the same file of WebAssembly.
import {start} from './wasi.js';

/** Memory it has grown to is never given back, so each recording has an instance of its own. */
const given = (channels) => {
	const [first] = channels;
	if (!first || channels.length > 2) throw new TypeError('One or two channels, each a Float32Array.');
	if (channels.some((one) => one.length !== first.length)) throw new TypeError('The two channels are of different lengths.');
	const intone = start();
	const at = intone.room(first.length * channels.length);
	const samples = new Float32Array(intone.memory.buffer, at, first.length * channels.length);
	if (channels.length === 1) samples.set(first);
	else for (let frame = 0; frame < first.length; frame++) for (const side of [0, 1]) samples[frame * 2 + side] = channels[side][frame];
	return intone;
};
const answered = (intone, length) => {
	const answer = JSON.parse(new TextDecoder().decode(new Uint8Array(intone.memory.buffer, intone.answer(), length)));
	if (answer?.error) throw new Error(answer.error);
	return answer;
};

export const beats = (channel, rate) => {
	const intone = given([channel]);
	return answered(intone, intone.beats(rate));
};

export const notes = (channels, rate) => {
	const intone = given(channels);
	return {
		...answered(intone, intone.notes(channels.length, rate)),
		render: (changes = {}) => {
			const asked = new TextEncoder().encode(JSON.stringify(changes));
			const at = intone.ask(asked.length);
			new Uint8Array(intone.memory.buffer, at, asked.length).set(asked);
			const length = intone.render(rate);
			if (!length && channels[0].length) answered(intone, intone.answered());
			const made = new Float32Array(intone.memory.buffer, intone.rendered(), length);
			return channels.map((_, side) => Float32Array.from({length: length / channels.length}, (_one, frame) => made[frame * channels.length + side]));
		},
	};
};
