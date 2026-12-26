// Notebend as a library: the notes of one voice, that voice with them changed, and the beats of any music, from samples a program has
// decoded. The command line is notebend.js, from the same file of WebAssembly.
import {start} from './wasi.js';

/** Memory it has grown to is never given back, so each recording has an instance of its own. */
const given = (channels) => {
	const [first] = channels;
	if (!first || channels.length > 2) throw new TypeError('One or two channels, each a Float32Array.');
	if (channels.some((one) => one.length !== first.length)) throw new TypeError('The two channels are of different lengths.');
	const notebend = start();
	const at = notebend.room(first.length * channels.length);
	const samples = new Float32Array(notebend.memory.buffer, at, first.length * channels.length);
	if (channels.length === 1) samples.set(first);
	else for (let frame = 0; frame < first.length; frame++) for (const side of [0, 1]) samples[frame * 2 + side] = channels[side][frame];
	return notebend;
};
const answered = (notebend, length) => {
	const answer = JSON.parse(new TextDecoder().decode(new Uint8Array(notebend.memory.buffer, notebend.answer(), length)));
	if (answer?.error) throw new Error(answer.error);
	return answer;
};

export const beats = (channel, rate) => {
	const notebend = given([channel]);
	return answered(notebend, notebend.beats(rate));
};

export const notes = (channels, rate) => {
	const notebend = given(channels);
	return {
		...answered(notebend, notebend.notes(channels.length, rate)),
		render: (changes = {}) => {
			const asked = new TextEncoder().encode(JSON.stringify(changes));
			const at = notebend.ask(asked.length);
			new Uint8Array(notebend.memory.buffer, at, asked.length).set(asked);
			const length = notebend.render(rate);
			if (!length && channels[0].length) answered(notebend, notebend.answered());
			const made = new Float32Array(notebend.memory.buffer, notebend.rendered(), length);
			return channels.map((_, side) => Float32Array.from({length: length / channels.length}, (_one, frame) => made[frame * channels.length + side]));
		},
	};
};
