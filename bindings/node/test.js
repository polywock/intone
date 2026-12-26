// What's the package's own and not the command line's, which tests/cli.rs and the others hold it to with
// NOTEBEND_CANDIDATE_BIN=bindings/node/notebend.js: that a program in WebAssembly finds this machine's files, streams and exit codes.
import assert from 'node:assert/strict';
import {spawn, spawnSync} from 'node:child_process';
import {copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, symlinkSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, relative} from 'node:path';
import {after, test} from 'node:test';
import {fileURLToPath} from 'node:url';
// By its name, as whoever installs it has it.
import {beats, notes} from 'notebend';
import {Tuner} from 'notebend/live';

const here = dirname(fileURLToPath(import.meta.url));
const audio = join(here, '..', '..', 'testdata', 'audio');
const work = realpathSync(mkdtempSync(join(tmpdir(), 'notebend-npm-')));
after(() => rmSync(work, {recursive: true, force: true}));
const folder = join(work, 'a singer', 'Zoë');
mkdirSync(folder, {recursive: true});
copyFileSync(join(audio, 'tone_a3_220hz.wav'), join(folder, 'tone.wav'));
copyFileSync(join(audio, 'arabella.mp3'), join(folder, 'voice.mp3'));

const command = [join(here, 'notebend.js')];
const env = {...process.env, NOTEBEND_CACHE_DIR: join(work, 'cache')};
const notebend = (args, more = {}) => spawnSync(process.execPath, [...command, ...args], {cwd: folder, env, maxBuffer: 1e9, ...more});
const said = (ran) => {
	assert.equal(ran.status, 0, String(ran.stderr));
	return JSON.parse(ran.stdout);
};

test('finds a file by its name, from a folder above, and by all of its path', () => {
	const each = ['voice.mp3', './voice.mp3', join('..', 'Zoë', 'voice.mp3'), join(folder, 'voice.mp3'), relative(folder, join(audio, 'arabella.mp3'))];
	const counts = each.map((file) => said(notebend(['--json', 'notes', file])).n_notes);
	assert.ok(counts[0] > 5);
	assert.deepEqual(new Set(counts).size, 1);
	// Said back as a path this machine has.
	const {source} = said(notebend(['--json', 'notes', join(folder, 'voice.mp3')]));
	assert.ok(readFileSync(source).length > 1000);
});

test('takes .. after a link as the folder above where it leads', {skip: process.platform === 'win32'}, () => {
	symlinkSync(folder, join(work, 'link'));
	assert.equal(said(notebend(['--json', 'notes', 'link/../Zoë/tone.wav'], {cwd: work})).n_notes > 0, true);
});

test('renders beside the file, over what was there, and leaves nothing else', () => {
	for (const pitch of ['3', '-2']) said(notebend(['--json', 'render', 'tone.wav', '-o', 'out.wav', '--pitch', pitch]));
	assert.equal(readFileSync(join(folder, 'out.wav')).toString('latin1', 0, 4), 'RIFF');
	assert.deepEqual(readdirSync(folder).sort(), ['out.wav', 'tone.wav', 'voice.mp3']);
	const [note] = said(notebend(['--json', 'notes', 'out.wav'])).notes.filter(({pitch_cents: cents}) => cents);
	assert.ok(Math.abs(note.pitch_cents - 5500) < 5, `${note.pitch_cents}`);
});

test('keeps what it found, says so, and clears it', () => {
	const cache = ['--cache-dir', 'kept', '--json'];
	const detect = () => said(notebend([...cache, 'detect', join(folder, 'tone.wav')], {cwd: work})).cache;
	assert.deepEqual([detect(), detect()], ['miss', 'hit']);
	assert.equal(notebend(['--cache-dir', 'kept', 'cache', 'clear'], {cwd: work}).status, 0);
	assert.equal(detect(), 'miss');
});

test('gives the exit code and the reason of what goes wrong', () => {
	const missing = notebend(['--json', 'notes', 'nobody.wav']);
	assert.equal(missing.status, 3);
	assert.match(JSON.parse(missing.stderr).error.message, /nobody\.wav: No such file/);
	assert.equal(notebend(['render']).status, 2);
	assert.equal(notebend(['render', 'tone.wav', '-o', join('nowhere', 'out.wav')]).status, 1);
});

test('tunes a stream as it comes, and as long', () => {
	const samples = Float32Array.from({length: 48000}, (_, at) => 0.4 * Math.sin((2 * Math.PI * 225 * at) / 48000));
	const ran = notebend(['stream', '--rate', '48000', '--channels', 'mono'], {input: Buffer.from(samples.buffer)});
	assert.equal(ran.status, 0, String(ran.stderr));
	assert.equal(ran.stdout.length, samples.byteLength);
	assert.ok(new Float32Array(ran.stdout.buffer.slice(ran.stdout.byteOffset, ran.stdout.byteOffset + ran.stdout.length)).some((sample) => Math.abs(sample) > 0.2));
});

test('ends quietly where nobody reads what it says', async () => {
	const child = spawn(process.execPath, [...command, '--json', 'notes', 'voice.mp3'], {cwd: folder, env});
	child.stdout.destroy();
	let complained = '';
	child.stderr.on('data', (text) => (complained += text));
	const code = await new Promise((resolve) => child.on('close', resolve));
	assert.deepEqual([code, complained], [0, '']);
});

test('comes to the same where several work on one new file at once', async () => {
	const args = [...command, '--json', '--cache-dir', join(work, 'shared'), 'notes', 'voice.mp3'];
	const all = await Promise.all(
		Array.from({length: 4}, () => {
			const child = spawn(process.execPath, args, {cwd: folder, env});
			let text = '';
			child.stdout.on('data', (more) => (text += more));
			return new Promise((resolve) => child.on('close', (code) => resolve(`${code} ${text}`)));
		}),
	);
	assert.match(all[0], /^0 \{/);
	assert.equal(new Set(all).size, 1);
	assert.deepEqual(readdirSync(join(work, 'shared')).filter((name) => /tmp|trash/.test(name)), []);
});

/** A voice of sorts: each note a pitch in cents above MIDI note 0, held for half a second, with a rest after it. */
const RATE = 48000;
const sing = (...pitches) => {
	const out = new Float32Array(pitches.length * 0.7 * RATE);
	pitches.forEach((cents, index) => {
		const from = Math.round((index * 0.7 + 0.1) * RATE);
		for (let at = 0; at < 0.5 * RATE; at++) {
			const level = 0.15 * Math.min(1, at / 1200, (0.5 * RATE - at) / 2400);
			for (let overtone = 1; overtone <= 8; overtone++) out[from + at] += (level / overtone) * Math.sin((2 * Math.PI * overtone * 440 * 2 ** ((cents - 6900) / 1200) * at) / RATE);
		}
	});
	return out;
};
const sung = (take) => take.notes.flatMap(({cents}) => (cents === null ? [] : [Math.round(cents / 5) * 5]));

test('as a library, finds the notes of samples and has them again changed', () => {
	const voice = sing(6900, 7130, 7300);
	const take = notes([voice], RATE);
	assert.deepEqual(sung(take), [6900, 7130, 7300]);
	const place = take.notes.findIndex(({cents}) => cents > 7100 && cents < 7200);
	const [changed] = take.render({edits: [[place, {pitch_cents: -30}]]});
	assert.equal(changed.length, voice.length);
	assert.deepEqual(sung(notes([changed], RATE)), [6900, 7100, 7300]);
	// From the take as it was sung each time, and not from the last.
	assert.deepEqual(sung(notes(take.render({edits: [[place, {pitch_cents: 70}]]}), RATE)), [6900, 7200, 7300]);
	assert.deepEqual(sung(notes(take.render(), RATE)), [6900, 7130, 7300]);
});

test('as a library, keeps two channels apart', () => {
	const voice = sing(6900, 7100);
	const [left, right] = notes([voice, voice.map((sample) => sample / 2)], RATE).render({tools: {pitch_center: 100}});
	const most = (side) => side.reduce((most, sample) => Math.max(most, Math.abs(sample)), 0);
	assert.ok(Math.abs(most(right) / most(left) - 0.5) < 0.01);
});

test('as a library, finds the beats of a click', () => {
	const click = new Float32Array(12 * RATE);
	for (let beat = 0; beat < 24; beat++) for (let at = 0; at < 2000; at++) click[beat * 0.5 * RATE + at] = 0.8 * Math.exp(-at / 300) * Math.sin(at * (beat % 4 ? 0.2 : 0.1));
	const {bpm, beats: at, confidence} = beats(click, RATE);
	assert.ok(Math.abs(bpm - 120) < 1, `${bpm}`);
	assert.ok(at.length > 18 && confidence > 0.3);
});

test('as a library, throws what it can’t do', () => {
	const take = notes([sing(6900)], RATE);
	assert.throws(() => take.render({edits: [[99, {pitch_cents: 1}]]}), /there's no note 99/);
	assert.throws(() => take.render({pitch: 3}), /unknown field `pitch`/);
	assert.throws(() => notes([new Float32Array(5), new Float32Array(6)], RATE), /different lengths/);
	assert.throws(() => notes([], RATE), /One or two channels/);
});

const live = new WebAssembly.Module(readFileSync(fileURLToPath(import.meta.resolve('notebend/live.wasm'))));
/** What it makes of a voice given a block at a time, as an AudioWorklet does, or in blocks of another length. */
const tuned = (settings, voice, {block = 128, ...options} = {}) => {
	const tuner = new Tuner(live, RATE, options);
	tuner.set(settings);
	const made = voice.map((side) => new Float32Array(side.length));
	const part = (sides, at) => sides.map((side) => side.subarray(at, at + block));
	for (let at = 0; at < voice[0].length; at += block) tuner.process(part(voice, at), part(made, at));
	return {tuner, made};
};

test('live, tunes to a scale, moves the voice, and says what it hears', () => {
	const voice = sing(6930, 6930);
	const heard = (settings) => sung(notes(tuned(settings, [voice]).made, RATE))[0];
	assert.equal(heard({retune: 0}), 6900);
	assert.equal(heard({retune: 0, scale: [10]}), 7000);
	assert.equal(heard({retune: 0, tuning: 40}), 6940);
	assert.equal(heard({retune: 0, amount: 0}), 6930);
	assert.equal(heard({retune: 0, pitch_cents: 300}), 7200);
	const {tuner} = tuned({retune: 0}, [voice.subarray(0, 0.4 * RATE)]);
	assert.ok(Math.abs(tuner.hz - 440 * 2 ** (30 / 1200)) < 1, `${tuner.hz}`);
	assert.ok(Math.abs(tuner.cents + 30) < 3, `${tuner.cents}`);
	assert.equal(tuned({}, [new Float32Array(4800)]).tuner.hz, null);
});

test('live, is as late as it says, in blocks of any length, over its input or beside it', () => {
	const voice = sing(6900);
	for (const formants of [false, true]) {
		const {tuner, made} = tuned({amount: 0}, [voice], {formants});
		assert.equal(tuner.latency, 576 + (formants ? 1024 : 0));
		// With nothing to change, what comes out is what went in, that much later.
		for (let at = 0; at + tuner.latency < voice.length; at++) assert.ok(Math.abs(made[0][at + tuner.latency] - voice[at]) < 1e-6);
		for (const block of [100, 128 * 3 + 1, voice.length]) assert.deepEqual(tuned({amount: 0}, [voice], {formants, block}).made, made);
	}
	const over = voice.slice();
	const tuner = new Tuner(live, RATE);
	tuner.process([over]);
	assert.deepEqual(over, tuned({}, [voice]).made[0]);
	// No channels is silence, and what was on its way still comes.
	const rest = [new Float32Array(576).fill(1), new Float32Array(576).fill(1)];
	const flushed = new Tuner(live, RATE);
	flushed.process([voice.slice(0.2 * RATE, 0.2 * RATE + 576)]);
	flushed.process([], rest);
	assert.ok(rest[0].some((sample) => Math.abs(sample) > 0.05) && rest.every((side) => side.every((sample) => Math.abs(sample) < 1)));
	assert.deepEqual(rest[0], rest[1]);
});

test('live, refuses what it can’t do and keeps the settings it had', () => {
	const tuner = new Tuner(live, RATE);
	tuner.set({retune: 0});
	assert.throws(() => tuner.set({retune: 5000}), /retune is 0 to 1000, and not 5000/);
	assert.throws(() => tuner.set({pitch_cents: 700, size: 3}), /There's no size/);
	assert.throws(() => tuner.set({amount: NaN}), RangeError);
	for (const scale of [[], [12], ['A']]) assert.throws(() => tuner.set({scale}), /pitch classes/);
	assert.throws(() => tuner.set({formant_cents: 100}), /formants: true/);
	assert.throws(() => new Tuner(live, 4000), /and not 4000/);
	const voice = [sing(6930)];
	tuner.process(voice);
	assert.deepEqual(voice, tuned({retune: 0}, [sing(6930)]).made);
});
