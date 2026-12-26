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
