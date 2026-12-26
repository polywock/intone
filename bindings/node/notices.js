// THIRD-PARTY-NOTICES, for what's compiled into notebend.wasm and live.wasm: each library's licence as its author wrote it, and where its
// source is, which Symphonia's licence asks for.
import {execFileSync} from 'node:child_process';
import {readFileSync, readdirSync} from 'node:fs';
import {dirname, join} from 'node:path';

// Where a library gives a choice, this is the one taken.
const TAKEN = ['MIT', 'Zlib', 'MPL-2.0', 'Apache-2.0'];
const FILES = {MIT: /^licen[sc]e-mit/i, Zlib: /^licen[sc]e-zlib/i, 'Apache-2.0': /^licen[sc]e-apache/i};

const cargo = (root, ...args) => execFileSync('cargo', args, {cwd: root, maxBuffer: 1e9, encoding: 'utf8'});

/** The packages compiled into them, but for this repository's own: what's run to build it, as a macro is, isn't in it. */
function compiledIn(root, made) {
	const {packages, resolve} = JSON.parse(cargo(root, 'metadata', '--locked', '--format-version', '1', '--filter-platform', 'wasm32-wasip1'));
	const byId = new Map(packages.map((it) => [it.id, it]));
	const nodes = new Map(resolve.nodes.map((it) => [it.id, it]));
	const isMacro = (id) => byId.get(id).targets.some(({kind}) => kind.includes('proc-macro'));
	const found = new Set();
	const visit = (id) => {
		if (found.has(id) || isMacro(id)) return;
		found.add(id);
		for (const {pkg, dep_kinds: kinds} of nodes.get(id).deps) if (kinds.some(({kind}) => kind === null)) visit(pkg);
	};
	for (const one of made) visit(packages.find(({name}) => name === one).id);
	return [...found].map((id) => byId.get(id)).filter(({source}) => source).sort((a, b) => a.name.localeCompare(b.name));
}

/** The licence it's taken under, and its text. */
function licenceOf({name, license, manifest_path: manifest}) {
	const taken = TAKEN.find((it) => license.split(/ OR |\//).includes(it));
	if (!taken) throw new Error(`${name} is ${license}, which notices.js has no choice for.`);
	const folder = dirname(manifest);
	const files = readdirSync(folder);
	const file = files.find((it) => FILES[taken]?.test(it)) ?? files.find((it) => /^(licen[sc]e|copying)(\.|$)/i.test(it));
	return {taken, text: file && readFileSync(join(folder, file), 'utf8').replace(/\r\n/g, '\n').trim()};
}

/** For everything the packages called `made` have compiled into them. */
export function notices(root, made) {
	const texts = new Map();
	for (const it of compiledIn(root, made)) {
		const {taken, text} = licenceOf(it);
		const said = `${it.name} ${it.version}, ${taken}: https://crates.io/crates/${it.name}/${it.version}${it.repository ? `, ${it.repository}` : ''}`;
		const key = text ?? `${taken}, as its package says. It comes with no text of its own${it.authors.length ? `, by ${it.authors.join(', ')}` : ''}.`;
		texts.set(key, [...(texts.get(key) ?? []), said]);
	}
	// Rust's own library, which is in every program, and the C library under it on this target.
	const mit = [...texts.keys()].find((it) => /^Permission is hereby granted/m.test(it));
	const terms = mit.slice(mit.search(/^Permission is hereby granted/m));
	texts.set(`Copyright (c) The Rust Project Contributors\n\n${terms}`, ['The Rust standard library, MIT: https://github.com/rust-lang/rust']);
	texts.set(`Copyright (c) 2005-2020 Rich Felker, et al.\nCopyright (c) wasi-libc contributors\n\n${terms}`, ['wasi-libc and the parts of musl in it, MIT: https://github.com/WebAssembly/wasi-libc']);
	const line = '-'.repeat(80);
	return [
		'notebend.wasm and live.wasm have these libraries compiled into them, unchanged. Each is its authors\', under the licence below it, and\nits source is at the address beside it.',
		...[...texts].map(([text, of]) => `${of.join('\n')}\n\n${text}`),
	].join(`\n\n${line}\n\n`) + '\n';
}
