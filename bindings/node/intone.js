#!/usr/bin/env node
// The `intone` command: Intone's own command line as WebAssembly, with this machine's files to work on.
import {writeSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Exit, start} from './wasi.js';

// Rust reads a path in WebAssembly by its slashes alone, and Windows takes those too.
const asPath = (text) => (process.platform === 'win32' ? text.replaceAll('\\', '/') : text);
// The folder it starts in begins with a slash there, as on Linux: /C:/songs.
const env = {...process.env, PWD: asPath(process.cwd()).replace(/^(?!\/)/, '/'), INTONE_CACHE_DIR: asPath(process.env.INTONE_CACHE_DIR || join(tmpdir(), 'intone'))};
/** What a native program ends with when it panics. */
const PANICKED = 101;

let status;
try {
	status = start(['intone', ...process.argv.slice(2).map(asPath)], env).command();
} catch (error) {
	if (error instanceof Exit) status = error.code;
	else if (error instanceof WebAssembly.RuntimeError) {
		// A panic has said why by now. Anything else that stops it says so here.
		if (error.message !== 'unreachable') writeSync(2, `intone: ${error.message}\n`);
		status = PANICKED;
	} else throw error;
}
process.exit(status);
