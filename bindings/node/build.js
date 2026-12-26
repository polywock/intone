// Builds what's WebAssembly in the package, from the crate at the root, and puts it beside this file: notebend.wasm, the command line
// and the library, from src/lib.rs here, and live.wasm, from ../live. It needs Rust and
// `rustup target add wasm32-wasip1 wasm32-unknown-unknown`.
import {execFileSync} from 'node:child_process';
import {copyFileSync, statSync, writeFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {notices} from './notices.js';

const here = dirname(fileURLToPath(import.meta.url));
const root = dirname(dirname(here));
const target = process.env.CARGO_TARGET_DIR ?? join(root, 'target');

function build(crate, triple, name, flags = '') {
	execFileSync('cargo', ['build', '--locked', '--profile', 'web', '--target', triple, '-p', crate], {
		cwd: root,
		stdio: 'inherit',
		// No path of this machine's in the file.
		env: {...process.env, RUSTFLAGS: `${flags} --remap-path-prefix=${homedir()}=.`.trim()},
	});
	const made = join(here, name);
	copyFileSync(join(target, triple, 'web', `${crate.replaceAll('-', '_')}.wasm`), made);
	console.log(`${made}: ${(statSync(made).size / 1e6).toFixed(1)} MB`);
}

// The stack a native main thread has, where WebAssembly's is 1 MB.
build('notebend-node', 'wasm32-wasip1', 'notebend.wasm', '-C link-arg=-zstack-size=8388608');
build('notebend-live', 'wasm32-unknown-unknown', 'live.wasm');
copyFileSync(join(root, 'LICENSE'), join(here, 'LICENSE'));
writeFileSync(join(here, 'THIRD-PARTY-NOTICES'), notices(root, ['notebend-node', 'notebend-live']));
