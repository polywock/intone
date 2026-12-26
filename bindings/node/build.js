// Builds notebend.wasm, the command line and the library as WebAssembly, from src/lib.rs here and the crate at the root, and puts it beside this file. It needs Rust and
// `rustup target add wasm32-wasip1`.
import {execFileSync} from 'node:child_process';
import {copyFileSync, statSync, writeFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {notices} from './notices.js';

const here = dirname(fileURLToPath(import.meta.url));
const root = dirname(dirname(here));
const target = process.env.CARGO_TARGET_DIR ?? join(root, 'target');
execFileSync('cargo', ['build', '--locked', '--profile', 'web', '--target', 'wasm32-wasip1', '-p', 'notebend-node'], {
	cwd: root,
	stdio: 'inherit',
	// The stack a native main thread has, where WebAssembly's is 1 MB, and no path of this machine's in the file.
	env: {...process.env, RUSTFLAGS: `-C link-arg=-zstack-size=8388608 --remap-path-prefix=${homedir()}=.`},
});
const made = join(here, 'notebend.wasm');
copyFileSync(join(target, 'wasm32-wasip1', 'web', 'notebend_node.wasm'), made);
copyFileSync(join(root, 'LICENSE'), join(here, 'LICENSE'));
writeFileSync(join(here, 'THIRD-PARTY-NOTICES'), notices(root));
console.log(`${made}: ${(statSync(made).size / 1e6).toFixed(1)} MB`);
