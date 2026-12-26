// The system calls a Rust program makes in WebAssembly, WASI preview 1, answered from this machine: files, arguments, the clock and
// the three standard streams. Node's own `node:wasi` is experimental, says so on every run, and shuts a program in folders named
// ahead. This gives a program what any command has, the files its user can reach.
import {randomFillSync} from 'node:crypto';
import * as fs from 'node:fs';

const ERRNO = {
	E2BIG: 1, EACCES: 2, EAGAIN: 6, EBADF: 8, EBUSY: 10, EEXIST: 20, EINTR: 27, EINVAL: 28, EIO: 29, EISDIR: 31, ELOOP: 32, EMFILE: 33,
	ENAMETOOLONG: 37, ENFILE: 41, ENOENT: 44, ENOSPC: 51, ENOSYS: 52, ENOTDIR: 54, ENOTEMPTY: 55, ENOTSUP: 58, EPERM: 63, EPIPE: 64,
	EROFS: 69, EXDEV: 75,
};
const [BADF, INVAL, NOTDIR] = [ERRNO.EBADF, ERRNO.EINVAL, ERRNO.ENOTDIR];
const FILE_TYPE = {unknown: 0, characters: 2, folder: 3, file: 4, link: 7};
const OPEN = {create: 1, folder: 2, exclusive: 4, truncate: 8};
const APPEND = 1;
const RIGHT = {read: 1n << 1n, write: 1n << 6n};
/** Thrown to end a program that ends itself partway through a call. */
export class Exit extends Error {
	constructor(code) {
		super(`It ended with ${code}`);
		this.code = code;
	}
}

const typeOf = (stat) => (stat.isFile() ? FILE_TYPE.file : stat.isDirectory() ? FILE_TYPE.folder : stat.isSymbolicLink() ? FILE_TYPE.link : stat.isCharacterDevice() ? FILE_TYPE.characters : FILE_TYPE.unknown);
const pause = new Int32Array(new SharedArrayBuffer(4));
/** A pipe that's full, or has nothing in it yet, is tried again, as a native read or write waits for it. */
const waiting = (call) => {
	for (;;) {
		try {
			return call();
		} catch (error) {
			if (error.code !== 'EAGAIN') throw error;
			Atomics.wait(pause, 0, 0, 2);
		}
	}
};

let compiled;
/** Notebend, started, and what it exports. It has the arguments and the variables it's given, and none otherwise. */
export const start = (args = [], env = {}) => {
	const module = (compiled ??= new WebAssembly.Module(fs.readFileSync(new URL('./notebend.wasm', import.meta.url))));
	let memory;
	// Looked at anew each time, as memory that grows is another buffer.
	const view = () => new DataView(memory.buffer);
	const bytes = (at, length) => new Uint8Array(memory.buffer, at, length);
	const text = (at, length) => new TextDecoder().decode(bytes(at, length));
	const encoded = (list) => list.map((one) => new TextEncoder().encode(`${one}\0`));
	const given = encoded(args);
	const variables = encoded(Object.entries(env).map(([name, value]) => `${name}=${value}`));

	/** What's open, by number: the streams, then every folder there is. Rust's own library makes each path one from there. */
	const open = new Map([
		[0, {fd: 0}],
		[1, {fd: 1}],
		[2, {fd: 2}],
		[3, {folder: '/', named: '/'}],
	]);
	const opened = (file) => {
		let number = 4;
		while (open.has(number)) number++;
		open.set(number, file);
		return number;
	};
	const need = (number, kind) => {
		const file = open.get(number);
		if (!file) throw BADF;
		if (kind && file[kind] === undefined) throw kind === 'folder' ? NOTDIR : BADF;
		return file;
	};
	/** A path as this machine has it, its `..` and all, as a folder that's a link has another above it than its name says. */
	const pathOf = (number, at, length) => {
		const {folder} = need(number, 'folder');
		const name = `${folder === '/' ? '' : folder}/${text(at, length)}`;
		// C:/voice.mp3 is no path from the root to Rust here, so it comes after the folder it starts in, /C:/songs/C:/voice.mp3. No name
		// on Windows has a colon, so the path is from the last drive in it.
		return process.platform === 'win32' ? name.replace(/^.*\/(?=[a-z]:(\/|$))/i, '') : name;
	};

	const putList = (list, pointers, at) => {
		for (const one of list) {
			view().setUint32(pointers, at, true);
			bytes(at, one.length).set(one);
			pointers += 4;
			at += one.length;
		}
	};
	const putSizes = (list, count, size) => {
		view().setUint32(count, list.length, true);
		view().setUint32(size, list.reduce((sum, one) => sum + one.length, 0), true);
	};
	const putStat = (at, stat) => {
		const to = view();
		bytes(at, 64).fill(0);
		to.setBigUint64(at, BigInt.asUintN(64, stat.dev), true);
		to.setBigUint64(at + 8, BigInt.asUintN(64, stat.ino), true);
		to.setUint8(at + 16, typeOf(stat));
		to.setBigUint64(at + 24, stat.nlink, true);
		to.setBigUint64(at + 32, stat.size, true);
		to.setBigUint64(at + 40, stat.atimeNs, true);
		to.setBigUint64(at + 48, stat.mtimeNs, true);
		to.setBigUint64(at + 56, stat.ctimeNs, true);
	};
	/** Each piece of memory a read or a write is spread over. */
	const pieces = (at, count) =>
		Array.from({length: count}, (_, index) => [view().getUint32(at + index * 8, true), view().getUint32(at + index * 8 + 4, true)]).filter(([, length]) => length);

	const calls = {
		args_sizes_get: (count, size) => putSizes(given, count, size),
		args_get: (pointers, at) => putList(given, pointers, at),
		environ_sizes_get: (count, size) => putSizes(variables, count, size),
		environ_get: (pointers, at) => putList(variables, pointers, at),
		random_get: (at, length) => void randomFillSync(bytes(at, length)),
		clock_time_get: (clock, _precision, at) => view().setBigUint64(at, clock === 0 ? BigInt(Date.now()) * 1_000_000n : process.hrtime.bigint(), true),
		proc_exit: (code) => {
			throw new Exit(code);
		},
		sched_yield: () => undefined,

		fd_prestat_get: (number, at) => {
			const {named} = need(number);
			if (named === undefined) throw BADF;
			view().setUint32(at, 0, true);
			view().setUint32(at + 4, named.length, true);
		},
		fd_prestat_dir_name: (number, at, length) => void bytes(at, length).set(new TextEncoder().encode(need(number).named).subarray(0, length)),
		fd_fdstat_get: (number, at) => {
			const file = need(number);
			bytes(at, 24).fill(0);
			view().setUint8(at, file.folder === undefined ? typeOf(fs.fstatSync(file.fd)) : FILE_TYPE.folder);
			view().setUint16(at + 2, file.append ? APPEND : 0, true);
			// Whatever this machine allows, which each call finds out.
			view().setBigUint64(at + 8, 0xffffffffffffffffn, true);
			view().setBigUint64(at + 16, 0xffffffffffffffffn, true);
		},
		fd_filestat_get: (number, at) => {
			const file = need(number);
			putStat(at, file.folder === undefined ? fs.fstatSync(file.fd, {bigint: true}) : fs.statSync(file.folder, {bigint: true}));
		},
		fd_close: (number) => {
			const file = need(number);
			open.delete(number);
			if (file.fd > 2) fs.closeSync(file.fd);
		},
		fd_sync: (number) => fs.fsyncSync(need(number, 'fd').fd),
		fd_datasync: (number) => fs.fdatasyncSync(need(number, 'fd').fd),
		fd_seek: (number, offset, from, at) => {
			const file = need(number, 'fd');
			if (file.at === undefined) throw INVAL;
			const start = from === 0 ? 0 : from === 1 ? file.at : fs.fstatSync(file.fd).size;
			const to = start + Number(offset);
			if (to < 0) throw INVAL;
			file.at = to;
			view().setBigUint64(at, BigInt(to), true);
		},
		fd_read: (number, list, count, at) => {
			const file = need(number, 'fd');
			let total = 0;
			for (const [to, length] of pieces(list, count)) {
				let read;
				try {
					read = waiting(() => fs.readSync(file.fd, bytes(to, length), 0, length, file.at ?? null));
				} catch (error) {
					// How Windows says that a pipe has ended.
					if (error.code !== 'EOF') throw error;
					read = 0;
				}
				total += read;
				if (file.at !== undefined) file.at += read;
				if (read < length) break;
			}
			view().setUint32(at, total, true);
		},
		fd_write: (number, list, count, at) => {
			const file = need(number, 'fd');
			let total = 0;
			for (const [from, length] of pieces(list, count)) {
				const wrote = waiting(() => fs.writeSync(file.fd, bytes(from, length), 0, length, file.append ? null : (file.at ?? null)));
				total += wrote;
				if (file.at !== undefined) file.at += wrote;
				if (wrote < length) break;
			}
			view().setUint32(at, total, true);
		},
		fd_readdir: (number, at, size, cookie, used) => {
			const file = need(number, 'folder');
			// Listed once, as what's in it may change between one call for more and the next.
			if (cookie === 0n || !file.entries) file.entries = fs.readdirSync(file.folder, {withFileTypes: true});
			let filled = 0;
			for (let index = Number(cookie); index < file.entries.length && filled < size; index++) {
				const entry = file.entries[index];
				const name = new TextEncoder().encode(entry.name);
				const record = new Uint8Array(24 + name.length);
				const to = new DataView(record.buffer);
				to.setBigUint64(0, BigInt(index + 1), true);
				to.setUint32(16, name.length, true);
				to.setUint8(20, typeOf(entry));
				record.set(name, 24);
				// One that's cut short is asked for again, from where it starts.
				const fits = Math.min(record.length, size - filled);
				bytes(at + filled, fits).set(record.subarray(0, fits));
				filled += fits;
			}
			view().setUint32(used, filled, true);
		},

		path_open: (number, _follow, path, length, how, rights, _inherited, flags, at) => {
			const name = pathOf(number, path, length);
			const asked = (flag) => (how & flag) !== 0;
			const {O_RDONLY, O_WRONLY, O_RDWR, O_CREAT, O_EXCL, O_TRUNC, O_APPEND} = fs.constants;
			const writes = (rights & RIGHT.write) !== 0n;
			if (asked(OPEN.folder) || (!writes && fs.statSync(name, {throwIfNoEntry: false})?.isDirectory())) {
				if (!fs.statSync(name).isDirectory()) throw NOTDIR;
				view().setUint32(at, opened({folder: name}), true);
				return;
			}
			const append = (flags & APPEND) !== 0;
			const access = writes ? ((rights & RIGHT.read) !== 0n ? O_RDWR : O_WRONLY) : O_RDONLY;
			const fd = fs.openSync(name, access | (asked(OPEN.create) ? O_CREAT : 0) | (asked(OPEN.exclusive) ? O_EXCL : 0) | (asked(OPEN.truncate) ? O_TRUNC : 0) | (append ? O_APPEND : 0), 0o666);
			// A pipe or a device, as /dev/stdin is, is read on from where it is and has no places in it.
			view().setUint32(at, opened(fs.fstatSync(fd).isFile() ? {fd, at: 0, append} : {fd, append}), true);
		},
		path_filestat_get: (number, follow, path, length, at) => {
			const name = pathOf(number, path, length);
			putStat(at, (follow & 1 ? fs.statSync : fs.lstatSync)(name, {bigint: true}));
		},
		path_create_directory: (number, path, length) => void fs.mkdirSync(pathOf(number, path, length)),
		path_remove_directory: (number, path, length) => fs.rmdirSync(pathOf(number, path, length)),
		path_unlink_file: (number, path, length) => fs.unlinkSync(pathOf(number, path, length)),
		path_rename: (number, path, length, toNumber, to, toLength) => fs.renameSync(pathOf(number, path, length), pathOf(toNumber, to, toLength)),
	};

	/** Each as WebAssembly calls it: what goes wrong is a number, and what's thrown to end it goes on. */
	const answered = (name) => {
		const call = calls[name];
		if (!call) return () => ERRNO.ENOSYS;
		return (...asked) => {
			try {
				call(...asked);
				return 0;
			} catch (error) {
				if (typeof error === 'number') return error;
				if (typeof error?.code === 'string') return ERRNO[error.code] ?? ERRNO.EIO;
				throw error;
			}
		};
	};
	const imports = {};
	for (const {module: from, name} of WebAssembly.Module.imports(module)) (imports[from] ??= {})[name] = answered(name);

	const program = new WebAssembly.Instance(module, imports).exports;
	memory = program.memory;
	program._initialize();
	return program;
};
