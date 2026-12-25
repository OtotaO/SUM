#!/usr/bin/env node
// Build and smoke-test a private, offline npm tarball from an explicit list of files.
// Run from anywhere with Node 22.22+ and npm. Only the output file remains after the smoke test.
import { execFileSync } from 'node:child_process';
import { constants, copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const work = mkdtempSync(join(tmpdir(), 'sum-reader-'));
const source = join(work, 'source'), install = join(work, 'installed');
const npm = (cwd, args) => execFileSync('npm', [...args, '--offline', '--ignore-scripts', '--no-audit', '--no-fund'],
  { cwd, encoding: 'utf8' });
try {
  for (const file of [
    'LICENSE', 'scripts/sum_read.mjs', 'scripts/reading_packet_check.py', 'scripts/memory/memory.mjs',
    'single_file_demo/engine.js', 'single_file_demo/distiller.js', 'single_file_demo/detail_flags.js',
    'single_file_demo/review_packet.js', 'single_file_demo/receipt_verifier.js',
    'single_file_demo/vendor/sum-verify-deps.js', 'single_file_demo/vendor/LICENSE.txt',
    'fixtures/reading_packets/lease.md', 'fixtures/reading_packets/lease_v1.json', 'scripts/engine_demo.sh',
  ]) {
    mkdirSync(dirname(join(source, file)), { recursive: true });
    copyFileSync(join(root, file), join(source, file));
  }
  writeFileSync(join(source, 'package.json'), JSON.stringify({
    name: 'sum-reader-local', version: '0.0.0', private: true, license: 'Apache-2.0', type: 'module',
    engines: { node: '>=22.22.0' }, bin: { 'sum-read': './scripts/sum_read.mjs' },
    exports: { '.': './single_file_demo/engine.js', './memory': './scripts/memory/memory.mjs' },
  }, null, 2) + '\n');
  writeFileSync(join(source, 'README.md'), `# SUM local reader

Run \`sum-read read notes.md --depth 1\` for verbatim spans and possible correction omissions.
Use \`sum-read export notes.md --out reading.json --depth 1\`, then \`sum-read view reading.json\`.
The unsigned packet contains the full original, including passages you leave out. Check it before sharing.
Word coverage and lexical checks can miss important details. They cannot establish accuracy or authorship.
The engine is available as \`sum-reader-local\` and experimental memory as \`sum-reader-local/memory\`.
Run \`bash scripts/engine_demo.sh\` here with Node and Python 3.10+ for a local walkthrough.
`);
  const [{ filename }] = JSON.parse(npm(source, ['pack', '--json']));
  mkdirSync(install);
  const packed = join(source, filename);
  npm(install, ['install', '--prefix', install, packed]);
  // Exercise both the installed entry point and the public imports without access to the source tree.
  const bin = join(install, 'node_modules/.bin/sum-read');
  const lease = join(install, 'node_modules/sum-reader-local/fixtures/reading_packets/lease_v1.json');
  if (!execFileSync(bin, ['--help'], { cwd: install, encoding: 'utf8' }).includes('sum-read read'))
    throw new Error('Installed help is missing the reader command.');
  execFileSync(bin, ['verify', lease], { cwd: install });
  execFileSync(process.execPath, ['--input-type=module', '-e',
    "import { distillRecord } from 'sum-reader-local'; import { emptyMemory, checkMemory } from 'sum-reader-local/memory'; distillRecord('A test.'); checkMemory(emptyMemory());"],
  { cwd: install });
  const destination = resolve(process.argv[2] || filename);
  copyFileSync(packed, destination, constants.COPYFILE_EXCL);
  console.log(destination);
} finally {
  rmSync(work, { recursive: true, force: true });
}
